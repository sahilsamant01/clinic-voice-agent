"""DeepgramSpeak against a fake Aura server on localhost. No credit spent.

The fake copies what the live probe showed: audio in 1280-byte chunks,
then Flushed; after Clear, already-made audio STILL arrives, then Cleared.
"""

import asyncio
import json
from urllib.parse import parse_qs, urlsplit

import pytest
from pydantic import SecretStr
from websockets.asyncio.server import serve

from clinic_voice.tts import DeepgramSpeak, Flushed, TtsError

pytestmark = pytest.mark.anyio
CHUNK = 1280


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeAura:
    def __init__(self, chunks_per_flush=3, stale_after_clear=4, warn=False):
        self.chunks_per_flush = chunks_per_flush
        self.stale_after_clear = stale_after_clear
        self.warn = warn
        self.auth = None
        self.query = None
        self.received: list[dict] = []
        self.seq = 0
        self.byte = 1  # each Flush's audio uses its own byte value, to tell them apart

    async def handler(self, conn):
        self.auth = conn.request.headers.get("Authorization")
        self.query = parse_qs(urlsplit(conn.request.path).query)
        await conn.send(json.dumps({"type": "Metadata", "request_id": "x"}))
        async for raw in conn:
            msg = json.loads(raw)
            self.received.append(msg)
            kind = msg["type"]
            if kind == "Flush":
                if self.warn:
                    await conn.send(json.dumps({"type": "Warning", "code": "FLUSH_LIMIT", "description": "..."}))
                for _ in range(self.chunks_per_flush):
                    await conn.send(bytes([self.byte]) * CHUNK)
                await conn.send(json.dumps({"type": "Flushed", "sequence_id": self.seq}))
                self.seq += 1
                self.byte += 1
            elif kind == "Clear":
                for _ in range(self.stale_after_clear):  # already-made audio, like the real one
                    await conn.send(b"\xee" * CHUNK)
                await conn.send(json.dumps({"type": "Cleared", "sequence_id": self.seq}))
                self.seq += 1
            elif kind == "Close":
                await conn.close()
                return


def make_speak(port):
    return DeepgramSpeak(
        url=f"ws://127.0.0.1:{port}/v1/speak",
        api_key=SecretStr("dg-test-value"),
        model="aura-2-theia-en",
        sample_rate=16000,
    )


async def collect(speak, n_flushed):
    out, flushed = [], 0
    async for item in speak.events():
        out.append(item)
        if isinstance(item, Flushed):
            flushed += 1
            if flushed == n_flushed:
                return out
    return out


async def test_speak_sends_text_then_flush_and_yields_audio_then_flushed():
    fake = FakeAura()
    async with serve(fake.handler, "127.0.0.1", 0) as server:
        speak = make_speak(server.sockets[0].getsockname()[1])
        await speak.connect()
        await speak.speak("Hi, you've reached the clinic.")
        items = await asyncio.wait_for(collect(speak, 1), 2)
        await speak.close()

    assert fake.auth == "Token dg-test-value"
    assert fake.query == {"model": ["aura-2-theia-en"], "encoding": ["linear16"],
                          "sample_rate": ["16000"], "container": ["none"]}
    assert fake.received[:2] == [{"type": "Speak", "text": "Hi, you've reached the clinic."}, {"type": "Flush"}]
    assert fake.received[-1] == {"type": "Close"}
    assert items == [b"\x01" * CHUNK] * 3 + [Flushed(0)]
    assert speak.summary()["chars"] == 30 and speak.summary()["flushes"] == 1


async def test_audio_between_clear_and_cleared_is_dropped():
    fake = FakeAura(chunks_per_flush=2, stale_after_clear=4)
    async with serve(fake.handler, "127.0.0.1", 0) as server:
        speak = make_speak(server.sockets[0].getsockname()[1])
        await speak.connect()
        await speak.clear()                  # stale audio + Cleared come back
        await speak.speak("Still here.")     # then the new reply's audio
        items = await asyncio.wait_for(collect(speak, 1), 2)
        await speak.close()

    assert b"\xee" * CHUNK not in items      # nothing from before the Clear leaks out
    assert items == [b"\x01" * CHUNK] * 2 + [Flushed(1)]
    assert speak.summary()["dropped_ms"] == 4 * CHUNK // 32


async def test_warning_is_logged_not_fatal(caplog):
    fake = FakeAura(warn=True)
    async with serve(fake.handler, "127.0.0.1", 0) as server:
        speak = make_speak(server.sockets[0].getsockname()[1])
        await speak.connect()
        await speak.speak("Hello there.")
        items = await asyncio.wait_for(collect(speak, 1), 2)
        await speak.close()
    assert items[-1] == Flushed(0)
    assert "FLUSH_LIMIT" in caplog.text
    assert "..." not in caplog.text.split("FLUSH_LIMIT")[1][:5]  # description not logged


async def test_refused_connection_raises_tts_error():
    async def refuse(conn):
        pass

    def reject(conn, request):
        return conn.respond(401, "bad key\n")

    async with serve(refuse, "127.0.0.1", 0, process_request=reject) as server:
        speak = make_speak(server.sockets[0].getsockname()[1])
        with pytest.raises(TtsError, match="HTTP 401"):
            await speak.connect()


async def test_drop_mid_call_raises_tts_error():
    async def drop(conn):
        await conn.recv()
        await conn.close(code=1011)

    async with serve(drop, "127.0.0.1", 0) as server:
        speak = make_speak(server.sockets[0].getsockname()[1])
        await speak.connect()
        await speak.speak("Hello there.")
        with pytest.raises(TtsError, match="dropped"):
            await asyncio.wait_for(collect(speak, 1), 2)
