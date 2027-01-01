"""DeepgramSpeak against a fake Aura server on localhost. No credit spent.

The fake copies what the live probe showed: audio in 1280-byte chunks,
then Flushed; after Clear, already-made audio STILL arrives, then Cleared.
"""

import asyncio
import json
import re
from contextlib import asynccontextmanager
from urllib.parse import parse_qs, urlsplit

import pytest
from pydantic import SecretStr
from websockets.asyncio.server import serve

from clinic_voice.tts import DeepgramSpeak, Flushed, SpareSpeak, TtsError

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


# --- D-056: a spare connection for a voice start that stalls ---------------

HEDGE_S = 0.08


class StallingAura(FakeAura):
    """An Aura server whose audio can be held back. Everything it is sent is
    still read and recorded, like a connection that is open but stuck."""

    def __init__(self, stalled=False, **kw):
        super().__init__(**kw)
        self.go = asyncio.Event()
        if not stalled:
            self.go.set()
        self.conn = None
        self.sentence_over = asyncio.Event()   # cleared: sound has begun, more to come
        self.sentence_over.set()

    async def handler(self, conn):
        self.conn = conn
        queue = asyncio.Queue()

        async def work():
            while True:
                msg = await queue.get()
                if msg["type"] in ("Flush", "Clear"):
                    await self.go.wait()   # stuck: nothing comes back
                if msg["type"] == "Flush":
                    for _ in range(self.chunks_per_flush):
                        await conn.send(bytes([self.byte]) * CHUNK)
                    await self.sentence_over.wait()
                    await conn.send(json.dumps({"type": "Flushed", "sequence_id": self.seq}))
                    self.seq += 1
                elif msg["type"] == "Clear":
                    await conn.send(json.dumps({"type": "Cleared", "sequence_id": self.seq}))

        worker = asyncio.create_task(work())
        try:
            async for raw in conn:
                msg = json.loads(raw)
                self.received.append(msg)
                if msg["type"] == "Close":
                    await conn.close()
                    return
                if msg["type"] == "Clear":   # queued text is dropped, as Aura does
                    while not queue.empty():
                        queue.get_nowait()
                queue.put_nowait(msg)
        finally:
            worker.cancel()

    def texts(self):
        return [m["text"] for m in self.received if m["type"] == "Speak"]

    def kinds(self):
        return [m["type"] for m in self.received]


@asynccontextmanager
async def pair(first, second, hedge_s=HEDGE_S):
    """A SpareSpeak over two fake servers, its events read into `got`."""
    first.byte, second.byte = 1, 2   # which connection a sound came from
    async with serve(first.handler, "127.0.0.1", 0) as a, serve(second.handler, "127.0.0.1", 0) as b:
        voice = SpareSpeak(make_speak(a.sockets[0].getsockname()[1]),
                           make_speak(b.sockets[0].getsockname()[1]), hedge_s)
        await voice.connect()
        await until(lambda: voice._spare is not None)
        got = []

        async def read():
            async for item in voice.events():
                got.append(item)

        reader = asyncio.create_task(read())
        try:
            yield voice, got, reader
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            await voice.close()


async def until(ready, limit=2.0):
    async with asyncio.timeout(limit):
        while not ready():
            await asyncio.sleep(0.005)


def flushed(got):
    return sum(isinstance(i, Flushed) for i in got)


def sounds(got):
    return {i[:1] for i in got if isinstance(i, bytes)}


async def test_a_normal_start_never_uses_the_spare():
    first, second = StallingAura(), StallingAura()
    async with pair(first, second) as (voice, got, _):
        await voice.speak("Hello.")
        await until(lambda: flushed(got) == 1)
        await asyncio.sleep(HEDGE_S * 2)
        assert second.texts() == [] and sounds(got) == {b"\x01"}
        assert "hedges" not in voice.summary()


async def test_a_stalled_start_is_answered_by_the_spare(caplog):
    caplog.set_level("INFO")
    first, second = StallingAura(stalled=True), StallingAura()
    async with pair(first, second) as (voice, got, _):
        await voice.speak("Private words.")
        await until(lambda: flushed(got) == 1)
        assert sounds(got) == {b"\x02"}
        assert second.texts() == ["Private words."]
        await until(lambda: "Clear" in first.kinds())   # the stuck one is told to drop it
        summary = voice.summary()
        assert summary["hedges"] == 1 and summary["hedge_wins"] == {"first": 0, "second": 1}
        assert summary["chars"] == 2 * len("Private words.")   # both are billed
        assert summary["flushes"] == 2
        first.go.set()                                   # and its late sound never plays
        await asyncio.sleep(0.05)
        assert sounds(got) == {b"\x02"} and flushed(got) == 1
    assert "Private" not in caplog.text


async def test_a_long_sentence_already_playing_is_not_a_stall():
    first, second = StallingAura(), StallingAura()
    first.sentence_over.clear()
    async with pair(first, second) as (voice, got, _):
        await voice.speak("A long sentence.")
        await until(lambda: sounds(got) == {b"\x01"})
        await asyncio.sleep(HEDGE_S * 2)                 # sound began, its end is still to come
        assert second.texts() == [] and "hedges" not in voice.summary()


async def test_sound_from_the_losing_connection_before_it_is_stopped_is_not_heard():
    first, second = StallingAura(stalled=True), StallingAura(stalled=True)
    async with pair(first, second) as (voice, got, _):
        await voice.speak("Hello.")
        await until(lambda: second.texts() == ["Hello."])
        voice._heard(voice._second, b"\x02" * CHUNK)     # both answer in the same instant
        voice._heard(voice._first, b"\x01" * CHUNK)
        voice._heard(voice._first, Flushed(0))
        await asyncio.sleep(0.02)
        assert got == [b"\x02" * CHUNK]


async def test_after_the_spare_wins_it_carries_the_rest_of_the_call():
    first, second = StallingAura(stalled=True), StallingAura()
    async with pair(first, second) as (voice, got, _):
        await voice.speak("One.")
        await until(lambda: flushed(got) == 1)
        await voice.speak("Two.")
        await until(lambda: flushed(got) == 2)
        assert second.texts() == ["One.", "Two."] and first.texts() == ["One."]


async def test_the_old_connection_is_the_spare_for_a_later_stall():
    first, second = StallingAura(stalled=True), StallingAura()
    async with pair(first, second) as (voice, got, _):
        await voice.speak("One.")
        await until(lambda: flushed(got) == 1)
        first.go.set()
        second.go.clear()
        await voice.speak("Two.")
        await until(lambda: flushed(got) == 2)
        assert first.texts() == ["One.", "Two."]
        assert sounds(got) == {b"\x02", b"\x01"}
        assert voice.summary()["hedge_wins"] == {"first": 0, "second": 2}


async def test_the_first_connection_can_still_win():
    first, second = StallingAura(stalled=True), StallingAura(stalled=True)
    async with pair(first, second) as (voice, got, _):
        await voice.speak("Hello.")
        await until(lambda: second.texts() == ["Hello."])
        first.go.set()
        await until(lambda: flushed(got) == 1)
        await until(lambda: "Clear" in second.kinds())
        second.go.set()
        await asyncio.sleep(0.05)
        assert sounds(got) == {b"\x01"} and flushed(got) == 1
        assert voice.summary()["hedge_wins"] == {"first": 1, "second": 0}


async def test_a_second_sentence_during_the_wait_goes_to_both():
    first, second = StallingAura(stalled=True), StallingAura(stalled=True)
    async with pair(first, second) as (voice, got, _):
        await voice.speak("One.")
        await voice.speak("Two.")                        # before the spare is asked
        await until(lambda: second.texts() == ["One.", "Two."])
        await voice.speak("Three.")                      # while both are being waited for
        second.go.set()
        await until(lambda: flushed(got) == 3)
        assert second.texts() == first.texts() == ["One.", "Two.", "Three."]
        assert sounds(got) == {b"\x02"}


async def test_stopping_speech_before_the_hedge_time_asks_nobody():
    first, second = StallingAura(stalled=True), StallingAura()
    async with pair(first, second) as (voice, got, _):
        await voice.speak("Hello.")
        await voice.clear()
        await asyncio.sleep(HEDGE_S * 2)
        assert second.received == [] and got == []


async def test_stopping_speech_while_both_are_asked_stops_both():
    first, second = StallingAura(stalled=True), StallingAura(stalled=True)
    async with pair(first, second) as (voice, got, _):
        await voice.speak("Old.")
        await until(lambda: second.texts() == ["Old."])
        await voice.clear()
        await until(lambda: "Clear" in first.kinds() and "Clear" in second.kinds())
        first.go.set()
        second.go.set()
        await voice.speak("New.")
        await until(lambda: flushed(got) == 1)
        await asyncio.sleep(0.05)
        assert first.texts() == ["Old.", "New."] and second.texts() == ["Old."]
        assert flushed(got) == 1 and sounds(got) == {b"\x01"}


async def test_sound_not_yet_read_is_dropped_by_a_stop():
    first, second = StallingAura(), StallingAura()
    async with pair(first, second) as (voice, got, reader):
        await voice.speak("One.")
        await until(lambda: flushed(got) == 1)
        got.clear()
        # Sound lands while the session is busy, then the caller barges in.
        voice._out.put_nowait(b"\xee" * CHUNK)
        voice._out.put_nowait(Flushed(9))
        await voice.clear()
        await asyncio.sleep(0.02)
        assert got == []


async def test_no_spare_connection_leaves_speech_as_before(caplog):
    first = StallingAura()

    def reject(conn, request):
        return conn.respond(429, "too many\n")

    async with (serve(first.handler, "127.0.0.1", 0) as a,
                serve(first.handler, "127.0.0.1", 0, process_request=reject) as b):
        voice = SpareSpeak(make_speak(a.sockets[0].getsockname()[1]),
                           make_speak(b.sockets[0].getsockname()[1]), HEDGE_S)
        await voice.connect()
        await until(lambda: "no spare" in caplog.text)
        await voice.speak("Hello.")
        items = await asyncio.wait_for(collect(voice, 1), 2)
        assert items[-1] == Flushed(0)
        await voice.close()


async def test_a_slow_spare_does_not_hold_up_the_call():
    first, gate = StallingAura(), asyncio.Event()

    async def slow(conn, request):
        await gate.wait()

    async with (serve(first.handler, "127.0.0.1", 0) as a,
                serve(first.handler, "127.0.0.1", 0, process_request=slow) as b):
        voice = SpareSpeak(make_speak(a.sockets[0].getsockname()[1]),
                           make_speak(b.sockets[0].getsockname()[1]), HEDGE_S)
        await asyncio.wait_for(voice.connect(), 1)
        await voice.close()                              # and closing doesn't wait for it
        gate.set()


async def test_losing_the_spare_mid_call_changes_nothing():
    first, second = StallingAura(), StallingAura()
    async with pair(first, second) as (voice, got, reader):
        await second.conn.close(code=1011)
        await asyncio.sleep(0.03)
        await voice.speak("Hello.")
        await until(lambda: flushed(got) == 1)
        first.go.clear()
        await voice.speak("Slow.")
        await asyncio.sleep(HEDGE_S * 2)                 # nobody to ask: keeps waiting
        assert not reader.done() and "hedges" not in voice.summary()
        first.go.set()
        await until(lambda: flushed(got) == 2)


async def test_losing_the_first_connection_while_both_are_asked_leaves_the_spare():
    first, second = StallingAura(stalled=True), StallingAura(stalled=True)
    async with pair(first, second) as (voice, got, reader):
        await voice.speak("Hello.")
        await until(lambda: second.texts() == ["Hello."])
        await first.conn.close(code=1011)
        await asyncio.sleep(0.03)
        second.go.set()
        await until(lambda: flushed(got) == 1)
        assert sounds(got) == {b"\x02"} and not reader.done()


async def test_losing_the_connection_in_use_still_raises():
    first, second = StallingAura(), StallingAura()
    async with pair(first, second) as (voice, got, reader):
        await first.conn.close(code=1011)
        with pytest.raises(TtsError, match="dropped"):
            await asyncio.wait_for(asyncio.shield(reader), 2)


async def test_the_log_says_whether_the_stuck_connection_still_answers(caplog):
    caplog.set_level("INFO")
    first, second = StallingAura(stalled=True), StallingAura()
    async with pair(first, second) as (voice, got, _):
        await voice.speak("Hello.")
        await until(lambda: "stalled connection ping" in caplog.text)
    assert re.search(r"no sound after 80 ms", caplog.text)
    assert re.search(r"stalled connection ping=\d+ms", caplog.text)


async def test_a_refused_first_connection_raises_and_closes_the_spare():
    second = StallingAura()

    def reject(conn, request):
        return conn.respond(401, "bad key\n")

    async with (serve(second.handler, "127.0.0.1", 0, process_request=reject) as a,
                serve(second.handler, "127.0.0.1", 0) as b):
        voice = SpareSpeak(make_speak(a.sockets[0].getsockname()[1]),
                           make_speak(b.sockets[0].getsockname()[1]), HEDGE_S)
        with pytest.raises(TtsError, match="HTTP 401"):
            await voice.connect()
        assert voice._tasks == set()   # nothing left running once the call is text only


async def test_closing_ends_the_events():
    first, second = StallingAura(), StallingAura()
    async with pair(first, second) as (voice, got, reader):
        await voice.close()
        await asyncio.wait_for(reader, 1)
    assert first.kinds() == second.kinds() == ["Close"]


async def test_a_lost_connection_is_still_reported_after_a_stop():
    first, second = StallingAura(), StallingAura()
    async with pair(first, second) as (voice, got, reader):
        reader.cancel()                                  # the session is busy elsewhere
        await first.conn.close(code=1011)
        await until(lambda: not voice._out.empty())
        with pytest.raises(TtsError):
            await voice.clear()
        with pytest.raises(TtsError, match="dropped"):
            await asyncio.wait_for(collect(voice, 1), 1)


def test_app_gives_a_call_a_spare_voice_connection(monkeypatch):
    from clinic_voice import app as app_module
    from clinic_voice.config import Settings
    keys = dict(_env_file=None, deepgram_api_key="d", groq_api_key="g")
    voice = app_module.aura_factory(Settings(**keys))
    assert isinstance(voice, SpareSpeak) and voice._hedge_s == 0.5
    assert isinstance(app_module.aura_factory(Settings(**keys, tts_hedge_s=0)), DeepgramSpeak)
    with pytest.raises(ValueError):
        Settings(**keys, tts_hedge_s=-1)
