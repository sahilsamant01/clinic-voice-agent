"""DeepgramStream against a fake Deepgram server on localhost. No credit spent."""

import json
from urllib.parse import parse_qs, urlsplit

import pytest
from pydantic import SecretStr
from websockets.asyncio.server import serve

from clinic_voice.stt import DeepgramStream, SttError, Transcript, parse_result

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def results_msg(text, *, is_final, start, duration, speech_final=False):
    """A Deepgram 'Results' message, trimmed to the fields we read."""
    return json.dumps({
        "type": "Results",
        "is_final": is_final,
        "speech_final": speech_final,
        "start": start,
        "duration": duration,
        "channel": {"alternatives": [{"transcript": text, "confidence": 0.98}]},
    })


class FakeDeepgram:
    """Records what the client sends; replies like Deepgram on CloseStream."""

    def __init__(self, replies=(), drop_with=None):
        self.replies = list(replies)
        self.drop_with = drop_with  # close code to simulate a mid-call failure
        self.auth = None
        self.query = None
        self.audio = b""
        self.got_close_stream = False

    async def handler(self, conn):
        self.auth = conn.request.headers.get("Authorization")
        self.query = parse_qs(urlsplit(conn.request.path).query)
        async for msg in conn:
            if isinstance(msg, bytes):
                self.audio += msg
                if self.drop_with:
                    await conn.close(code=self.drop_with)
                    return
            elif json.loads(msg).get("type") == "CloseStream":
                self.got_close_stream = True
                for reply in self.replies:
                    await conn.send(reply)
                await conn.close()  # Deepgram closes after flushing
                return


def make_stream(port, clock=None):
    kwargs = {"clock": clock} if clock else {}
    return DeepgramStream(
        url=f"ws://127.0.0.1:{port}/v1/listen",
        api_key=SecretStr("dg-test-value"),
        model="nova-3",
        sample_rate=16000,
        **kwargs,
    )


async def test_sends_auth_params_audio_and_close_stream():
    fake = FakeDeepgram(replies=[
        results_msg("hello", is_final=False, start=0.0, duration=0.5),
        json.dumps({"type": "Metadata", "request_id": "x"}),  # must be ignored
        results_msg("hello there", is_final=True, start=0.0, duration=1.0, speech_final=True),
    ])
    async with serve(fake.handler, "127.0.0.1", 0) as server:
        stream = make_stream(server.sockets[0].getsockname()[1])
        await stream.connect()
        await stream.send_audio(b"\x01\x02" * 320)
        await stream.send_audio(b"\x03\x04" * 320)
        await stream.finish()
        got = [t async for t in stream.results()]
        await stream.close()

    assert fake.auth == "Token dg-test-value"
    assert fake.query["model"] == ["nova-3"]
    assert fake.query["encoding"] == ["linear16"]
    assert fake.query["sample_rate"] == ["16000"]
    assert fake.query["interim_results"] == ["true"]
    assert fake.audio == b"\x01\x02" * 320 + b"\x03\x04" * 320  # byte-exact, in order
    assert fake.got_close_stream
    assert got == [
        Transcript("hello", is_final=False, speech_final=False, start=0.0, duration=0.5),
        Transcript("hello there", is_final=True, speech_final=True, start=0.0, duration=1.0),
    ]


async def test_refused_key_raises_stt_error_with_status():
    async def refuse(conn, request):
        return conn.respond(401, "invalid credentials")

    async with serve(lambda c: None, "127.0.0.1", 0, process_request=refuse) as server:
        stream = make_stream(server.sockets[0].getsockname()[1])
        with pytest.raises(SttError, match="HTTP 401"):
            await stream.connect()


async def test_nothing_listening_raises_stt_error():
    stream = make_stream(1)  # port 1: nothing there
    with pytest.raises(SttError, match="unreachable"):
        await stream.connect()


async def test_drop_mid_call_raises_stt_error():
    fake = FakeDeepgram(drop_with=1011)
    async with serve(fake.handler, "127.0.0.1", 0) as server:
        stream = make_stream(server.sockets[0].getsockname()[1])
        await stream.connect()
        await stream.send_audio(b"\x00\x00" * 320)
        with pytest.raises(SttError, match="dropped"):
            async for _ in stream.results():
                pass


async def test_lag_is_measured_from_when_the_covered_audio_was_sent():
    # Clock readings, in order: connect start, connect end, frame 1 sent,
    # frame 2 sent, result arrives.
    # Frames are 20 ms each and sent in a BURST (both at t=101.0), like the
    # audio that queues up while connecting. The result covers 0.04 s, i.e.
    # up to the end of frame 2, sent at 101.0; it arrives at 101.25.
    # Lag must be 250 ms, never negative.
    times = iter([100.0, 100.8, 101.0, 101.0, 101.25])
    fake = FakeDeepgram(replies=[results_msg("hi", is_final=True, start=0.0, duration=0.04)])
    async with serve(fake.handler, "127.0.0.1", 0) as server:
        stream = make_stream(server.sockets[0].getsockname()[1], clock=lambda: next(times))
        await stream.connect()
        await stream.send_audio(b"\x00\x00" * 320)
        await stream.send_audio(b"\x00\x00" * 320)
        await stream.finish()
        [_ async for _ in stream.results()]
        await stream.close()
    assert stream.lag_summary() == {
        "connect_ms": 800,
        "final_n": 1, "final_lag_p50_ms": 250, "final_lag_p95_ms": 250,
    }


@pytest.mark.parametrize("message", [
    {"type": "Metadata"},
    {"type": "Results"},                                         # missing fields
    {"type": "Results", "start": 0, "duration": 1, "channel": {"alternatives": []}},
    {"type": "Results", "start": "x", "duration": 1,
     "channel": {"alternatives": [{"transcript": "a"}]}},        # bad number
])
def test_parse_result_ignores_unusable_messages(message):
    assert parse_result(message) is None


# --- D-030: word confidences are kept ---

def test_parse_result_keeps_each_words_confidence():
    msg = {"type": "Results", "is_final": True, "speech_final": False, "start": 0.0, "duration": 1.0,
           "channel": {"alternatives": [{"transcript": "Sam Gooyan.", "words": [
               {"word": "sam", "punctuated_word": "Sam", "confidence": 0.98},
               {"word": "gooyan", "punctuated_word": "Gooyan.", "confidence": 0.41}]}]}}
    assert parse_result(msg).words == (("sam", 0.98), ("gooyan", 0.41))


def test_parse_result_without_words_has_none():
    msg = {"type": "Results", "is_final": False, "speech_final": False, "start": 0.0, "duration": 1.0,
           "channel": {"alternatives": [{"transcript": "hi"}]}}
    assert parse_result(msg).words == ()
