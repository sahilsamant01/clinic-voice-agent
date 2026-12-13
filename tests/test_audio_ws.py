import json
import math
import struct
import wave

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from clinic_voice.app import app
from clinic_voice.config import get_settings
from clinic_voice.recorder import FrameStats

FRAME_SAMPLES = 320  # 20 ms at 16 kHz
START = json.dumps({"type": "start", "sample_rate": 16000, "encoding": "linear16"})
STOP = json.dumps({"type": "stop"})
GOOD_ORIGIN = "http://localhost:8000"


def connect(client, origin: str | None = GOOD_ORIGIN):
    """Open /ws/audio the way Chrome would from our page: with an Origin."""
    headers = {"origin": origin} if origin is not None else {}
    return client.websocket_connect("/ws/audio", headers=headers)


def tone_frame(index: int, hz: float = 440.0) -> bytes:
    """One 20 ms frame of a sine wave, as 16-bit little-endian PCM."""
    samples = (
        int(0.3 * 32767 * math.sin(2 * math.pi * hz * (index * FRAME_SAMPLES + n) / 16000))
        for n in range(FRAME_SAMPLES)
    )
    return struct.pack(f"<{FRAME_SAMPLES}h", *samples)


@pytest.fixture
def client(tmp_path, monkeypatch):
    # The quiz's lru_cache problem, for real: get_settings() remembers the
    # first Settings it builds. Clear it so this test's env is used, and
    # clear again after so the next test doesn't inherit our tmp folder.
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-test-value")
    monkeypatch.setenv("GROQ_API_KEY", "gq-test-value")
    monkeypatch.setenv("RECORDINGS_DIR", str(tmp_path))
    monkeypatch.setenv("MAX_RECORDING_SECONDS", "1")
    get_settings.cache_clear()
    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


def wavs(folder):
    return sorted(folder.glob("*.wav"))


def test_frames_are_saved_as_playable_wav(client, tmp_path):
    with connect(client) as ws:
        ws.send_text(START)
        for i in range(25):  # 0.5 s
            ws.send_bytes(tone_frame(i))
        ws.send_text(STOP)
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_text()
    assert exc.value.code == 1000

    [path] = wavs(tmp_path)
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert w.getnframes() == 25 * FRAME_SAMPLES
        assert w.readframes(FRAME_SAMPLES) == tone_frame(0)  # bytes unchanged


@pytest.mark.parametrize(
    "first",
    [
        json.dumps({"type": "start", "sample_rate": 48000, "encoding": "linear16"}),
        json.dumps({"type": "start", "sample_rate": 16000, "encoding": "mulaw"}),
        "not json",
        "[]",
    ],
)
def test_bad_start_is_rejected_and_nothing_written(client, tmp_path, first):
    with connect(client) as ws:
        ws.send_text(first)
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_text()
    assert exc.value.code == 1003
    assert wavs(tmp_path) == []


def test_audio_before_start_is_rejected(client, tmp_path):
    with connect(client) as ws:
        ws.send_bytes(tone_frame(0))
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_text()
    assert exc.value.code == 1003
    assert wavs(tmp_path) == []


def test_odd_length_frame_closes_but_keeps_valid_file(client, tmp_path):
    with connect(client) as ws:
        ws.send_text(START)
        ws.send_bytes(tone_frame(0))
        ws.send_bytes(b"\x00\x00\x00")  # half a sample: not 16-bit PCM
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_text()
    assert exc.value.code == 1003
    [path] = wavs(tmp_path)
    with wave.open(str(path)) as w:
        assert w.getnframes() == FRAME_SAMPLES  # good frame kept, header valid


def test_recording_is_capped(client, tmp_path):
    # MAX_RECORDING_SECONDS=1 in the fixture; send 1.5 s.
    with connect(client) as ws:
        ws.send_text(START)
        with pytest.raises(WebSocketDisconnect) as exc:
            for i in range(75):
                ws.send_bytes(tone_frame(i))
            ws.receive_text()
    assert exc.value.code == 1009
    [path] = wavs(tmp_path)
    with wave.open(str(path)) as w:
        assert w.getnframes() == 16000  # exactly the 1 s limit


def test_frame_stats_gaps():
    stats = FrameStats()
    for t in [0.00, 0.02, 0.04, 0.06, 0.16]:  # last frame arrives 100 ms late
        stats.on_frame(now=t)
    s = stats.summary()
    assert s["frames"] == 5
    assert s["wall_s"] == 0.16
    assert s["gap_max_ms"] == 100.0


@pytest.mark.parametrize(
    "origin",
    [
        "https://evil.example",          # another website
        "http://localhost:8000.evil.com",  # look-alike: fools startswith()
        "http://localhost:9999",         # right host, wrong port
        "null",                          # sandboxed iframes and file:// pages
        None,                            # no Origin at all (not a browser)
    ],
)
def test_websocket_from_other_origin_is_refused(client, tmp_path, origin):
    with pytest.raises(WebSocketDisconnect) as exc:
        with connect(client, origin=origin) as ws:
            ws.send_text(START)
    assert exc.value.code == 1008
    assert wavs(tmp_path) == []  # nothing started


def test_127_0_0_1_origin_is_allowed(client, tmp_path):
    with connect(client, origin="http://127.0.0.1:8000") as ws:
        ws.send_text(START)
        ws.send_bytes(tone_frame(0))
        ws.send_text(STOP)
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_text()
    assert exc.value.code == 1000
    assert len(wavs(tmp_path)) == 1
