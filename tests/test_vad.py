"""SileroVad with the real model file (local, free, ~2 MB)."""

from pathlib import Path

import numpy as np
import pytest

from clinic_voice.vad import WINDOW_S, ModelFileError, SileroVad, load_model

MODEL = Path("models/silero_vad.onnx")


@pytest.fixture(scope="module")
def session():
    return load_model(MODEL)


def pcm(samples: np.ndarray) -> bytes:
    return np.clip(samples, -32768, 32767).astype("<i2").tobytes()


def test_regroups_20ms_frames_into_32ms_windows(session):
    vad = SileroVad(session)
    silence = pcm(np.zeros(320))
    counts = [len(vad.process(silence)) for _ in range(5)]
    # 320, 640 -> 1 window (128 left), 448, 768 -> 1 (256 left), 576 -> 1 (64 left)
    assert counts == [0, 1, 0, 1, 1]


def test_window_times_are_audio_time(session):
    vad = SileroVad(session)
    results = []
    for _ in range(10):  # 200 ms of audio
        results += vad.process(pcm(np.zeros(320)))
    assert [round(t, 3) for t, _ in results] == [round(WINDOW_S * k, 3) for k in range(1, 7)]


def test_silence_and_hum_are_not_speech(session):
    vad = SileroVad(session)
    rng = np.random.default_rng(0)
    quiet_noise = rng.normal(0, 30, 16000)                           # 1 s of room hiss
    hum = 3000 * np.sin(2 * np.pi * 50 * np.arange(16000) / 16000)   # 1 s of mains hum
    probs = [p for chunk in (quiet_noise, hum)
             for i in range(0, 16000, 320)
             for _, p in vad.process(pcm(chunk[i:i + 320]))]
    assert max(probs) < 0.5


def test_inference_is_timed(session):
    vad = SileroVad(session)
    for _ in range(50):
        vad.process(pcm(np.zeros(320)))
    assert len(vad.infer_ms) == 31  # 1 s of audio = 31 full windows
    assert all(ms >= 0 for ms in vad.infer_ms)


def test_missing_model_refused(tmp_path):
    with pytest.raises(ModelFileError, match="not found"):
        load_model(tmp_path / "nope.onnx")


def test_swapped_model_refused(tmp_path):
    fake = tmp_path / "silero_vad.onnx"
    fake.write_bytes(b"not the model we tested")
    with pytest.raises(ModelFileError, match="hash mismatch"):
        load_model(fake)


def test_infer_summary_separates_one_spike_from_a_pattern():
    from clinic_voice.vad import infer_summary

    one_spike = [0.6] * 99 + [44.6]          # like the 2026-12-14 live call
    assert infer_summary(one_spike) == {"n": 100, "p50": 0.6, "p95": 0.6, "max": 44.6, "over_5ms": 1}

    pattern = [0.6] * 90 + [7.0] * 10        # 10% slow: the p95 must show it
    s = infer_summary(pattern)
    assert s["p95"] == 7.0 and s["over_5ms"] == 10

    assert infer_summary([]) == {"n": 0}
