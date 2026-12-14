"""Voice activity detection with the Silero VAD ONNX model.

Silero looks at 32 ms of audio at a time (512 samples at 16 kHz) and
returns the probability that it contains speech, 0.0 to 1.0.

Two details make it work on a stream:
- Context: each window is fed with the previous 64 samples stuck on the
  front, so a sound split across two windows is not missed.
- State: the model has memory (a small recurrent network). The (2, 1, 128)
  state it returns must be passed back in with the next window. One state
  per call: sharing it between callers would mix their audio.

Our frames are 20 ms (320 samples), Silero's windows are 32 ms (512), so
samples are buffered and regrouped. 5 frames (1600 samples) give 3 windows
(1536) with 64 samples left over for next time.
"""

import hashlib
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16000
WINDOW = 512           # samples per Silero window at 16 kHz (32 ms)
CONTEXT = 64           # samples from the previous window prepended
WINDOW_S = WINDOW / SAMPLE_RATE

MODEL_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"


class ModelFileError(Exception):
    """The model file is missing or not the one we tested with."""


def load_model(path: Path, expected_sha256: str = MODEL_SHA256) -> ort.InferenceSession:
    """Load once per process. Refuse a file whose hash does not match:
    a model is code, and a swapped file would change behaviour silently."""
    if not path.exists():
        raise ModelFileError(f"VAD model not found at {path} (see models/README.md)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ModelFileError(f"VAD model hash mismatch: got {digest}")
    opts = ort.SessionOptions()
    # One thread: inference takes ~1 ms; more threads add overhead and
    # would compete with other calls on the same machine.
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class SileroVad:
    """Per-call VAD state on top of a shared model session."""

    window_s = WINDOW_S

    def __init__(self, session: ort.InferenceSession) -> None:
        self._session = session
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self._windows_done = 0
        self.infer_ms: list[float] = []

    def process(self, frame: bytes) -> list[tuple[float, float]]:
        """Feed 16-bit PCM. Returns (audio_end_s, speech_probability) for
        every complete 32 ms window, where audio_end_s is how far into the
        stream that window ends."""
        # int16 -> float in [-1, 1), the range the model was trained on.
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
        self._pending = np.concatenate([self._pending, samples])

        out: list[tuple[float, float]] = []
        while len(self._pending) >= WINDOW:
            window = self._pending[:WINDOW]
            self._pending = self._pending[WINDOW:]
            x = np.concatenate([self._context, window])[np.newaxis, :]  # shape (1, 576)

            started = time.perf_counter()
            prob, self._state = self._session.run(
                None, {"input": x, "state": self._state, "sr": self._sr}
            )
            self.infer_ms.append((time.perf_counter() - started) * 1000)

            self._context = window[-CONTEXT:]
            self._windows_done += 1
            out.append((self._windows_done * WINDOW_S, float(prob[0][0])))
        return out


SLOW_INFER_MS = 5.0  # D-007/D-008: a p95 above this moves VAD off the event loop


def infer_summary(infer_ms: list[float]) -> dict:
    """Per-call VAD timing: p50/p95 (nearest rank), max, and how many
    windows were slow. 'slow' separates one spike from a pattern."""
    from clinic_voice.latency_report import percentile

    if not infer_ms:
        return {"n": 0}
    return {
        "n": len(infer_ms),
        "p50": round(percentile(infer_ms, 50), 2),
        "p95": round(percentile(infer_ms, 95), 2),
        "max": round(max(infer_ms), 2),
        f"over_{SLOW_INFER_MS:g}ms": sum(ms > SLOW_INFER_MS for ms in infer_ms),
    }
