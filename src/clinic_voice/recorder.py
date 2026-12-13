"""Write incoming 16-bit mono PCM frames to a WAV file, with limits.

A WAV file is a 44-byte header followed by raw samples. The header holds
the total length, so it is only correct after close(). That is why the
WebSocket handler closes the recorder in a `finally` block: a crash or a
dropped connection must still leave a playable file.
"""

import statistics
import time
import wave
from pathlib import Path

SAMPLE_WIDTH_BYTES = 2  # 16-bit
CHANNELS = 1


class RecordingTooLong(Exception):
    """The recording hit its maximum duration."""


class WavRecorder:
    def __init__(self, path: Path, sample_rate: int, max_seconds: int) -> None:
        self.path = path
        self.sample_rate = sample_rate
        self._bytes_per_second = sample_rate * SAMPLE_WIDTH_BYTES * CHANNELS
        self._max_bytes = max_seconds * self._bytes_per_second
        self.bytes_written = 0

        path.parent.mkdir(parents=True, exist_ok=True)
        self._wav = wave.open(str(path), "wb")
        self._wav.setnchannels(CHANNELS)
        self._wav.setsampwidth(SAMPLE_WIDTH_BYTES)
        self._wav.setframerate(sample_rate)

    def write(self, frame: bytes) -> None:
        if self.bytes_written + len(frame) > self._max_bytes:
            raise RecordingTooLong(f"limit is {self._max_bytes} bytes")
        self._wav.writeframes(frame)
        self.bytes_written += len(frame)

    @property
    def seconds(self) -> float:
        return self.bytes_written / self._bytes_per_second

    def close(self) -> None:
        self._wav.close()


class FrameStats:
    """Time between frame arrivals, to spot dropped or bunched-up audio.

    Frames are sent every 20 ms. If gaps are steady near 20 ms the pipe is
    healthy. A big max gap means a stall (main thread busy, network hiccup).
    Uses time.monotonic(): wall-clock time can jump (NTP sync), monotonic
    time never goes backwards, so differences between readings are safe.
    """

    def __init__(self) -> None:
        self.frames = 0
        self._first: float | None = None
        self._last: float | None = None
        self._gaps_ms: list[float] = []

    def on_frame(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self._last is None:
            self._first = now
        else:
            self._gaps_ms.append((now - self._last) * 1000)
        self._last = now
        self.frames += 1

    def summary(self) -> dict[str, float]:
        wall = (self._last - self._first) if self._first is not None else 0.0
        out = {"frames": self.frames, "wall_s": round(wall, 3)}
        if len(self._gaps_ms) >= 2:
            q = statistics.quantiles(self._gaps_ms, n=100)
            out |= {
                "gap_p50_ms": round(q[49], 1),
                "gap_p95_ms": round(q[94], 1),
                "gap_max_ms": round(max(self._gaps_ms), 1),
            }
        return out
