"""Streaming speech-to-text client for Deepgram, over a raw WebSocket.

The whole protocol we use:
  us -> Deepgram   binary frames: 16 kHz 16-bit mono PCM
  us -> Deepgram   {"type": "Finalize"}: "give me final text for what you have"
  us -> Deepgram   {"type": "CloseStream"}: "no more audio, flush and close"
  Deepgram -> us   {"type": "Results", ...}: a transcript (interim or final)
  Deepgram -> us   other types (Metadata, ...): ignored for now

Deepgram sends quick *interim* guesses while you talk, then an
*is_final* result for that stretch of audio that will not change again.
`speech_final` is Deepgram's own guess that you paused; step 4 will
combine it with our own voice activity detection.
"""

import bisect
import json
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from urllib.parse import urlencode

import websockets
from pydantic import SecretStr

from clinic_voice.latency_report import percentile

CONNECT_TIMEOUT_S = 5.0


class SttError(Exception):
    """Deepgram refused the connection or dropped it mid-call."""


@dataclass(frozen=True)
class Transcript:
    text: str
    is_final: bool
    speech_final: bool
    start: float     # seconds into the audio stream where this text begins
    duration: float  # seconds of audio this text covers
    # D-030: (word, confidence) per word, Deepgram's plain lower-case form.
    # Kept in memory to measure names; never logged.
    words: tuple[tuple[str, float], ...] = ()


def parse_result(message: dict) -> Transcript | None:
    """Turn one Deepgram message into a Transcript, or None to ignore it."""
    if message.get("type") != "Results":
        return None
    try:
        alternative = message["channel"]["alternatives"][0]
        return Transcript(
            text=str(alternative["transcript"]),
            is_final=bool(message.get("is_final", False)),
            speech_final=bool(message.get("speech_final", False)),
            start=float(message["start"]),
            duration=float(message["duration"]),
            words=tuple((str(w["word"]), float(w["confidence"]))
                        for w in alternative.get("words", ()) if "word" in w and "confidence" in w),
        )
    except (KeyError, IndexError, TypeError, ValueError):
        return None


class DeepgramStream:
    def __init__(
        self,
        url: str,
        api_key: SecretStr,
        model: str,
        sample_rate: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        params = {
            "model": model,
            "encoding": "linear16",
            "sample_rate": sample_rate,
            "channels": 1,
            "interim_results": "true",
            "smart_format": "true",
            "endpointing": 300,
        }
        self._url = f"{url}?{urlencode(params)}"
        self._api_key = api_key
        self._clock = clock
        self._ws = None
        self._sample_rate = sample_rate
        # For each frame sent: (audio seconds sent so far, when we sent it).
        # Lets us look up WHEN we sent the audio a transcript covers.
        self._audio_end_s: list[float] = []
        self._sent_at: list[float] = []
        self._lag_ms = {"interim": [], "final": []}
        self.connect_ms: float | None = None

    async def connect(self) -> None:
        started = self._clock()
        try:
            self._ws = await websockets.connect(
                self._url,
                # The key is unwrapped only here, at the moment of use.
                additional_headers={"Authorization": f"Token {self._api_key.get_secret_value()}"},
                open_timeout=CONNECT_TIMEOUT_S,
            )
        except websockets.exceptions.InvalidStatus as e:
            # 401 = bad key, 402 = out of credit, 400 = bad parameters.
            raise SttError(f"deepgram refused: HTTP {e.response.status_code}") from None
        except (OSError, TimeoutError) as e:
            raise SttError(f"deepgram unreachable: {type(e).__name__}") from None
        self.connect_ms = (self._clock() - started) * 1000

    async def send_audio(self, frame: bytes) -> None:
        sent_so_far = self._audio_end_s[-1] if self._audio_end_s else 0.0
        self._audio_end_s.append(sent_so_far + len(frame) / 2 / self._sample_rate)
        self._sent_at.append(self._clock())
        try:
            await self._ws.send(frame)
        except websockets.exceptions.ConnectionClosed as e:
            raise SttError(f"deepgram closed mid-call: {e.rcvd}") from None

    async def finalize(self) -> None:
        """Ask Deepgram for final text for all audio sent so far, now.
        Unlike CloseStream, the stream stays open for the next turn."""
        try:
            await self._ws.send(json.dumps({"type": "Finalize"}))
        except websockets.exceptions.ConnectionClosed as e:
            raise SttError(f"deepgram closed mid-call: {e.rcvd}") from None

    async def finish(self) -> None:
        """Tell Deepgram no more audio is coming. It flushes, then closes."""
        try:
            await self._ws.send(json.dumps({"type": "CloseStream"}))
        except websockets.exceptions.ConnectionClosed:
            pass  # already closed: nothing left to flush

    async def results(self) -> AsyncIterator[Transcript]:
        """Yield transcripts until Deepgram closes the connection."""
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                transcript = parse_result(json.loads(raw))
                if transcript is None:
                    continue
                self._record_lag(transcript)
                yield transcript
        except websockets.exceptions.ConnectionClosedError as e:
            raise SttError(f"deepgram dropped: {e.rcvd}") from None

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()

    def _record_lag(self, t: Transcript) -> None:
        """Lag = now minus when we SENT the last piece of audio this text covers.

        Measures Deepgram + network only. An earlier version used "time
        since the first frame" and went negative: audio that queued up
        while we were connecting got sent in a burst, faster than real
        time. Connect time is measured separately (connect_ms).
        """
        if not t.text or not self._audio_end_s:
            return
        covered_up_to = t.start + t.duration
        # First frame whose end reaches the transcribed audio's end.
        i = bisect.bisect_left(self._audio_end_s, covered_up_to - 1e-6)
        i = min(i, len(self._sent_at) - 1)
        lag_ms = (self._clock() - self._sent_at[i]) * 1000
        self._lag_ms["final" if t.is_final else "interim"].append(lag_ms)

    def lag_summary(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if self.connect_ms is not None:
            out["connect_ms"] = round(self.connect_ms)
        for kind, values in self._lag_ms.items():
            if values:
                out[f"{kind}_n"] = len(values)
                out[f"{kind}_lag_p50_ms"] = round(percentile(values, 50))
                out[f"{kind}_lag_p95_ms"] = round(percentile(values, 95))
        return out
