"""Streaming text-to-speech client for Deepgram Aura, over a raw WebSocket (D-010).

The whole protocol we use (shapes confirmed against the live API):
  us -> Deepgram   {"type": "Speak", "text": "..."}   queue text
  us -> Deepgram   {"type": "Flush"}                  "speak what you have now"
  us -> Deepgram   {"type": "Clear"}                  "drop everything queued"
  us -> Deepgram   {"type": "Close"}                  end of call
  Deepgram -> us   binary                             16 kHz 16-bit mono PCM
  Deepgram -> us   {"type": "Flushed", "sequence_id": n}  one per Flush, after its audio
  Deepgram -> us   {"type": "Cleared", "sequence_id": n}  after a Clear
  Deepgram -> us   {"type": "Metadata" | "Warning", ...}

Measured: after Clear, ~1 s of already-made audio still arrives over
~370 ms before Cleared, and the cleared Flush gets no Flushed. So this
client DROPS audio between Clear and Cleared: a stopped reply must never
leak into the next one.

Limits: 20 Flushes per 60 s; 2,400 characters per minute.
"""

import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from urllib.parse import urlencode

import websockets
from pydantic import SecretStr

CONNECT_TIMEOUT_S = 5.0
log = logging.getLogger("clinic_voice")


class TtsError(Exception):
    """Deepgram refused the speech connection or dropped it mid-call."""


@dataclass(frozen=True)
class Flushed:
    """All audio for one Flush has been sent."""

    sequence_id: int


class DeepgramSpeak:
    def __init__(
        self,
        url: str,
        api_key: SecretStr,
        model: str,
        sample_rate: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        params = {"model": model, "encoding": "linear16", "sample_rate": sample_rate, "container": "none"}
        self._url = f"{url}?{urlencode(params)}"
        self._api_key = api_key
        self._clock = clock
        self._ws = None
        self._clearing = 0  # Clears sent and not yet answered by Cleared
        self.connect_ms: float | None = None
        self.chars_sent = 0
        self.flushes = 0
        self.dropped_bytes = 0

    async def connect(self) -> None:
        started = self._clock()
        try:
            self._ws = await websockets.connect(
                self._url,
                additional_headers={"Authorization": f"Token {self._api_key.get_secret_value()}"},
                open_timeout=CONNECT_TIMEOUT_S,
            )
        except websockets.exceptions.InvalidStatus as e:
            raise TtsError(f"deepgram speak refused: HTTP {e.response.status_code}") from None
        except (OSError, TimeoutError) as e:
            raise TtsError(f"deepgram speak unreachable: {type(e).__name__}") from None
        self.connect_ms = (self._clock() - started) * 1000

    async def speak(self, text: str) -> None:
        """Queue text and ask for its audio now (one Speak + one Flush)."""
        self.chars_sent += len(text)
        self.flushes += 1
        await self._send({"type": "Speak", "text": text})
        await self._send({"type": "Flush"})

    async def clear(self) -> None:
        """Stop: Deepgram drops queued text; we drop audio until Cleared."""
        self._clearing += 1
        await self._send({"type": "Clear"})

    async def events(self) -> AsyncIterator[bytes | Flushed]:
        """Yield audio chunks and Flushed markers until the socket closes."""
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    if self._clearing:
                        self.dropped_bytes += len(raw)
                        continue
                    yield raw
                    continue
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "Cleared":
                    self._clearing = max(0, self._clearing - 1)
                elif kind == "Flushed" and not self._clearing:
                    yield Flushed(int(msg.get("sequence_id", -1)))
                elif kind == "Warning":
                    # e.g. the 20-Flushes-a-minute limit. Code only: the
                    # description can quote our text.
                    log.warning("deepgram speak warning: %s", msg.get("code", "?"))
        except websockets.exceptions.ConnectionClosedError as e:
            raise TtsError(f"deepgram speak dropped: {e.rcvd}") from None
        except json.JSONDecodeError:
            raise TtsError("deepgram speak sent malformed data") from None

    async def close(self) -> None:
        if self._ws is None:
            return
        try:
            await self._ws.send(json.dumps({"type": "Close"}))
        except websockets.exceptions.ConnectionClosed:
            pass
        await self._ws.close()

    def summary(self) -> dict:
        out = {"chars": self.chars_sent, "flushes": self.flushes}
        if self.connect_ms is not None:
            out["connect_ms"] = round(self.connect_ms)
        if self.dropped_bytes:
            out["dropped_ms"] = round(self.dropped_bytes / 32)  # 32 bytes per ms at 16 kHz
        return out

    async def _send(self, message: dict) -> None:
        try:
            await self._ws.send(json.dumps(message))
        except websockets.exceptions.ConnectionClosed as e:
            raise TtsError(f"deepgram speak closed mid-call: {e.rcvd}") from None
