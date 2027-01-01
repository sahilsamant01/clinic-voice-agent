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

import asyncio
import json
import logging
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from urllib.parse import urlencode

import websockets
from pydantic import SecretStr

CONNECT_TIMEOUT_S = 5.0
PING_TIMEOUT_S = 2.0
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

    async def ping_ms(self) -> float | None:
        """Round trip on the open socket, or None if nothing came back in time."""
        started = self._clock()
        try:
            async with asyncio.timeout(PING_TIMEOUT_S):
                await (await self._ws.ping())
        except (TimeoutError, websockets.exceptions.ConnectionClosed):
            return None
        return (self._clock() - started) * 1000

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


class SpareSpeak:
    """Two Aura connections, one of them spare (D-056).

    About 1 reply in 100 stalls: no sound for 1 to 12 s on a connection
    that worked a moment before. When a reply has made no sound `hedge_s`
    after its text was sent, the same text goes to the spare. Whichever
    makes sound first carries on with the call; the other is told to drop
    its copy and becomes the spare.

    Only a reply's FIRST sound is watched: later sentences arrive while
    earlier ones are still playing.
    """

    def __init__(self, first: DeepgramSpeak, spare: DeepgramSpeak, hedge_s: float) -> None:
        self._first, self._second = first, spare
        self._main = first                         # the connection the caller hears
        self._spare: DeepgramSpeak | None = None   # set once it has connected
        self._hedge_s = hedge_s
        self._racing = False            # both have the text, neither has made sound
        self._asked_at = 0.0            # when the reply's text was first sent
        self._pending: deque[str] = deque()  # texts sent, not yet fully spoken
        self._stops = 0                 # clear() calls: a text waiting to be sent is then old
        self._sending = asyncio.Lock()  # both connections get the texts in order
        self._watch: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self._out: asyncio.Queue = asyncio.Queue()
        self.hedges = 0
        self.hedge_wins = {"first": 0, "second": 0}  # "second": the one asked second

    async def connect(self) -> None:
        self._run(self._open_spare())  # alongside: a slow spare never delays the call
        try:
            await self._first.connect()
        except TtsError:
            await self.close()
            raise
        self._run(self._read(self._first))

    async def speak(self, text: str) -> None:
        stops = self._stops
        async with self._sending:
            if stops != self._stops:
                return  # speech was stopped while this waited its turn
            if not self._pending:
                self._asked_at = time.monotonic()
                self._watch = self._run(self._hedge_if_silent())
            self._pending.append(text)
            for conn in (self._main, self._spare) if self._racing else (self._main,):
                await self._send(conn, text)

    async def clear(self) -> None:
        """Stop: nothing said before this may be heard after it."""
        self._stops += 1
        self._pending.clear()
        self._stop_watch()
        kept = [i for i in self._drain() if not isinstance(i, bytes | Flushed)]
        for item in kept:  # a lost connection is still news
            self._out.put_nowait(item)
        spare = self._spare if self._racing else None
        self._racing = False
        await self._main.clear()
        if spare:
            await self._drop_copy(spare)

    async def events(self) -> AsyncIterator[bytes | Flushed]:
        """Audio and Flushed markers from whichever connection is in use."""
        while (item := await self._out.get()) is not None:
            if isinstance(item, TtsError):
                raise item
            yield item

    async def close(self) -> None:
        tasks = [t for t in self._tasks if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(self._first.close(), self._second.close())
        self._out.put_nowait(None)

    def summary(self) -> dict:
        out = self._first.summary()
        for key, n in self._second.summary().items():
            if key != "connect_ms":
                out[key] = out.get(key, 0) + n  # both are billed
        if self.hedges:
            out["hedges"], out["hedge_wins"] = self.hedges, dict(self.hedge_wins)
        return out

    # --- the race ------------------------------------------------------------

    async def _hedge_if_silent(self) -> None:
        await asyncio.sleep(self._hedge_s)
        self._watch = None  # from here on, sound ends the race, not this task
        stops = self._stops
        async with self._sending:
            spare = self._spare
            if spare is None or not self._pending or stops != self._stops:
                return
            self._racing = True
            self.hedges += 1
            log.info("tts: no sound after %d ms, asking the spare connection too", self._hedge_s * 1000)
            self._run(self._log_ping(self._main))
            for text in list(self._pending):
                if not self._racing and self._main is not spare:
                    return  # the first connection answered, or speech was stopped
                await self._send(spare, text)

    def _heard(self, conn: DeepgramSpeak, item: bytes | Flushed) -> None:
        if self._racing:
            self._settle(conn)
        if conn is not self._main:
            return  # the copy nobody is listening to
        self._stop_watch()
        if isinstance(item, Flushed) and self._pending:
            self._pending.popleft()
        self._out.put_nowait(item)

    def _settle(self, winner: DeepgramSpeak) -> None:
        self._racing = False
        which = "first" if winner is self._main else "second"
        self.hedge_wins[which] += 1
        log.info("tts: the %s connection asked answered, %d ms after the text",
                 which, (time.monotonic() - self._asked_at) * 1000)
        if which == "second":
            self._main, self._spare = winner, self._main
        self._run(self._drop_copy(self._spare))

    # --- the two connections --------------------------------------------------

    async def _open_spare(self) -> None:
        try:
            await self._second.connect()
        except TtsError as e:
            log.warning("tts: no spare connection: %s", e)
            return
        self._spare = self._second
        await self._read(self._second)

    async def _read(self, conn: DeepgramSpeak) -> None:
        error = None
        try:
            async for item in conn.events():
                self._heard(conn, item)
        except TtsError as e:
            error = e
        self._lost(conn, error)

    def _lost(self, conn: DeepgramSpeak, error: TtsError | None) -> None:
        if conn is self._spare:
            log.warning("tts: spare connection lost: %s", error or "closed")
            self._spare, self._racing = None, False
        elif conn is self._main and self._racing:
            log.warning("tts: connection lost, the spare carries on: %s", error or "closed")
            self._main, self._spare, self._racing = self._spare, None, False
            self.hedge_wins["second"] += 1
        elif conn is self._main:
            self._out.put_nowait(error)  # None ends events(), as a closed socket does

    async def _send(self, conn: DeepgramSpeak | None, text: str) -> None:
        if conn is None:
            return  # lost a moment ago
        try:
            await conn.speak(text)
        except TtsError as e:
            if conn is self._main and not self._racing:
                raise
            self._lost(conn, e)

    async def _drop_copy(self, conn: DeepgramSpeak) -> None:
        try:
            await conn.clear()
        except TtsError as e:
            self._lost(conn, e)

    async def _log_ping(self, conn: DeepgramSpeak) -> None:
        """Is the stalled connection itself stuck, or only Aura behind it?"""
        ms = await conn.ping_ms()
        log.info("tts: stalled connection ping=%s", "none" if ms is None else f"{ms:.0f}ms")

    # --- small helpers ---------------------------------------------------------

    def _run(self, work) -> asyncio.Task:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _stop_watch(self) -> None:
        if self._watch:
            self._watch.cancel()
            self._watch = None

    def _drain(self) -> list:
        items = []
        while not self._out.empty():
            items.append(self._out.get_nowait())
        return items
