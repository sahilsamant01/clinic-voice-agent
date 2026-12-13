"""One call: browser audio in, WAV + speech-to-text, transcripts back out.

Two loops run at the same time for the whole call:

  _pump_audio        browser --frames--> WAV file + Deepgram
  _pump_transcripts  Deepgram --text--> browser

They must be concurrent: if we only read transcripts after the caller
stops, nothing appears live; if we only send audio, Deepgram's replies
pile up unread.
"""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Protocol

from fastapi import WebSocket
from starlette.websockets import WebSocketDisconnect

from clinic_voice.config import Settings
from clinic_voice.recorder import FrameStats, RecordingTooLong, WavRecorder
from clinic_voice.stt import SttError, Transcript

log = logging.getLogger("clinic_voice")

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_ENCODING = "linear16"
# One second of 16 kHz 16-bit audio. Real frames are 640 bytes (20 ms);
# anything far bigger is a buggy or hostile client.
MAX_FRAME_BYTES = EXPECTED_SAMPLE_RATE * 2
# After CloseStream, how long to wait for Deepgram's last words.
FLUSH_TIMEOUT_S = 5.0

# WebSocket close codes (RFC 6455)
CLOSE_NORMAL = 1000
CLOSE_UNSUPPORTED_DATA = 1003
CLOSE_POLICY_VIOLATION = 1008
CLOSE_TOO_BIG = 1009
CLOSE_INTERNAL_ERROR = 1011

STT_UNAVAILABLE = {"type": "error", "message": "speech service unavailable"}


class SttClient(Protocol):
    """What a session needs from speech-to-text. DeepgramStream fits this;
    so does the fake in the tests, which is the point."""

    async def connect(self) -> None: ...
    async def send_audio(self, frame: bytes) -> None: ...
    async def finish(self) -> None: ...
    def results(self) -> AsyncIterator[Transcript]: ...
    async def close(self) -> None: ...
    def lag_summary(self) -> dict[str, float]: ...


def parse_control(text: str) -> dict:
    """Parse a JSON control message. Anything malformed becomes {}."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def is_valid_start(message: dict) -> bool:
    text = message.get("text")
    if text is None:
        return False
    data = parse_control(text)
    return (
        data.get("type") == "start"
        and data.get("sample_rate") == EXPECTED_SAMPLE_RATE
        and data.get("encoding") == EXPECTED_ENCODING
    )


class CallSession:
    def __init__(self, ws: WebSocket, settings: Settings, stt: SttClient) -> None:
        self.ws = ws
        self.settings = settings
        self.stt = stt
        self.client_gone = False
        self.close_code = CLOSE_NORMAL
        self.close_reason = "done"
        self.stats = FrameStats()
        self.recorder: WavRecorder | None = None

    async def run(self) -> None:
        # Connect to Deepgram first: if it is down, fail before creating files.
        try:
            await self.stt.connect()
        except SttError as e:
            log.error("stt connect failed: %s", e)  # real reason: server log only
            await self._send(STT_UNAVAILABLE)      # browser gets a generic message
            await self.ws.close(code=CLOSE_INTERNAL_ERROR)
            return

        # Server picks the filename: never build a path from client input.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self.settings.recordings_dir / f"{stamp}-{uuid.uuid4().hex[:8]}.wav"
        self.recorder = WavRecorder(path, EXPECTED_SAMPLE_RATE, self.settings.max_recording_seconds)

        audio = asyncio.create_task(self._pump_audio())
        transcripts = asyncio.create_task(self._pump_transcripts())
        try:
            # Wait for WHICHEVER loop ends first. Normally the audio loop
            # (caller pressed stop or hung up). If the transcript loop ends
            # first, Deepgram failed mid-call: stop now, don't keep taking
            # audio nobody is transcribing.
            done, _ = await asyncio.wait({audio, transcripts}, return_when=asyncio.FIRST_COMPLETED)
            if transcripts in done:
                transcripts.result()  # re-raises SttError if Deepgram dropped
                raise SttError("deepgram closed the stream early")
            audio.result()            # re-raises anything unexpected (or SttError from send)
            await self.stt.finish()   # "no more audio": Deepgram flushes last words
            await asyncio.wait_for(transcripts, FLUSH_TIMEOUT_S)
        except SttError as e:
            log.error("stt failed mid-call: %s", e)
            self.close_code, self.close_reason = CLOSE_INTERNAL_ERROR, "speech service unavailable"
            await self._send(STT_UNAVAILABLE)
        except TimeoutError:
            log.warning("stt did not flush within %.0f s", FLUSH_TIMEOUT_S)
        finally:
            # Whatever happened: stop the transcript loop, close Deepgram
            # (stops billing), finish the WAV header, log the numbers.
            for task in (audio, transcripts):
                task.cancel()
            await asyncio.gather(audio, transcripts, return_exceptions=True)
            await self.stt.close()
            self.recorder.close()
            log.info(
                "call ended path=%s audio_s=%.2f frames=%s stt=%s close=%s",
                path, self.recorder.seconds, self.stats.summary(),
                self.stt.lag_summary(), self.close_reason,
            )

        if not self.client_gone:
            await self.ws.close(code=self.close_code, reason=self.close_reason)

    async def _pump_audio(self) -> None:
        while True:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                self.client_gone = True
                return
            frame = message.get("bytes")
            if frame is not None:
                if len(frame) % 2 or len(frame) > MAX_FRAME_BYTES:
                    self.close_code, self.close_reason = CLOSE_UNSUPPORTED_DATA, "bad frame size"
                    return
                try:
                    self.recorder.write(frame)
                except RecordingTooLong:
                    self.close_code, self.close_reason = CLOSE_TOO_BIG, "recording too long"
                    return
                self.stats.on_frame()
                await self.stt.send_audio(frame)
            elif message.get("text") is not None:
                if parse_control(message["text"]).get("type") == "stop":
                    return

    async def _pump_transcripts(self) -> None:
        async for t in self.stt.results():
            if t.text:  # Deepgram sends empty results during silence
                await self._send({
                    "type": "transcript",
                    "text": t.text,
                    "is_final": t.is_final,
                    "speech_final": t.speech_final,
                })

    async def _send(self, data: dict) -> None:
        if self.client_gone:
            return
        try:
            await self.ws.send_json(data)
        except (WebSocketDisconnect, RuntimeError, OSError):
            # Browser went away between our check and the send.
            self.client_gone = True
