"""FastAPI application entry point.

Run with:  uv run uvicorn clinic_voice.app:app --reload
Then open  http://localhost:8000  in Chrome.
"""

import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from clinic_voice.config import get_settings
from clinic_voice.recorder import FrameStats, RecordingTooLong, WavRecorder

log = logging.getLogger("clinic_voice")

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_ENCODING = "linear16"
# One second of 16 kHz 16-bit audio. Real frames are 640 bytes (20 ms);
# anything far bigger is a buggy or hostile client.
MAX_FRAME_BYTES = EXPECTED_SAMPLE_RATE * 2

# WebSocket close codes (RFC 6455)
CLOSE_UNSUPPORTED_DATA = 1003
CLOSE_POLICY_VIOLATION = 1008
CLOSE_TOO_BIG = 1009

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load settings before accepting any request. If a key is missing,
    # pydantic raises here and uvicorn exits with the field name.
    get_settings()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s %(message)s")
    yield


app = FastAPI(title="clinic-voice", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    # Deliberately says nothing about configuration: health endpoints are
    # often exposed publicly, and "which keys are set" is attacker info.
    return {"status": "ok"}


def _parse_control(text: str) -> dict:
    """Parse a JSON control message. Anything malformed becomes {}."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _control_type(text: str) -> object:
    return _parse_control(text).get("type")


def _valid_start(message: dict) -> bool:
    text = message.get("text")
    if text is None:
        return False
    data = _parse_control(text)
    return (
        data.get("type") == "start"
        and data.get("sample_rate") == EXPECTED_SAMPLE_RATE
        and data.get("encoding") == EXPECTED_ENCODING
    )


@app.websocket("/ws/audio")
async def audio_ws(ws: WebSocket) -> None:
    settings = get_settings()

    # 0. Only our own page may connect (D-005). Checked BEFORE accept():
    # closing an un-accepted WebSocket makes the server answer the
    # handshake with HTTP 403, so nothing downstream ever starts.
    origin = ws.headers.get("origin")
    if origin not in settings.allowed_origins:  # exact match, not startswith
        log.warning("rejected websocket origin=%r", origin)  # %r: no log injection
        await ws.close(code=CLOSE_POLICY_VIOLATION)
        return

    await ws.accept()

    # 1. Handshake: the first message must describe the audio format.
    first = await ws.receive()
    if first["type"] == "websocket.disconnect":
        return
    if not _valid_start(first):
        await ws.close(code=CLOSE_UNSUPPORTED_DATA, reason="expected start message")
        return

    # Server picks the filename: never build a path from client input.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = settings.recordings_dir / f"{stamp}-{uuid.uuid4().hex[:8]}.wav"
    recorder = WavRecorder(path, EXPECTED_SAMPLE_RATE, settings.max_recording_seconds)
    stats = FrameStats()
    client_gone = False
    close_code, close_reason = 1000, "done"

    # 2. Frames until stop, disconnect or a limit.
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                client_gone = True
                break
            frame = message.get("bytes")
            if frame is not None:
                if len(frame) % 2 or len(frame) > MAX_FRAME_BYTES:
                    close_code, close_reason = CLOSE_UNSUPPORTED_DATA, "bad frame size"
                    break
                recorder.write(frame)
                stats.on_frame()
            elif message.get("text") is not None:
                if _control_type(message["text"]) == "stop":
                    break
    except RecordingTooLong:
        close_code, close_reason = CLOSE_TOO_BIG, "recording too long"
    finally:
        # 3. Always finish the WAV header, whatever happened above.
        recorder.close()
        log.info(
            "recording saved path=%s audio_s=%.2f %s close=%s",
            path, recorder.seconds, stats.summary(), close_reason,
        )

    if not client_gone:
        await ws.close(code=close_code, reason=close_reason)


# Mounted last so /health and /ws/audio take priority over static files.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
