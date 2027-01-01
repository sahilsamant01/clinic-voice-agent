"""FastAPI application entry point.

Run with:  uv run uvicorn clinic_voice.app:app --reload
Then open  http://localhost:8000  in Chrome.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from clinic_voice.appointments import HOLIDAYS_UNTIL, Appointments, holidays_cover, seed_demo
from clinic_voice.booking import clinic_now
from clinic_voice.config import Settings, get_settings
from clinic_voice.latency import LatencyLog
from clinic_voice.facts import REPLY_SCHEMA
from clinic_voice.llm import GroqChat
from clinic_voice.tts import DeepgramSpeak, SpareSpeak
from clinic_voice.session import (
    CLOSE_POLICY_VIOLATION,
    CLOSE_UNSUPPORTED_DATA,
    EXPECTED_SAMPLE_RATE,
    CallSession,
    LlmClient,
    SttClient,
    TtsClient,
    is_valid_start,
)
from clinic_voice.stt import DeepgramStream
from clinic_voice.vad import SileroVad, load_model

log = logging.getLogger("clinic_voice")

STATIC_DIR = Path(__file__).parent / "static"


def deepgram_factory(settings: Settings) -> SttClient:
    return DeepgramStream(
        url=settings.deepgram_url,
        api_key=settings.deepgram_api_key,
        model=settings.deepgram_model,
        sample_rate=EXPECTED_SAMPLE_RATE,
    )


def groq_factory(settings: Settings) -> LlmClient:
    return GroqChat(
        app.state.http,
        settings.groq_api_key,
        settings.groq_model,
        url=settings.groq_url,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        reasoning_effort=settings.groq_reasoning_effort,
        timeout_s=settings.llm_timeout_s,
        hedge_s=settings.llm_hedge_s,
        response_format=(
            {"type": "json_schema", "json_schema": REPLY_SCHEMA} if settings.llm_json_reply else None),
    )


def aura_factory(settings: Settings) -> TtsClient:
    def connection() -> DeepgramSpeak:
        return DeepgramSpeak(
            url=settings.tts_url,
            api_key=settings.deepgram_api_key,
            model=settings.tts_model,
            sample_rate=EXPECTED_SAMPLE_RATE,
        )

    if not settings.tts_hedge_s:
        return connection()
    return SpareSpeak(connection(), connection(), settings.tts_hedge_s)  # D-056


def silero_factory() -> SileroVad:
    # New per-call state on the one model session loaded at startup.
    return SileroVad(app.state.vad_model)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load settings before accepting any request. If a key is missing,
    # pydantic raises here and uvicorn exits with the field name.
    settings = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s %(message)s")
    # Same fail-fast rule for the model: missing or swapped file = no start.
    app.state.vad_model = load_model(settings.vad_model_path)
    app.state.latency_log = LatencyLog(settings.latency_log_path)
    app.state.appointments = Appointments(settings.bookings_path)
    if settings.demo_bookings:   # off for the scripted eval (D-046 step 4)
        seed_demo(app.state.appointments, clinic_now())  # a few taken slots, once
    if not holidays_cover(clinic_now()):
        # D-041: past this date public holidays would be booked like any weekday.
        log.warning("public holiday list ends %s, inside the booking window: add next year's dates",
                    HOLIDAYS_UNTIL.isoformat())
    # One HTTP client for the process: LLM requests reuse its connections.
    app.state.http = httpx.AsyncClient()
    yield
    await app.state.http.aclose()
    app.state.latency_log.close()
    app.state.appointments.close()


app = FastAPI(title="clinic-voice", lifespan=lifespan)
# How each call gets its speech-to-text client. Tests replace this with a
# fake so they never spend Deepgram credit.
app.state.stt_factory = deepgram_factory
app.state.vad_factory = silero_factory
app.state.llm_factory = groq_factory
app.state.tts_factory = aura_factory


@app.get("/health")
async def health() -> dict[str, str]:
    # Deliberately says nothing about configuration: health endpoints are
    # often exposed publicly, and "which keys are set" is attacker info.
    return {"status": "ok"}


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

    # 1. The first message must describe the audio format.
    first = await ws.receive()
    if first["type"] == "websocket.disconnect":
        return
    if not is_valid_start(first):
        await ws.close(code=CLOSE_UNSUPPORTED_DATA, reason="expected start message")
        return

    # 2. The call itself.
    await CallSession(
        ws,
        settings,
        stt=app.state.stt_factory(settings),
        stt_factory=lambda: app.state.stt_factory(settings),  # D-039: reconnects
        vad=app.state.vad_factory(),
        llm=app.state.llm_factory(settings),
        tts=app.state.tts_factory(settings),
        latency=app.state.latency_log,
        appointments=app.state.appointments,
    ).run()


# Mounted last so /health and /ws/audio take priority over static files.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
