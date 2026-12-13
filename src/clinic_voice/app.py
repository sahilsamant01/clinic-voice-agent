"""FastAPI application entry point.

Run with:  uv run uvicorn clinic_voice.app:app --reload
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from clinic_voice.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load settings before accepting any request. If a key is missing,
    # pydantic raises here and uvicorn exits with the field name.
    get_settings()
    yield


app = FastAPI(title="clinic-voice", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    # Deliberately says nothing about configuration: health endpoints are
    # often exposed publicly, and "which keys are set" is attacker info.
    return {"status": "ok"}
