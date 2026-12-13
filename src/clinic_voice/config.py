"""Settings loaded from the environment and .env, validated at startup.

Why this shape:
- Fail fast: a missing key stops the server at boot, not mid-call.
- SecretStr: printing settings (or a traceback that includes them) shows
  '**********' instead of the key. Read the real value with
  .get_secret_value() only at the point of use.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # min_length=1: a blank line like 'GROQ_API_KEY=' (as in .env.example)
    # must fail at boot, not turn into a 401 on the first call.
    deepgram_api_key: SecretStr = Field(min_length=1)
    groq_api_key: SecretStr = Field(min_length=1)

    # Where step 1 saves mic recordings. Gitignored.
    recordings_dir: Path = Path("recordings")
    # Cap per recording so a client cannot fill the disk.
    max_recording_seconds: int = Field(default=600, gt=0)
    # Per-turn latency events (step 2). Gitignored.
    latency_log_path: Path = Path("logs/latency.jsonl")
    # Web pages allowed to open the audio WebSocket (D-005). Exact match.
    # Set as JSON in .env, e.g. ALLOWED_ORIGINS='["http://localhost:8001"]'
    allowed_origins: list[str] = ["http://localhost:8000", "http://127.0.0.1:8000"]
    # Speech-to-text (D-006). URL is a setting so tests can point at a fake.
    deepgram_url: str = "wss://api.deepgram.com/v1/listen"
    deepgram_model: str = "nova-3"


@lru_cache
def get_settings() -> Settings:
    """One Settings instance per process. Cached so .env is read once."""
    return Settings()
