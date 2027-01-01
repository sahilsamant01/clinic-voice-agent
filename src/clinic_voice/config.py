"""Settings loaded from the environment and .env, validated at startup.

Why this shape:
- Fail fast: a missing key stops the server at boot, not mid-call.
- SecretStr: printing settings (or a traceback that includes them) shows
  '**********' instead of the key. Read the real value with
  .get_secret_value() only at the point of use.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from clinic_voice import business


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
    # Holds names: git-ignored (D-020). Unset: the business's own file
    # (D-044 step 3), data/bookings.db for the clinic.
    bookings_path: Path | None = None
    eval_state_path: Path | None = None              # scripted eval only (D-021)
    # Web pages allowed to open the audio WebSocket (D-005). Exact match.
    # Set as JSON in .env, e.g. ALLOWED_ORIGINS='["http://localhost:8001"]'
    allowed_origins: list[str] = ["http://localhost:8000", "http://127.0.0.1:8000"]
    # Speech-to-text (D-006). URL is a setting so tests can point at a fake.
    deepgram_url: str = "wss://api.au.deepgram.com/v1/listen"   # Australian endpoint (D-031)
    deepgram_model: str = "nova-3"
    # Voice activity detection and turn ending (D-007).
    vad_model_path: Path = Path("models/silero_vad.onnx")
    turn_start_threshold: float = 0.5
    turn_end_threshold: float = 0.35
    turn_min_speech_ms: int = Field(default=150, ge=0)
    turn_silence_ms: int = Field(default=500, gt=0)
    # D-054: once the words for a pause are known, the wait for that pause
    # is shorter if they sound finished, longer if they trail off. Both at
    # turn_silence_ms = off.
    turn_done_ms: int = Field(default=350, gt=0)
    turn_more_ms: int = Field(default=900, gt=0)
    # D-055: an answer to code's spelling or phone question (was 900, D-054;
    # test voices pause at most ~250 ms between letters or digits).
    turn_spell_ms: int = Field(default=500, gt=0)
    # Ask Deepgram for final text after this much quiet, during the wait
    # (D-008). 0 = off (only ask when the turn has ended).
    early_finalize_ms: int = Field(default=100, ge=0)  # D-014 (was 200, D-008)
    # Speech must last this long to interrupt the agent (D-011).
    barge_in_min_speech_ms: int = Field(default=250, gt=0)
    # Start the LLM on a guess at the caller's words during the silence wait (D-013).
    # Greet only after this much caller audio has arrived: the mic (and a
    # Bluetooth headset's mode switch) is live by then (D-016).
    greet_after_audio_ms: int = Field(default=1000, ge=0)  # 500 clipped once on Bluetooth (D-016)
    greet_max_wait_ms: int = Field(default=2000, gt=0)
    # After the busy goodbye (D-022): end the call when the page says it
    # played, or after this long at most.
    hang_up_wait_ms: int = Field(default=10000, gt=0)
    clinic_note: bool = True  # D-024: code's note (known, needed, free times) on each request
    demo_bookings: bool = True  # a few taken slots at startup; the scripted eval turns them off (D-046 step 4)
    # Speech over the agent: duck first, stop only for real words (D-019).
    echo_guard: bool = True
    speculative_start: bool = True  # D-015: starts on final text; 49/49 adopted in scripted runs
    # After a turn ends: how long to wait for Deepgram's final text.
    finalize_timeout_ms: int = Field(default=1000, gt=0)
    # D-039: when no text (final or live) reaches within this many seconds of
    # where the caller stopped, Deepgram is behind: ask them to repeat. 0 = off.
    stt_behind_s: float = Field(default=0.5, ge=0)
    # D-039: after a missed turn, switch to a fresh Deepgram stream.
    stt_reconnect: bool = True
    # LLM replies (D-009). Fallback model: openai/gpt-oss-20b with "low".
    groq_url: str = "https://api.groq.com/openai/v1/chat/completions"
    groq_model: str = "qwen/qwen3.8-27b"
    groq_reasoning_effort: str | None = "none"
    llm_max_tokens: int = Field(default=180, gt=0)  # 120 + ~40 for the booking details (D-021)
    # Each reply is JSON enforced by Groq: what to say plus the booking details (D-021).
    llm_json_reply: bool = True
    # How the agent's earlier replies are shown to the model (D-021): "json"
    # was rejected least by Groq (probe: 14/15 vs plain 11/15).
    llm_history_format: Literal["plain", "json"] = "json"
    llm_temperature: float = Field(default=0.3, ge=0, le=2)
    llm_timeout_s: float = Field(default=3.0, gt=0)
    # D-053 (was D-035's retry): no reply text this long after sending -> send
    # it once more, keep both, use whichever answers first (0: off).
    llm_hedge_s: float = Field(default=0.7, ge=0)
    # D-036: ask the caller to spell their surname before the read-back.
    spell_names: bool = True
    spell_first_names: bool = True   # D-042: after the surname, the first name of a two-word name
    callback_name: bool = True       # D-043: after the call-back line, ask for the name and spell the surname
    llm_history_turns: int = Field(default=10, gt=0)
    # Spoken replies (D-010). Australian voices: aura-2-theia-en, aura-2-hyperion-en.
    tts_url: str = "wss://api.au.deepgram.com/v1/speak"   # Australian endpoint (D-031)
    tts_model: str = "aura-2-theia-en"
    # D-056: no sound this long after a reply's text was sent -> send it on a
    # spare connection too, use whichever makes sound first (0: no spare).
    tts_hedge_s: float = Field(default=0.5, ge=0)
    # Cap Aura's long silences (D-018). tts_max_pause_ms=0 turns this off.
    tts_max_pause_ms: int = Field(default=250, ge=0)
    # Opening silence is kept (400 > Aura's ~250 ms): it is the page's
    # cushion while Aura's first audio trickles in (D-018 live test).
    tts_max_lead_ms: int = Field(default=400, ge=0)

    @model_validator(mode="after")
    def _own_bookings(self) -> "Settings":
        if self.turn_done_ms <= self.early_finalize_ms:
            # D-054: the text is asked for at early_finalize_ms; a shorter
            # wait would end every turn before the words could count.
            raise ValueError("need turn_done_ms > early_finalize_ms")
        if self.bookings_path is None:
            self.bookings_path = business.bookings_file(business.BUSINESS_FILE)
        return self


@lru_cache
def get_settings() -> Settings:
    """One Settings instance per process. Cached so .env is read once."""
    return Settings()
