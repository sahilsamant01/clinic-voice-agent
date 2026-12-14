"""Per-turn latency events, one JSON line each.

Usage (from later steps):
    log = LatencyLog(settings.latency_log_path)
    log.mark(session_id, turn, Event.SPEECH_END)
    ...
    log.mark(session_id, turn, Event.PLAYBACK_STARTED)

The report (clinic_voice.latency_report) reads the file back and works out
p50/p95 for each stage.
"""

import json
import time
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path


class Event(StrEnum):
    """Pipeline stages, in the order they happen in a normal turn.

    SPEECH_END is the turn's zero point: every other event is measured as
    "milliseconds after the caller stopped talking".
    """

    SPEECH_END = "speech_end"
    TURN_END = "turn_end"  # when our detector DECIDED the turn was over
    STT_FINAL = "stt_final"
    LLM_FIRST_TOKEN = "llm_first_token"
    FIRST_SENTENCE = "first_sentence"
    TTS_FIRST_BYTE = "tts_first_byte"
    AUDIO_SENT = "audio_sent"
    PLAYBACK_STARTED = "playback_started"
    # Barge-in (D-011), keyed by the INTERRUPTING turn. Not turn-latency
    # stages: the report shows them in their own section.
    BARGE_IN_SPEECH = "barge_in_speech"  # caller's interrupting speech began
    AGENT_STOPPED = "agent_stopped"      # page confirmed the agent is silent
    AGENT_DUCKED = "agent_ducked"        # echo guard: "duck" sent, agent backs off (D-019)


TURN_STAGES = list(Event)[: list(Event).index(Event.PLAYBACK_STARTED) + 1]


class LatencyLog:
    def __init__(self, path: Path, clock: Callable[[], float] = time.monotonic) -> None:
        # clock is a parameter so tests can pass a fake one and get exact,
        # repeatable numbers instead of whatever the real clock says.
        self._clock = clock
        path.parent.mkdir(parents=True, exist_ok=True)
        # "a" = append: never erase earlier runs.
        # buffering=1 = line-buffered: each line goes to the OS as soon as
        # it ends with "\n", so a crash does not lose earlier events.
        self._file = path.open("a", buffering=1, encoding="utf-8")

    def mark(self, session: str, turn: int, event: Event | str, at: float | None = None) -> float:
        """Record that `event` happened now, or at `at` (same clock) if it
        happened earlier, e.g. speech_end, which we only know in hindsight.
        Returns the timestamp used."""
        event = Event(event)  # raises ValueError on a typo like "stt_finl"
        t = self._clock() if at is None else at
        line = {"session": session, "turn": turn, "event": event.value, "t": round(t, 6)}
        self._file.write(json.dumps(line) + "\n")
        return t

    def close(self) -> None:
        self._file.close()
