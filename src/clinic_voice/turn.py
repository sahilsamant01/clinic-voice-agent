"""Decide when the caller starts talking and when their turn has ended.

Pure logic: speech probabilities and audio times go in, events come out.
No audio, no network, no clock. That makes every rule testable with
exact made-up numbers.

States:

  SILENT ──p≥start──► PENDING ──held ≥ min_speech──► SPEAKING   (emit SpeechStarted)
                        │ p<end                        │ p<end
                        ▼                              ▼
                      SILENT                        ENDING ──quiet ≥ early──► (emit SilenceHeld, once)
                                                       │    ──quiet ≥ silence──► SILENT (emit TurnEnded)
                                                       │ p≥start
                                                       ▼
                                                    SPEAKING   (it was a pause, not the end)

Two thresholds (start 0.5, end 0.35) are *hysteresis*: a score hovering
around one line can't flip the state back and forth every 32 ms.

While the agent is talking (`agent_has_floor`, set by the session) speech
must last barge_in_min_speech_s instead of min_speech_s before it counts:
a short "mm", a cough or a blip of the agent's own echo should not cut the
agent off (D-011).

The silence wait can change per pause (D-054): once the caller's words for
the pause are known, the session calls set_pause_wait with a shorter wait
(the words sound finished) or a longer one (they trail off). It lasts only
for that pause: every new pause starts again with the usual wait.
"""

from dataclasses import dataclass
from enum import Enum, auto

# D-054: the words that leave a sentence unfinished when they come last.
# Fillers count even before a question mark ("Um?"); connecting words only
# before other endings, so "Can you fit me in?" still sounds finished.
FILLERS = frozenset({"um", "umm", "uh", "uhh", "uhm", "er", "erm", "hmm", "mm"})
CONNECTORS = frozenset({"and", "or", "but", "so", "because", "like", "the", "a", "an",
                        "at", "for", "to", "on", "with", "my"})
TRAILING = (",", "-", "\u2013", "\u2014", "...", "\u2026")


def words_sound(text: str) -> str | None:
    """D-054: "more" if the words trail off (a comma, dash or "..." at the
    end, or a filler or connecting word last), "done" if they end a
    sentence (. ? !), None if neither (no punctuation, or no words)."""
    text = text.strip()
    if not text:
        return None
    parts = text.split()
    last = parts[-1].strip(".,?!;:\"'\u2013\u2014\u2026-").casefold()
    if text.endswith(TRAILING) or last in FILLERS:
        return "more"
    if text.endswith("?"):
        return "done"
    if last in CONNECTORS:
        return "more"
    if text.endswith((".", "!")):
        return "done"
    return None


@dataclass(frozen=True)
class TurnConfig:
    start_threshold: float = 0.5
    end_threshold: float = 0.35
    min_speech_s: float = 0.15   # shorter blips (cough, click) are ignored
    silence_s: float = 0.5       # quiet this long ends the turn
    early_s: float = 0.2         # quiet this long: ask STT for text early (0 = off)
    barge_in_min_speech_s: float = 0.25  # min_speech while the agent is talking

    def __post_init__(self) -> None:
        if not 0 < self.end_threshold <= self.start_threshold < 1:
            raise ValueError("need 0 < end_threshold <= start_threshold < 1")
        if not 0 <= self.early_s < self.silence_s:
            raise ValueError("need 0 <= early_s < silence_s")
        if self.barge_in_min_speech_s < self.min_speech_s:
            raise ValueError("need barge_in_min_speech_s >= min_speech_s")


@dataclass(frozen=True)
class SpeechStarted:
    at_s: float          # audio time the speech began


@dataclass(frozen=True)
class SilenceHeld:
    """The caller has been quiet for early_s. Not the end of the turn yet,
    but likely: a good moment to ask speech-to-text for final text (D-008)."""

    quiet_since_s: float


@dataclass(frozen=True)
class SpeechResumed:
    """The caller spoke again after a SilenceHeld: it was a pause, not the
    end. Anything started early on that guess is now stale (D-013)."""

    at_s: float


@dataclass(frozen=True)
class TurnEnded:
    speech_start_s: float
    speech_end_s: float  # end of the last speech audio: latency starts HERE
    decided_at_s: float  # when we were sure (speech_end_s + ~silence_s)
    wait_s: float = 0.5  # D-054: the silence wait this pause used


TurnEvent = SpeechStarted | SilenceHeld | SpeechResumed | TurnEnded


class State(Enum):
    SILENT = auto()
    PENDING = auto()
    SPEAKING = auto()
    ENDING = auto()


class TurnDetector:
    def __init__(self, config: TurnConfig = TurnConfig()) -> None:
        self.config = config
        self.state = State.SILENT
        self._speech_start_s = 0.0
        self._quiet_since_s = 0.0
        self._early_sent = False  # SilenceHeld at most once per pause
        self._pause_wait_s: float | None = None  # D-054: this pause's wait, if the words set one
        self.agent_has_floor = False  # set by the session before each window

    def feed(self, prob: float, window_end_s: float, window_s: float) -> TurnEvent | None:
        """One VAD window: its speech probability and where it ends in audio time."""
        c = self.config
        window_start_s = window_end_s - window_s

        if self.state is State.SILENT:
            if prob >= c.start_threshold:
                self._speech_start_s = window_start_s
                self.state = State.PENDING
                return self._check_pending(window_end_s)

        elif self.state is State.PENDING:
            if prob < c.end_threshold:
                self.state = State.SILENT  # too short: a blip, not speech
            else:
                return self._check_pending(window_end_s)

        elif self.state is State.SPEAKING:
            if prob < c.end_threshold:
                self._quiet_since_s = window_start_s
                self._early_sent = False
                self._pause_wait_s = None  # every pause starts with the usual wait (D-054)
                self.state = State.ENDING
                return self._check_ending(window_end_s)

        elif self.state is State.ENDING:
            if prob >= c.start_threshold:
                self.state = State.SPEAKING  # just a pause mid-sentence
                if self._early_sent:
                    return SpeechResumed(at_s=window_start_s)
            elif prob < c.end_threshold:
                return self._check_ending(window_end_s)
            # between the thresholds: neither clearly speech nor clearly
            # quiet; keep waiting without resetting the quiet timer

        return None

    @property
    def pause_started_s(self) -> float | None:
        """Audio time the current pause began, while the caller is quiet but
        the turn has not ended yet; otherwise None (D-015)."""
        return self._quiet_since_s if self.state is State.ENDING else None

    def set_pause_wait(self, wait_s: float) -> None:
        """D-054: use this silence wait for the current pause only. A wait
        already passed ends the turn at the next quiet window; one set while
        the caller is talking is dropped when their next pause starts."""
        if wait_s <= 0:
            raise ValueError("need wait_s > 0")
        self._pause_wait_s = wait_s

    def _check_pending(self, now_s: float) -> SpeechStarted | None:
        c = self.config
        needed = c.barge_in_min_speech_s if self.agent_has_floor else c.min_speech_s
        if now_s - self._speech_start_s >= needed - 1e-9:
            self.state = State.SPEAKING
            return SpeechStarted(at_s=self._speech_start_s)
        return None

    def _check_ending(self, now_s: float) -> SilenceHeld | TurnEnded | None:
        quiet_for = now_s - self._quiet_since_s
        wait_s = self._pause_wait_s if self._pause_wait_s is not None else self.config.silence_s
        if quiet_for >= wait_s - 1e-9:
            self.state = State.SILENT
            return TurnEnded(
                speech_start_s=self._speech_start_s,
                speech_end_s=self._quiet_since_s,
                decided_at_s=now_s,
                wait_s=wait_s,
            )
        if self.config.early_s and not self._early_sent and quiet_for >= self.config.early_s - 1e-9:
            self._early_sent = True
            return SilenceHeld(quiet_since_s=self._quiet_since_s)
        return None
