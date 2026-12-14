"""A stand-in for the browser page's speaker, for the scripted run (D-012).

The real page plays the agent's audio through an AudioWorklet and tells the
server "started", "ended" (after 200 ms with nothing to play) and, when
told to stop, "stopped, N ms were heard". The server needs those messages:
without "ended" it believes the agent is still talking, and every caller
turn would count as an interruption.

This class does the same bookkeeping with arithmetic instead of sound:
audio plays at real speed from the moment it arrives, and if more audio
arrives after the queue ran dry, it plays from then (like the worklet).
The clock is passed in, so the tests can use exact made-up times.
"""

BYTES_PER_S = 32000  # 16 kHz, 16-bit mono
DRAIN_S = 0.2        # same as the worklet's DRAIN_MS


class SimPage:
    def __init__(self) -> None:
        self.turn: int | None = None
        self.started_at: float | None = None
        self.play_end = 0.0      # when the queued audio will have finished
        self.queued_s = 0.0      # seconds of audio received for this turn
        self.playing = False

    def audio_start(self, turn: int) -> None:
        self.turn = turn
        self.started_at = None
        self.queued_s = 0.0

    def audio(self, nbytes: int, now: float) -> list[dict]:
        """Agent audio arrived. Returns the messages the page would send."""
        out = []
        seconds = nbytes / BYTES_PER_S
        if self.started_at is None:
            self.started_at = now
            self.play_end = now
            self.playing = True
            out.append({"type": "playback_started", "turn": self.turn})
        self.play_end = max(self.play_end, now) + seconds
        self.queued_s += seconds
        return out

    def played_ms(self, now: float) -> float:
        """How much of this turn's audio has come out of the 'speaker'."""
        if self.started_at is None:
            return 0.0
        left = max(0.0, self.play_end - now)
        return round((self.queued_s - left) * 1000, 1)  # 0.1 ms: no float noise

    def tick(self, now: float) -> list[dict]:
        """Call often: reports 'ended' once nothing has played for 200 ms."""
        if self.playing and now >= self.play_end + DRAIN_S:
            self.playing = False
            return [{"type": "playback_ended", "turn": self.turn}]
        return []

    def stop(self, now: float) -> list[dict]:
        """The server sent audio_stop (a barge-in): go quiet, report heard ms."""
        out = [{"type": "playback_stopped", "turn": self.turn, "played_ms": round(self.played_ms(now))}]
        self.playing = False
        self.started_at = None
        self.queued_s = 0.0
        self.play_end = now
        return out
