"""Cap the long silences in Aura's speech before it reaches the caller (D-018).

Aura-2 pauses 300-500 ms at a comma and 640-700 ms between sentences, and
opens every reply with ~250 ms of silence. Speech is never held back here:
only silence inside a reply waits, to see whether more silence (dropped)
or speech (the kept tail goes out first) comes next. Opening silence is
sent at once, up to its cap.
"""

from array import array

WINDOW_MS = 20
QUIET_RMS = 300  # 16-bit samples; Aura's pauses measure ~0, its speech thousands


class PauseCapper:
    def __init__(self, sample_rate: int, max_pause_ms: int, max_lead_ms: int) -> None:
        self.enabled = max_pause_ms > 0
        self._bytes_per_ms = sample_rate * 2 / 1000
        self._window = int(WINDOW_MS * self._bytes_per_ms)
        pause = self._bytes(max_pause_ms)
        self._head = pause // 2 // 2 * 2         # first half of a pause goes out at once
        self._tail = pause - self._head          # last half waits for the speech after it
        self._lead = self._bytes(max_lead_ms)
        self._rem = b""                          # under one window, waiting for more
        self._held = bytearray()                 # silence not yet sent
        self._head_left = self._head
        self._voiced = False                     # has this reply's speech started?
        self._lead_sent = 0                      # opening silence already sent
        self.trimmed_bytes = 0
        self.lead_trimmed_bytes = 0

    def _bytes(self, ms: int) -> int:
        return int(ms * self._bytes_per_ms) // 2 * 2

    def start_reply(self) -> None:
        """A new reply begins: drop what's held (its silence belongs to the old one)."""
        self._rem = b""
        self._held.clear()
        self._head_left = self._head
        self._voiced = False
        self._lead_sent = 0

    def feed(self, pcm: bytes) -> bytes:
        if not self.enabled:
            return pcm
        data = self._rem + pcm
        cut = len(data) - len(data) % self._window
        self._rem = data[cut:]
        return b"".join(self._step(data[i:i + self._window]) for i in range(0, cut, self._window))

    def end(self) -> bytes:
        """End of a sentence: settle the part-window. Held silence stays held,
        since the next sentence's opening silence continues the same pause."""
        if not self.enabled or not self._rem:
            return b""
        rest, self._rem = self._rem, b""
        return self._step(rest)

    def _step(self, window: bytes) -> bytes:
        if not _quiet(window):
            out = bytes(self._held) + window
            self._held.clear()
            self._head_left = self._head
            self._voiced = True
            return out
        if not self._voiced:
            # The reply's opening silence: send what we keep AT ONCE (holding
            # it delayed the first byte to the page by ~250 ms, D-018), and
            # drop any beyond the cap as it comes.
            out = window[:max(0, self._lead - self._lead_sent)]
            self._lead_sent += len(out)
            extra = len(window) - len(out)
            self.trimmed_bytes += extra
            self.lead_trimmed_bytes += extra
            return out
        head = window[:self._head_left]
        self._head_left -= len(head)
        self._held += window[len(head):]
        self._drop_front(self._tail)
        return head

    def _drop_front(self, keep: int) -> None:
        extra = len(self._held) - keep
        if extra > 0:
            del self._held[:extra]
            self.trimmed_bytes += extra

    @property
    def trimmed_ms(self) -> float:
        return self.trimmed_bytes / self._bytes_per_ms

    @property
    def lead_trimmed_ms(self) -> float:
        return self.lead_trimmed_bytes / self._bytes_per_ms

    def summary(self) -> dict:
        return {"trimmed_ms": round(self.trimmed_ms), "lead_trimmed_ms": round(self.lead_trimmed_ms)}


def _quiet(window: bytes) -> bool:
    samples = array("h")
    samples.frombytes(window[:len(window) // 2 * 2])
    if not samples:
        return True
    return sum(s * s for s in samples) / len(samples) < QUIET_RMS * QUIET_RMS
