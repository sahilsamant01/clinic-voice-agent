"""Read logs/latency.jsonl and print p50/p95 per pipeline stage.

Run:  uv run python -m clinic_voice.latency_report [path]

Every number is "milliseconds after the caller stopped talking"
(speech_end). The last row, playback_started, is the full turn latency:
the number the 1.2 s p95 target is about.
"""

import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from clinic_voice.latency import TURN_STAGES, Event

TARGET_P95_MS = 1200.0
BARGE_IN_TARGET_P95_MS = 300.0

TurnKey = tuple[str, int]  # (session, turn)


@dataclass
class LoadedLog:
    turns: dict[TurnKey, dict[Event, float]] = field(default_factory=dict)
    bad_lines: int = 0


def load(path: Path) -> LoadedLog:
    """Group events by (session, turn). First occurrence of an event wins."""
    turns: dict[TurnKey, dict[Event, float]] = defaultdict(dict)
    bad = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = (str(row["session"]), int(row["turn"]))
                event = Event(row["event"])
                t = float(row["t"])
            except (ValueError, KeyError, TypeError):
                # A half-written last line after a crash lands here.
                bad += 1
                continue
            turns[key].setdefault(event, t)
    return LoadedLog(turns=dict(turns), bad_lines=bad)


def is_complete(events: dict[Event, float]) -> bool:
    return Event.SPEECH_END in events and Event.PLAYBACK_STARTED in events


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile: always returns one of the real values.

    Sort, then take the value at rank ceil(p% of n). For 20 values,
    p95 is the 19th: the second-worst turn.
    """
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def report(log: LoadedLog) -> str:
    complete = {k: ev for k, ev in log.turns.items() if is_complete(ev)}
    incomplete = len(log.turns) - len(complete)

    lines = [
        f"turns: {len(complete)} complete, {incomplete} incomplete, "
        f"{log.bad_lines} unreadable lines",
    ]
    # Stage rows use every turn that has a starting point, complete or not:
    # an interrupted turn still tells us how fast STT was. Only the final
    # PASS/FAIL line needs complete turns.
    started = [ev for ev in log.turns.values() if Event.SPEECH_END in ev]
    if not started:
        lines.append("no turns with speech_end to report")
        lines.extend(barge_in_lines(log))
        return "\n".join(lines)

    lines.append("")
    lines.append(f"{'ms after speech_end':<22}{'n':>5}{'p50':>8}{'p95':>8}{'max':>8}")
    for event in TURN_STAGES[1:]:  # skip SPEECH_END itself (always 0)
        ms = [(ev[event] - ev[Event.SPEECH_END]) * 1000 for ev in started if event in ev]
        if not ms:
            lines.append(f"{event.value:<22}{0:>5}{'-':>8}{'-':>8}{'-':>8}")
            continue
        lines.append(
            f"{event.value:<22}{len(ms):>5}{percentile(ms, 50):>8.0f}"
            f"{percentile(ms, 95):>8.0f}{max(ms):>8.0f}"
        )

    lines.append("")
    if not complete:
        lines.append("turn latency: no complete turns yet (needs playback_started)")
    else:
        turn_ms = [(ev[Event.PLAYBACK_STARTED] - ev[Event.SPEECH_END]) * 1000 for ev in complete.values()]
        p95 = percentile(turn_ms, 95)
        verdict = "PASS" if p95 < TARGET_P95_MS else "FAIL"
        lines.append(f"turn latency p95 = {p95:.0f} ms, target < {TARGET_P95_MS:.0f} ms: {verdict}")
    lines.extend(barge_in_lines(log))
    return "\n".join(lines)


def _gaps_ms(log: LoadedLog, end: Event) -> list[float]:
    return [
        (ev[end] - ev[Event.BARGE_IN_SPEECH]) * 1000
        for ev in log.turns.values()
        if Event.BARGE_IN_SPEECH in ev and end in ev
    ]


def barge_in_lines(log: LoadedLog) -> list[str]:
    """Caller starts talking over the agent -> agent backs off (D-011).
    With the echo guard (D-019) "backs off" is the duck, which has the
    target; the full stop comes once real words are heard."""
    ducked = _gaps_ms(log, Event.AGENT_DUCKED)
    stopped = _gaps_ms(log, Event.AGENT_STOPPED)
    timed, label = (ducked, "barge-in, agent backs off (duck)") if ducked else (stopped, "barge-in")
    if not timed:
        return []
    p95 = percentile(timed, 95)
    verdict = "PASS" if p95 < BARGE_IN_TARGET_P95_MS else "FAIL"
    lines = [
        f"{label}: n={len(timed)} p50={percentile(timed, 50):.0f} ms, p95 = {p95:.0f} ms, "
        f"target < {BARGE_IN_TARGET_P95_MS:.0f} ms: {verdict}",
    ]
    if ducked and stopped:
        lines.append(f"barge-in, full stop after real words: n={len(stopped)} "
                     f"p50={percentile(stopped, 50):.0f} ms, p95 = {percentile(stopped, 95):.0f} ms")
    return lines


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else Path("logs/latency.jsonl")
    if not path.exists():
        print(f"no log at {path}", file=sys.stderr)
        return 1
    print(report(load(path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
