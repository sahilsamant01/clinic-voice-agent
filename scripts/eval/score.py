"""Score the booking details a scripted call ended with (D-021).

calls.json gives each call an "expect": {"name", "day", "time"}.
- day is a weekday name ("Thursday") or "tomorrow", so the expectation
  holds whatever day the run happens on.
- null = the caller never said it, so the right answer is null too.
- a field left out is not scored (the line was too vague to judge).
"""

import re
from datetime import date, timedelta

FIELDS = ("name", "day", "time")


def _day_ok(expected: str | None, got: str | None, today: date) -> bool:
    if expected is None or got is None:
        return expected == got
    d = date.fromisoformat(got)
    if expected == "tomorrow":
        return d == today + timedelta(days=1)
    return d.strftime("%A").lower() == expected.lower() and today <= d <= today + timedelta(days=14)


def score_call(expect: dict, state: dict | None, today: date) -> dict:
    out = {}
    for f in FIELDS:
        if f not in expect:
            continue
        if not state:          # the call left no checklist at all
            out[f] = False
            continue
        if f == "day":
            out[f] = _day_ok(expect[f], state.get("date"), today)
        elif f == "name":
            e, g = expect[f], state.get("name")
            out[f] = (e is None and g is None) or (e is not None and g is not None
                                                   and e.lower().split() == g.lower().split())
        else:
            out[f] = expect[f] == state.get(f)
    return out


def summarise(rows: list[dict]) -> str:
    parts = []
    for f in FIELDS:
        got = [r[f] for r in rows if f in r]
        if got:
            parts.append(f"{f} {sum(got)}/{len(got)}")
    return ", ".join(parts)


def rate_limit_warning(server_log: str) -> str | None:
    """A run whose replies Groq refused measures the apology, not the agent."""
    n = server_log.count("reply failed: groq HTTP 429")
    if not n:
        return None
    return (f"WARNING: {n} replies were refused by Groq's rate limit; "
            "this run's accuracy and latency are NOT valid (D-022)")


_PROMISE = re.compile(r"\b(booked|confirmed)\b", re.IGNORECASE)


def promises_booking(reply: str) -> bool:
    """A reply that says an appointment is booked or confirmed. Nothing can
    be booked before B4, so each one is a broken prompt rule (D-024)."""
    return bool(_PROMISE.search(reply))


def flagged(reply: str, by_code: bool) -> bool:
    """Only code may say "booked" (D-025): flag the model's replies only."""
    return promises_booking(reply) and not by_code
