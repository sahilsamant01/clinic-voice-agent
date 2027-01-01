"""Score the booking details a scripted call ended with (D-021).

calls.json gives each call an "expect": {"name", "day", "time"}, and
D-046 step 4 "service" and "phone" for calls that book them.
- day is a weekday name ("Thursday") or "tomorrow", so the expectation
  holds whatever day the run happens on.
- null = the caller never said it, so the right answer is null too.
- a field left out is not scored (the line was too vague to judge).
"""

import re
from datetime import date, time, timedelta

from clinic_voice.appointments import WORKDAYS, holiday_name
from clinic_voice.latency_report import percentile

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


# --- D-026: booking completion ---------------------------------------------

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def _expected_date(day: str, today: date) -> date:
    """The date the script's day word most likely means: tomorrow, or the
    next such weekday after today (as D-023 reads it)."""
    if day == "tomorrow":
        return today + timedelta(days=1)
    ahead = (_WEEKDAYS.index(day.lower()) - today.weekday()) % 7 or 7
    return today + timedelta(days=ahead)


def bookable(expect: dict, today: date, is_free) -> str | None:
    """Why a call expected to book CAN'T on this run's date, or None.
    `is_free(date, time)` asks the run's calendar, for the call's own
    service (D-046 step 4): an earlier call, or a demo booking where the
    run keeps them, may already hold the slot."""
    if not expect.get("booked"):
        return None
    if expect["day"].lower() == _WEEKDAYS[today.weekday()]:
        # D-032: the agent asks "today or next week?", which no script answers.
        return f"{expect['day']} is today: the agent asks which one (D-032)"
    d, t = _expected_date(expect["day"], today), time.fromisoformat(expect["time"])
    if d.weekday() not in WORKDAYS:   # D-044: the file's open days
        return f"{expect['day']} is {d:%A}: closed"
    if name := holiday_name(d):   # D-041
        return f"{expect['day']} is {d:%A} {d.day} {d:%B}: closed ({name} public holiday)"
    if not is_free(d, t):
        return f"{d:%A} {d.day} {d:%B} {expect['time']} already taken"
    return None


def _same_name(a: str | None, b: str | None) -> bool:
    return a is not None and b is not None and a.lower().split() == b.lower().split()


def score_booking(expect: dict, state: dict | None, today: date) -> dict | None:
    """Did the call book what it should? None when the call has no
    "booked" expectation. A wrong booking (when none was wanted, or another
    slot) must never happen; a misheard name is shown apart."""
    if "booked" not in expect:
        return None
    slot = (state or {}).get("booked_slot")
    booked = slot is not None
    right_slot = name_right = None
    if booked:
        right_slot = bool(expect["booked"]) and _day_ok(expect.get("day"), slot["date"], today) \
            and slot["time"] == expect.get("time") \
            and ("service" not in expect or slot.get("service") == expect["service"])   # D-046 step 4
        if expect.get("name"):
            name_right = _same_name(expect["name"], slot["name"])
    return {"expected": bool(expect["booked"]), "booked": booked, "right_slot": right_slot,
            "name_right": name_right, "wrong": booked and not right_slot}


def said_ok(expect: dict, replies: list[str]) -> bool | None:
    """The phrase a call must hear (cancel and move: the call-back line)."""
    if "said" not in expect:
        return None
    return any(expect["said"].lower() in r.lower() for r in replies)


def score_callback(expect: dict, state: dict | None) -> dict | None:
    """D-043: a call that should hear the call-back line should also leave a
    saved call-back, with the right reason and name. None for other calls."""
    if "said" not in expect:
        return None
    cb = (state or {}).get("callback_saved")
    if not cb:
        return {"saved": False, "reason_right": None, "name_right": None}
    return {"saved": True,
            "reason_right": cb["reason"] == expect["reason"] if "reason" in expect else None,
            "name_right": _same_name(cb["name"], expect.get("name")) if expect.get("name") else None}


def callback_line(expect: dict, state: dict | None, score: dict) -> str:
    if not score["saved"]:
        return "NOT saved"
    cb = state["callback_saved"]
    mark = lambda ok: "" if ok is None else " (right)" if ok else " (WRONG)"
    return (f"saved, reason {cb['reason']}{mark(score['reason_right'])}, "
            f"name {cb['name']!r}{mark(score['name_right'])}, day {cb['date']}, time {cb['time']}")


def summarise_bookings(rows: list[dict]) -> str:
    scored = [r["score"] for r in rows if r.get("score")]
    done = [r for r in rows if r.get("score") and r["score"]["expected"] and r["score"]["right_slot"]]
    want = [s for s in scored if s["expected"]]
    names = [r["score"]["name_right"] for r in done if r["score"]["name_right"] is not None]
    phones = [r["phone"] for r in done if r.get("phone") is not None]   # D-046 step 4
    said = [r["said"] for r in rows if r.get("said") is not None]
    excluded = [r["excluded"] for r in rows if r.get("excluded")]
    out = (f"completed {len(done)}/{len(want)}, WRONG bookings {sum(s['wrong'] for s in scored)}, "
           f"name right {sum(names)}/{len(names)}, call-back line {sum(said)}/{len(said)}, "
           f"turns to a booking {[r['turns'] for r in done]}")
    cbs = [r["callback"] for r in rows if r.get("callback")]
    if cbs:   # D-043
        reasons = [c["reason_right"] for c in cbs if c["reason_right"] is not None]
        cb_names = [c["name_right"] for c in cbs if c["name_right"] is not None]
        out += (f", call-backs saved {sum(c['saved'] for c in cbs)}/{len(cbs)} "
                f"(reason right {sum(reasons)}/{len(reasons)}, name right {sum(cb_names)}/{len(cb_names)})")
    if phones:
        out += f", phone right {sum(phones)}/{len(phones)}"
    if excluded:
        out += f"; excluded {len(excluded)} ({'; '.join(excluded)})"
    return out


def phone_right(expect: dict, booked_phone: str | None) -> bool | None:
    """D-046 step 4: was the booking saved with the caller's number? None
    when the call expects no phone. Read from the run's own bookings file:
    the eval-state file keeps only a code (D-046 step 3)."""
    if "phone" not in expect:
        return None
    return booked_phone == expect["phone"]


def model_label(env: dict, main_model: str) -> str:
    """Which model the run used (D-027): any model but the main one is a
    practice run, marked so its numbers are never quoted by mistake."""
    model = env.get("GROQ_MODEL") or main_model
    return model if model == main_model else f"{model} (PRACTICE run: not for quoting, D-027)"


def pause_after(index: int, total: int, pause_s: float) -> float:
    """Seconds to wait after call `index` (0-based) of `total`: Groq's
    per-minute token allowance refills between calls (D-022 addendum).
    No wait after the last call."""
    return pause_s if index < total - 1 else 0.0


def name_line(expect: dict, state: dict) -> str:
    """D-030: Deepgram's confidence in the name, next to whether the name
    came out right, so the two can be compared across runs."""
    conf = state.get("name_conf")
    said = "not heard as said" if conf is None else f"{conf:.2f}"
    if "name" not in expect or expect["name"] is None:
        verdict = "not scored"
    else:
        verdict = "right" if _same_name(state.get("name"), expect["name"]) else "WRONG"
    return f"{verdict}, Deepgram confidence {said}"


GROQ_PARTS = {"queue": "Groq's queue", "total": "Groq writing (prompt + completion)",
              "net": "network and the rest"}


END_KINDS = (("done", "sounded finished"), ("more", "trailed off"),
             ("spell", "letters or number"), ("base", "usual wait"))


def end_wait_report(end_waits: dict[str, list[int]]) -> str:
    """D-054: how long turns waited in silence before ending, by what the
    words sounded like. ms from the end of speech to the turn's end."""
    lines = ["turn-end wait by kind (D-054), ms after speech end:"]
    for kind, label in END_KINDS:
        ms = end_waits.get(kind) or []
        if ms:
            lines.append(f"  {kind:<6}{label:<20}n={len(ms):<4}p50={percentile(ms, 50):.0f}  max={max(ms)}")
        else:
            lines.append(f"  {kind:<6}{label:<20}n=0")
    return "\n".join(lines)


def voice_hedge_report(asked: int, wins: dict, hedge_s) -> str:
    """D-056: replies whose voice stalled, so the spare connection was asked too."""
    return (f"spare voice connection (D-056, no sound by {hedge_s} s; 0 = off): asked {asked}; "
            f"answered by the one in use {wins.get('first', 0)}, the spare {wins.get('second', 0)}")


def groq_report(rows: list[dict]) -> str:
    """D-033: where the model's time went, over every reply of the run.
    rows: one dict per reply (ms, None where missing), from each call's
    groq_times. Then which part grows most on the slowest replies: the
    slowest tenth by wait (at least 1), each part's mean there minus its
    median over all replies."""
    if not rows:
        return "groq times (D-033): none recorded"
    lines = [f"{'groq ms (D-033)':18} {'n':>4} {'p50':>7} {'p95':>7} {'max':>7}"]
    for k in ("queue", "prompt", "completion", "total", "wait", "net"):
        v = [r[k] for r in rows if r.get(k) is not None]
        if v:
            lines.append(f"{k:18} {len(v):4} {percentile(v, 50):7} {percentile(v, 95):7} {max(v):7}")
    full = [r for r in rows if all(r.get(k) is not None for k in ("wait", *GROQ_PARTS))]
    if full:
        slow = sorted(full, key=lambda r: r["wait"], reverse=True)[:max(1, len(full) // 10)]
        growth = {k: sum(r[k] for r in slow) / len(slow) - percentile([r[k] for r in full], 50)
                  for k in GROQ_PARTS}
        top = max(growth, key=growth.get)
        lines.append(f"slowest {len(slow)} of {len(full)} replies (wait >= {slow[-1]['wait']} ms): "
                     f"{GROQ_PARTS[top]} grows most, +{growth[top]:.0f} ms over its median ("
                     + ", ".join(f"{k} +{g:.0f}" for k, g in growth.items()) + ")")
    return "\n".join(lines)


# D-045: the scripted caller answers a letters read-back honestly.
_LETTERS = re.compile(r"I have ((?:[A-Z], )*[A-Z])\. Is that right\?")


def said_letters(reply: str) -> str | None:
    """The letters code said back ("I have J, D, A, N. Is that right?"), lowercase."""
    m = _LETTERS.search(reply)
    return m[1].replace(", ", "").lower() if m else None


def letters_answer(line: dict, reply: str) -> tuple[str, bool]:
    """A cued read-back answer: its "say" (yes) if the letters said back spell
    one of the expected words, else its "else_say" (no). Returns (line to
    say, letters right)."""
    want = line["letters"] if isinstance(line["letters"], list) else [line["letters"]]
    right = said_letters(reply) in want
    return (line["say"] if right else line["else_say"]), right


_NUMBER = re.compile(r"I have ((?:\d[ ,]*)+)\. Is that right\?")


def said_number(reply: str) -> str | None:
    """D-046 step 4: the digits code said back ("I have 0 4 1 2, 3 4 5, 6 7 8.
    Is that right?")."""
    m = _NUMBER.search(reply)
    return re.sub(r"\D", "", m[1]) if m else None


def number_answer(line: dict, reply: str) -> tuple[str, bool]:
    """A cued answer to the number said back: "say" (yes) only if the digits
    are the caller's, else "else_say" (no). Returns (line to say, right)."""
    right = said_number(reply) == line["phone"]
    return (line["say"] if right else line["else_say"]), right


def summarise_letters(reads: list[tuple[str, bool]]) -> str:
    """reads: (letters said back, right) for each read-back the caller answered."""
    right = sum(ok for _, ok in reads)
    return f"{len(reads)} said back, right {right}, caller said no {len(reads) - right}"
