"""What code knows about the booking so far (D-021, booking B2).

Filled from the booking details in each JSON reply; code, not the model,
owns it. In B2 it is only measured (shadow mode): the conversation does
not depend on it yet.
"""

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from datetime import date as Date, time as Time  # fields below are named date/time

from clinic_voice.appointments import TZ
from clinic_voice.facts import Facts

DAYS_OFFERED = 14   # the model may only name a day from today to today + 14


def clinic_now() -> datetime:
    return datetime.now(TZ)


_WEEKDAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4,
             "saturday": 5, "sunday": 6}
# No "today": it is often not about a date ("the weather today"; scripted run).
_DAY_WORD = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow)\b")
_NEGATION = re.compile(r"\b(not|no|never|except)\b|n't\b")
_CLAUSE_END = re.compile(r"[.,!?;]")
_YES = re.compile(r"\b(yes|yeah|yep|yup|correct|sure|okay|ok|perfect)\b"
                  r"|\bthat's right\b|\bplease do\b|\bbook it\b|\bgo ahead\b|\bsounds good\b")
_NO = re.compile(r"\b(not|no|nope|never|wrong)\b|n't\b")
MAX_NAME_WORDS = 4


def _clear_day_word(text: str) -> str | None:
    """The one day word the caller said, when it is clear (D-023): exactly
    one, with no negation in its own clause. A negation in another clause is
    a correction ("Wait. No. I mean, Friday."), not about the day."""
    t = text.lower().replace("\u2019", "'")
    found = _DAY_WORD.findall(t)
    if len(found) != 1:
        return None
    clause = next(c for c in _CLAUSE_END.split(t) if _DAY_WORD.search(c))
    return None if _NEGATION.search(clause) else found[0]


def today_named(text: str, today: date) -> bool:
    """The caller clearly named today's weekday: today or next week? (D-032)"""
    word = _clear_day_word(text)
    return word is not None and word != "tomorrow" and _WEEKDAYS[word] == today.weekday()


def day_from_words(text: str, today: date, days: set[date], today_free: bool = True) -> date | None:
    """The day the caller named in their own words, only when it is clear
    (D-023): one clear day word, in the offered list. Today's weekday said
    today means next week only when today has no free times left (D-032);
    otherwise it is left open. Anything else: None (left to the model)."""
    word = _clear_day_word(text)
    if word is None:
        return None
    if word == "tomorrow":
        d = today + timedelta(days=1)
    else:
        ahead = (_WEEKDAYS[word] - today.weekday()) % 7
        if ahead == 0 and today_free:
            return None  # "Thursday" on a Thursday: today or next week? (D-032 note)
        d = today + timedelta(days=ahead or 7)
    return d if d in days else None


def _clauses(text: str) -> list[str]:
    return _CLAUSE_END.split(text.lower().replace("\u2019", "'"))


def is_yes(text: str) -> bool:
    """The caller's own words say yes (D-025): a yes word in a clause with
    no negation. "Yes, no problem" is yes; "that's not right" is not."""
    return any(_YES.search(c) and not _NO.search(c) for c in _clauses(text))


def is_no(text: str) -> bool:
    """The caller's own words say no or not (D-025)."""
    return any(_NO.search(c) for c in _clauses(text))


def sayable_name(name: str | None) -> bool:
    """A name code will speak back (D-025): at most 4 words, letters with
    spaces, hyphens or apostrophes. Anything else is asked for again."""
    if not name or len(name.split()) > MAX_NAME_WORDS or not name[0].isalpha():
        return False
    return all(ch.isalpha() or ch in " -'" for ch in name)


def offered_days(today: date) -> list[date]:
    return [today + timedelta(days=d) for d in range(DAYS_OFFERED + 1)]


@dataclass
class BookingState:
    name: str | None = None
    date: Date | None = None
    time: Time | None = None
    last_check: str | None = None   # "free" or a calendar reason code ("taken", ...)
    pending: tuple | None = None    # D-025: the exact details code read back, waiting for a yes
    booked: tuple | None = None     # D-025: what code booked (one per call)
    declined: tuple | None = None   # D-025: details the caller said no to: not read back again
    asked_again: bool = False       # D-025: the "yes or no?" was already asked once
    callback: bool = False          # D-028: the call-back line was given: no booking this call
    facts: dict = field(default_factory=lambda: {"ok": 0, "missing": 0, "invalid": 0})

    def merge(self, f: Facts) -> None:
        """Latest wins; a field the line left out (null) keeps what we have."""
        if f.name is not None:
            self.name = f.name
        if f.date is not None:
            self.date = f.date
        if f.time is not None:
            self.time = f.time

    def count(self, status: str) -> None:
        self.facts[status] += 1

    def details(self) -> tuple | None:
        """(name, date, time) when all are known, else None."""
        if self.name is None or self.date is None or self.time is None:
            return None
        return (self.name, self.date, self.time)

    def slot(self) -> datetime | None:
        if self.date is None or self.time is None:
            return None
        return datetime.combine(self.date, self.time, tzinfo=TZ)

    def fields(self) -> dict:
        """The known details as reply text, for showing the model its own
        earlier replies as JSON. Never logged."""
        return {"name": self.name,
                "date": self.date.isoformat() if self.date else None,
                "time": self.time.strftime("%H:%M") if self.time else None}

    def summary(self) -> dict:
        """For logs: which details are known, never what they are."""
        return {"name": self.name is not None, "date": self.date is not None,
                "time": self.time is not None, "check": self.last_check, "facts": dict(self.facts),
                "booked": self.booked is not None, "callback": self.callback}


def name_confidence(name: str | None, heard: list[tuple[str, float]]) -> float | None:
    """D-030: Deepgram's lowest confidence among the name's words, each
    matched to the last time it was heard (case and punctuation ignored).
    None when a name word was never heard as such (the model rewrote it)."""
    tokens = re.findall(r"[a-z']+", (name or "").lower())
    if not tokens:
        return None
    found = []
    for token in tokens:
        confs = [c for w, c in heard if re.sub(r"[^a-z']", "", w.lower()) == token]
        if not confs:
            return None
        found.append(confs[-1])
    return min(found)
