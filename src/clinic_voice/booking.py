"""What code knows about the booking so far (D-021, booking B2).

Filled from the booking details in each JSON reply; code, not the model,
owns it. In B2 it is only measured (shadow mode): the conversation does
not depend on it yet.
"""

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from datetime import date as Date, time as Time  # fields below are named date/time

from clinic_voice.appointments import CLOSE, OPEN, TZ, is_open
from clinic_voice import business
from clinic_voice.business import Service
from clinic_voice.facts import Facts

DAYS_OFFERED = 14   # the model may only name a day from today to today + 14


def clinic_now() -> datetime:
    return datetime.now(TZ)


_WEEKDAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4,
             "saturday": 5, "sunday": 6}
# "today" counts as a day word, so "today or tomorrow" is not clear; but it is
# read as the day only with a booking word (D-049): it is often not about a
# date ("the weather today"; scripted run, D-023).
_DAY_WORD = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|today)\b")
_BOOKING_WORD = re.compile(r"\b(book|booking|appointment|come in|see|available|free)\b")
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
    return word in _WEEKDAYS and _WEEKDAYS[word] == today.weekday()


def day_from_words(text: str, today: date, days: set[date], today_free: bool = True) -> date | None:
    """The day the caller named in their own words, only when it is clear
    (D-023): one clear day word, in the offered list; "today" only with a
    booking word, while today has free times (D-049). Today's weekday said
    today means next week only when today has no free times left (D-032);
    otherwise it is left open. Anything else: None (left to the model)."""
    word = _clear_day_word(text)
    if word is None:
        return None
    if word == "today":
        # D-049: only about a booking, and only while today can still be
        # booked; otherwise the D-048, D-028 or D-041 note line speaks.
        booking = _BOOKING_WORD.search(text.lower())
        return today if booking and is_open(today) and today_free and today in days else None
    if word == "tomorrow":
        d = today + timedelta(days=1)
    else:
        ahead = (_WEEKDAYS[word] - today.weekday()) % 7
        if ahead == 0 and today_free:
            return None  # "Thursday" on a Thursday: today or next week? (D-032 note)
        d = today + timedelta(days=ahead or 7)
    return d if d in days else None


_HOUR_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
               "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_MINUTE_WORDS = {"o'clock": 0, "fifteen": 15, "thirty": 30, "forty five": 45, "forty-five": 45}
_TIME = re.compile(
    r"\b(?:(?P<part>half|quarter) past )?"
    r"(?P<hour>\d{1,2}|" + "|".join(_HOUR_WORDS) + r")"
    r"(?::(?P<mm>\d{2})|\s+(?P<mword>o'clock|fifteen|thirty|forty[- ]five))?"
    r"(?:\s*(?P<ampm>am|pm))?"
    r"(?=\W|$)")
_RANGE = re.compile(r"\b(after|before|until|till|by|between|from)\b")
_HALF = re.compile(r"\b(half|quarter)\b")


def time_asked(state: "BookingState") -> bool:
    """Time is the next thing the agent asks for: the day is known and the
    time is not (code asks day, then time, then name). D-034."""
    return state.date is not None and state.time is None


def time_from_words(text: str, asked: bool = False) -> time | None:
    """The time the caller said in their own words, only when it is clear
    (D-034): exactly one, not negated or a range word in its own clause.
    A bare number ("Nine.") counts only when `asked`: time is the next
    thing the agent asks for. With no am/pm (or morning/afternoon), the
    hour is am if that is within opening hours, else pm, and 12 is noon
    (D-044 step 3; for 9 to 5: 9-11 am, 1-8 pm). Anything else: None
    (left to the model)."""
    t = text.lower().replace("\u2019", "'")
    t = re.sub(r"\b([ap])\.m\.?", r"\1m", t)  # "a.m." -> "am", so its dots end no clause
    found = list(_TIME.finditer(t))
    if len(found) != 1:
        return None
    m = found[0]
    start = max((i + 1 for i, c in enumerate(t[:m.start()]) if c in ".,!?;"), default=0)
    end = next((m.end() + i for i, c in enumerate(t[m.end():]) if c in ".,!?;"), len(t))
    clause = t[start:end]
    if _NEGATION.search(clause) or _RANGE.search(clause):
        return None
    if _HALF.search(clause) and not m["part"]:
        return None  # "quarter to nine": not read here
    word = m["hour"]
    hour = int(word) if word.isdigit() else _HOUR_WORDS[word]
    minute = int(m["mm"]) if m["mm"] else _MINUTE_WORDS.get((m["mword"] or "").replace("-", " "), 0)
    if m["part"]:
        minute = 30 if m["part"] == "half" else 15
    tail = t[m.end():end]
    strong = bool(m["part"] or m["mm"] or m["mword"] or m["ampm"]
                  or re.search(r"\bat\s+$", t[start:m.start()])
                  or re.match(r"\s+in the (morning|afternoon|evening)\b", tail))
    if not strong and not asked:
        return None
    if minute > 59:
        return None
    if m["mm"] and 13 <= hour <= 23:
        return time(hour, minute)  # "14:30": already 24-hour
    if not 1 <= hour <= 12:
        return None
    if m["ampm"]:
        pm = m["ampm"] == "pm"
    elif re.search(r"\b(afternoon|evening)\b", t):
        pm = True
    elif re.search(r"\bmorning\b", t):
        pm = False
    else:
        pm = hour == 12 or not OPEN <= time(hour, minute) < CLOSE  # D-044: the business's hours
    if pm and hour < 12:
        hour += 12
    elif not pm and hour == 12:
        hour = 0
    return time(hour, minute)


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


_CANCEL = re.compile(r"\bcancel", re.I)
_MOVE = re.compile(r"\b(move|moving|change|changing|reschedul|postpone)", re.I)


def callback_reason(text: str) -> str | None:
    """D-043: why a caller wants an existing booking changed, from their own
    words: "cancel", "move", or None. Cancel wins when both are said."""
    if _CANCEL.search(text):
        return "cancel"
    if _MOVE.search(text):
        return "move"
    return None


MAX_SPELLED = 30  # longer is not a name


def letters_from_words(text: str) -> str | None:
    """D-036: the one word the caller spelled letter by letter, lowercase,
    or None. Deepgram writes spelled letters as single-letter words ("N g u
    y e n."), or (D-038) "double S" and some fast spellings as one word in
    capitals ("ROSS"); words around them are fine. None when nothing was
    spelled, when two words were (which one?), or when it is too long."""
    runs, run = [], []
    for token in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text):
        if len(token) == 1:
            run.append(token)
            continue
        if len(run) >= 2:
            runs.append(run)
        run = []
        if token.isupper():
            runs.append(list(token))  # D-038: a spelling Deepgram joined up
    if len(run) >= 2:
        runs.append(run)
    if len(runs) != 1 or len(runs[0]) > MAX_SPELLED:
        return None
    return "".join(runs[0]).lower()


MIN_DROPPED = 2  # D-045: one letter fewer is often a real correction (Phillip -> Philip)


def letters_dropped(heard: str, letters: str) -> bool:
    """D-045: the spelled letters are the heard word with MIN_DROPPED or more
    letters missing, in the same order, nothing added or changed ("Jordan"
    spelled back as "jdan"): how speech-to-text drops letters, not how
    people correct a name. Only letters count (O'Brien = obrien)."""
    h = [c for c in heard.casefold() if c.isalpha()]
    rest = iter(h)
    in_order = all(c in rest for c in letters.casefold())   # each letter found after the last
    return in_order and len(h) - len(letters) >= MIN_DROPPED


_NO_SURNAME = re.compile(r"\b(just|only|no|none|nope|don't|do not|haven't|that's it|that's all"
                         r"|sorry|pardon|what|why|huh|again)\b")   # no surname, or not an answer
_SURNAME_LEAD = re.compile(r"^(?:(?:um|uh|er|oh|yeah|yes|sure|okay)[,.\s]+)*"
                           r"(?:(?:it's|it is|my surname is|my last name is|surname is|the surname is|last name is)\s+)?",
                           re.IGNORECASE)
_SURNAME_END = re.compile(r"[\s,]+(thanks|thank you|please)$", re.IGNORECASE)
_NAME_WORD = re.compile(r"[a-z][a-z'-]*", re.IGNORECASE)
MIN_OVERLAP = 3   # "Anna" + "Nash" overlaps by "na": too short to split on


def surname_from_words(text: str) -> str | None:
    """D-050: the surname in the caller's answer, or None: no surname
    ("just Chris", "that's it", "no") or anything unclear. One or two words
    of letters (apostrophe or hyphen allowed, as in O'Brien), in the
    caller's own capitals (Deepgram's), with the first letter made capital."""
    t = text.replace("\u2019", "'").strip()
    if _NO_SURNAME.search(t.lower()):
        return None
    t = _SURNAME_LEAD.sub("", t.strip(" .!?")).strip(" .,!?")
    t = _SURNAME_END.sub("", t).strip(" .,!?")
    words = t.split()
    if not 1 <= len(words) <= 2 or not all(_NAME_WORD.fullmatch(w) for w in words):
        return None
    return " ".join(w[:1].upper() + w[1:] for w in words)


def joined_name(heard: str, surname: str) -> tuple[str, str]:
    """D-050: the heard one-word name with the surname. If the word already
    ends with the start of the surname (Deepgram ran two words together:
    "Priyasha" + "Shah"), it is split there; otherwise the surname is added
    ("Chris" + "Taylor"). Returns (name, "split" or "added")."""
    first, *rest = surname.split()
    if rest and heard.lower().startswith(first.lower()):
        surname = " ".join(rest)   # the whole name said again: "Priya Shah"
    w, s = heard.lower(), surname.lower().replace(" ", "")
    for k in range(min(len(s), len(w) - 2), MIN_OVERLAP - 1, -1):
        if w.endswith(s[:k]):
            return f"{heard[:-k]} {surname}", "split"
    return f"{heard} {surname}", "added"


def spelled_name(name: str, letters: str, word: int = -1) -> str:
    """D-036: the name with its last word (D-042: or the first, word=0) as
    the caller spelled it. The same letters keep the heard word (and its
    capitals, as in McDonald)."""
    words = name.split()
    if words[word].casefold() != letters.casefold():
        words[word] = letters.capitalize()
    return " ".join(words)


def offered_days(today: date) -> list[date]:
    return [today + timedelta(days=d) for d in range(DAYS_OFFERED + 1)]


@dataclass
class BookingState:
    name: str | None = None
    date: Date | None = None
    time: Time | None = None
    service: str | None = None      # D-046 step 2: a name from the business file, or None (not said)
    last_check: str | None = None   # "free" or a calendar reason code ("taken", ...)
    pending: tuple | None = None    # D-025: the exact details code read back, waiting for a yes
    booked: tuple | None = None     # D-025: what code booked (one per call)
    declined: tuple | None = None   # D-025: details the caller said no to: not read back again
    asked_again: bool = False       # D-025: the "yes or no?" was already asked once
    callback: bool = False          # D-028: the call-back line was given: no booking this call
    spelled: str | None = None      # D-036: None (not yet), "yes", or "unclear" (gave up)
    spell_asked: int = 0            # D-036: times code asked for the spelling
    name_heard: str | None = None   # D-036: the name before spelling; the model may repeat it
    candidate: str | None = None    # D-038: a spelled name that changes the heard one, said back first
    spell_word: int = -1            # D-042: the word being spelled: -1 the surname (or a one-word name), 0 the first name
    surname_spelled: str | None = None  # D-042: the surname's result, once the first name is being spelled
    spell_first: bool = True        # D-042: setting spell_first_names
    names_heard: set = field(default_factory=set)  # D-042: every version before a spelling changed it (casefolded)
    facts: dict = field(default_factory=lambda: {"ok": 0, "missing": 0, "invalid": 0})
    # D-046 step 3: the phone number, taken by code from the caller's words
    phone: str | None = None          # confirmed digits; never logged
    phone_asked: int = 0              # times code asked for it
    phone_candidate: str | None = None   # digits said back, waiting for a yes
    phone_result: str | None = None   # None (not yet), "given" or "missing" (gave up)
    # D-050: a call-back name heard as one word gets one surname question
    surname_asked: bool = False
    surname_result: str | None = None   # None (not yet), "split", "added" or "none"

    def merge(self, f: Facts) -> None:
        """Latest wins; a field the line left out (null) keeps what we have."""
        if f.name is not None and not self._stale(f.name):
            spelling_done = self.spelled is not None or self.surname_spelled is not None
            if spelling_done and f.name.casefold() != (self.name or "").casefold():
                # D-036: a different name after spelling: spell the new one.
                self.spelled, self.spell_asked, self.name_heard = None, 0, None
                self.spell_word, self.surname_spelled = -1, None   # D-042: from the surname again
                self.names_heard.clear()
            self.name = f.name
        if f.date is not None:
            self.date = f.date
        if f.time is not None:
            self.time = f.time
        if f.service is not None:
            self.service = f.service

    def _stale(self, name: str) -> bool:
        """D-036: the model repeating the name as heard before it was spelled.
        D-042: any earlier version, as two words may each have been changed."""
        return ("yes" in (self.spelled, self.surname_spelled)
                and name.casefold() in self.names_heard)

    def needs_surname(self) -> bool:
        """D-050: one word heard, nothing spelled yet, not asked before."""
        return (not self.surname_asked and self.name is not None and len(self.name.split()) == 1
                and self.spell_asked == 0 and self.spelled is None and self.candidate is None)

    def surname_answered(self) -> bool:
        """D-050: code asked for the surname and is waiting for it."""
        return self.surname_asked and self.surname_result is None

    def take_surname(self, caller_text: str) -> str:
        """D-050: join the caller's surname to the heard name. Returns
        "split", "added" or "none" (no surname given, or unclear: the name
        stays as heard; not asked again)."""
        surname = surname_from_words(caller_text)
        if surname is None or self.name is None:
            self.surname_result = "none"
        else:
            self.names_heard.add(self.name.casefold())   # the model repeating "Priyasha" is stale (D-042)
            self.name, self.surname_result = joined_name(self.name, surname)
        return self.surname_result

    def owns_answer(self) -> bool:
        """D-052: code asked this question and decides what comes next (a
        surname, letters, yes or no to letters, a phone number, yes or no to
        it): the caller's next turn needs no model reply."""
        return (self.surname_answered() or self.confirming() or self.spelling_answered()
                or self.phone_answered() or self.phone_confirming())

    def spelling_answered(self) -> bool:
        """D-036: code asked for the spelling and is waiting for it."""
        return self.spell_asked > 0 and self.spelled is None and self.candidate is None

    def confirming(self) -> bool:
        """D-038: the spelled letters were said back; waiting for yes or no."""
        return self.candidate is not None

    def take_spelling(self, letters: str | None) -> str:
        """D-036: apply the caller's letters. Returns "yes" (same as heard),
        "confirm" (D-038: a change, said back first), "again" (ask once
        more), "missing" (D-045: letters dropped, ask once more) or
        "unclear" (asked twice: keep the heard name)."""
        if letters and self.name:
            heard = self.name.split()[self.spell_word]
            if self.spell_asked < 2 and letters_dropped(heard, letters):
                return "missing"   # D-045: the second try goes to the read-back as usual
            spelled = spelled_name(self.name, letters, self.spell_word)
            if spelled == self.name:
                return self._done("yes")
            # Deepgram mishears letters too (E as A or P): a changed name
            # is said back, so a wrong spelling is never booked unheard.
            self.candidate = spelled
            return "confirm"
        return self._try_again()

    def take_confirmation(self, caller_text: str) -> str:
        """D-038: the caller's answer to the letters said back. Only a clear
        yes takes the spelled name; anything else counts as no."""
        candidate, self.candidate = self.candidate, None
        if is_yes(caller_text) and not is_no(caller_text):
            self.names_heard.add(self.name.casefold())
            self.name_heard, self.name = self.name, candidate
            return self._done("yes")
        return self._try_again()

    def _try_again(self) -> str:
        if self.spell_asked >= 2:
            return self._done("unclear")
        return "again"

    def _done(self, result: str) -> str:
        """One word's spelling is over. D-042: after the surname of a name
        of two or more words, the first name is spelled next."""
        self.spelled = result
        if self.spell_first and self.spell_word == -1 and self.name and len(self.name.split()) > 1:
            self.surname_spelled, self.spelled, self.spell_asked, self.spell_word = result, None, 0, 0
        return result

    def spelling_codes(self) -> tuple[str | None, str | None]:
        """For logs: (surname or one-word name, first name) spelling results."""
        if self.spell_word == 0:
            return self.surname_spelled, self.spelled
        return self.spelled, None

    def phone_answered(self) -> bool:
        """D-046 step 3: code asked for the number and is waiting for it."""
        return self.phone_asked > 0 and self.phone_result is None and self.phone_candidate is None

    def phone_confirming(self) -> bool:
        """D-046 step 3: the number was said back; waiting for yes or no."""
        return self.phone_candidate is not None

    def take_phone(self, number: str | None) -> str:
        """The caller's answer to the ask: "confirm" (a real number, said
        back next), "again" (ask once more) or "missing" (asked twice)."""
        if number:
            self.phone_candidate = number
            return "confirm"
        return self._phone_try_again()

    def take_phone_confirmation(self, caller_text: str) -> str:
        """Only a clear yes keeps the number: "given"; else "again" or "missing"."""
        number, self.phone_candidate = self.phone_candidate, None
        if is_yes(caller_text) and not is_no(caller_text):
            self.phone, self.phone_result = number, "given"
            return "given"
        return self._phone_try_again()

    def _phone_try_again(self) -> str:
        if self.phone_asked >= 2:
            self.phone_result = "missing"   # D-046 step 3: book without it
            return "missing"
        return "again"

    def count(self, status: str) -> None:
        self.facts[status] += 1

    def chosen(self) -> Service:
        """D-046 step 2: the service named, else the first one."""
        biz = business.BUSINESS
        return biz.service(self.service) or biz.default_service

    def details(self) -> tuple | None:
        """(name, date, time, service) when all are known, else None.
        D-046 step 2: a business that asks for the service needs it named;
        otherwise an unnamed service is the first one."""
        if self.name is None or self.date is None or self.time is None:
            return None
        if self.service is None and business.BUSINESS.asks_service:
            return None
        return (self.name, self.date, self.time, self.chosen().name)

    def slot(self) -> datetime | None:
        if self.date is None or self.time is None:
            return None
        return datetime.combine(self.date, self.time, tzinfo=TZ)

    def fields(self) -> dict:
        """The known details as reply text, for showing the model its own
        earlier replies as JSON. Never logged."""
        return {"name": self.name,
                "date": self.date.isoformat() if self.date else None,
                "time": self.time.strftime("%H:%M") if self.time else None,
                "service": self.service}

    def summary(self) -> dict:
        """For logs: which details are known, never what they are."""
        return {"name": self.name is not None, "date": self.date is not None,
                "time": self.time is not None, "service": self.service,   # a file name, not caller words
                "check": self.last_check, "facts": dict(self.facts),
                "booked": self.booked is not None, "callback": self.callback,
                "spelled": self.spelling_codes()[0], "first_spelled": self.spelling_codes()[1],
                "confirming": self.candidate is not None,
                "phone": self.phone_result}   # a code, never the digits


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
