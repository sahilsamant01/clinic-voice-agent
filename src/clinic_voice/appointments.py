"""The clinic's calendar: opening hours, free slots, and bookings (D-020).

Everything that must be true about a booking is enforced here, in code,
never by the model (THREAT T-002: the model proposes, code decides).
Bookings live in a local SQLite file; a UNIQUE start time means the file
itself refuses a double booking.

Concrete for one clinic for now. Hours and slot length move to a config
file when a second business (the salon) needs them.
"""

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Australia/Sydney")
OPEN = time(9, 0)
CLOSE = time(17, 0)
SLOT = timedelta(minutes=30)
WORKDAYS = {0, 1, 2, 3, 4}           # Monday..Friday
MAX_AHEAD = timedelta(days=60)
MAX_NAME = 80

# D-041: NSW public holidays, copied from nsw.gov.au/about-nsw/public-holidays
# (page updated 2026-12-15). An "additional day" (the weekday a weekend
# holiday moves to) carries the holiday's name. The Bank Holiday is not a
# public holiday. Add each new year's dates from that page.
HOLIDAYS = {
    date(2026, 1, 1): "New Year's Day", date(2026, 1, 26): "Australia Day",
    date(2026, 4, 3): "Good Friday", date(2026, 4, 4): "Easter Saturday",
    date(2026, 4, 5): "Easter Sunday", date(2026, 4, 6): "Easter Monday",
    date(2026, 4, 25): "Anzac Day", date(2026, 4, 27): "Anzac Day",
    date(2026, 6, 8): "King's Birthday", date(2026, 10, 5): "Labour Day",
    date(2026, 12, 25): "Christmas Day", date(2026, 12, 26): "Boxing Day",
    date(2026, 12, 28): "Boxing Day",
    date(2027, 1, 1): "New Year's Day", date(2027, 1, 26): "Australia Day",
    date(2027, 3, 26): "Good Friday", date(2027, 3, 27): "Easter Saturday",
    date(2027, 3, 28): "Easter Sunday", date(2027, 3, 29): "Easter Monday",
    date(2027, 4, 25): "Anzac Day", date(2027, 4, 26): "Anzac Day",
    date(2027, 6, 14): "King's Birthday", date(2027, 10, 4): "Labour Day",
    date(2027, 12, 25): "Christmas Day", date(2027, 12, 26): "Boxing Day",
    date(2027, 12, 27): "Christmas Day", date(2027, 12, 28): "Boxing Day",
}
HOLIDAYS_UNTIL = date(2027, 12, 31)   # the list is complete up to here

# Reasons check() and Refused give, as stable codes for code to act on.
REASONS = ("closed", "holiday", "outside_hours", "off_boundary", "past", "too_far", "taken", "bad_name")


class Refused(Exception):
    """A booking the calendar will not take, with the reason as a code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Booking:
    id: int
    start: datetime   # clinic local time
    name: str


CALLBACK_REASONS = ("cancel", "move", "other")


@dataclass(frozen=True)
class Callback:
    """D-043: a caller the clinic team must call back. Any detail may be
    missing: the caller may hang up before giving it."""
    id: int
    created: datetime            # clinic local time
    reason: str                  # one of CALLBACK_REASONS
    name: str | None
    day: date | None             # the appointment they mentioned, if any
    at: time | None
    spelled: str | None          # the surname's spelling result (D-036), or None


def _local(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        raise ValueError("times must carry a time zone")  # a bug in our code, not caller input
    return moment.astimezone(TZ)


def _key(moment: datetime) -> str:
    """Storage key: the instant in UTC, so one moment has exactly one key."""
    return _local(moment).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M")


def is_open(day: date) -> bool:
    """A weekday that is not a public holiday (D-041)."""
    return day.weekday() in WORKDAYS and day not in HOLIDAYS


def holiday_name(day: date) -> str | None:
    """The public holiday on a weekday, or None (a weekend is just closed)."""
    return HOLIDAYS.get(day) if day.weekday() in WORKDAYS else None


def holidays_cover(now: datetime) -> bool:
    """D-041: does the holiday list reach as far as callers can book?"""
    return (_local(now) + MAX_AHEAD).date() <= HOLIDAYS_UNTIL


def day_reason(day: date, now: datetime) -> str | None:
    """D-037: why no time on `day` can ever be booked, or None. A time
    that has passed today is about the time, not the day: None."""
    if day.weekday() not in WORKDAYS:
        return "closed"
    if day in HOLIDAYS:
        return "holiday"   # D-041
    if datetime.combine(day, OPEN, tzinfo=TZ) - _local(now) > MAX_AHEAD:
        return "too_far"
    return None


def slots_on(day: date) -> list[datetime]:
    """Every slot start on `day`, booked or not (none on closed days or holidays)."""
    if not is_open(day):
        return []
    start = datetime.combine(day, OPEN, tzinfo=TZ)
    end = datetime.combine(day, CLOSE, tzinfo=TZ)
    out = []
    while start + SLOT <= end:
        out.append(start)
        start += SLOT
    return out


class Appointments:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS bookings ("
            " id INTEGER PRIMARY KEY,"
            " start_utc TEXT NOT NULL UNIQUE,"
            " name TEXT NOT NULL,"
            " created_utc TEXT NOT NULL)"
        )
        # D-043: call-back requests, next to the bookings (same git-ignored file, D-020).
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS callbacks ("
            " id INTEGER PRIMARY KEY,"
            " created_utc TEXT NOT NULL,"
            " reason TEXT NOT NULL,"
            " name TEXT,"
            " day TEXT,"
            " time TEXT,"
            " spelled TEXT)"
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def check(self, start: datetime, now: datetime) -> str | None:
        """None if `start` can be booked now, else the reason it can't."""
        start, now = _local(start), _local(now)
        if start.weekday() not in WORKDAYS:
            return "closed"
        if start.date() in HOLIDAYS:
            return "holiday"   # D-041
        if start.time() < OPEN or start + SLOT > datetime.combine(start.date(), CLOSE, tzinfo=TZ):
            return "outside_hours"
        if start not in slots_on(start.date()):
            return "off_boundary"
        if start <= now:
            return "past"
        if start - now > MAX_AHEAD:
            return "too_far"
        if self._taken(start):
            return "taken"
        return None

    def free_slots(self, day: date, now: datetime) -> list[datetime]:
        return [s for s in slots_on(day) if self.check(s, now) is None]

    def book(self, start: datetime, name: str, now: datetime) -> Booking:
        """Write a booking, or raise Refused. Checks everything again here:
        whatever the caller or the model said, nothing unchecked is written."""
        name = " ".join(name.split())
        if not name or len(name) > MAX_NAME:
            raise Refused("bad_name")
        if reason := self.check(start, now):
            raise Refused(reason)
        return self._insert(start, name)

    def bookings_on(self, day: date) -> list[Booking]:
        lo = datetime.combine(day, time(0), tzinfo=TZ)
        rows = self._db.execute(
            "SELECT id, start_utc, name FROM bookings WHERE start_utc >= ? AND start_utc < ? ORDER BY start_utc",
            (_key(lo), _key(lo + timedelta(days=1))),
        ).fetchall()
        return [Booking(i, datetime.fromisoformat(s).replace(tzinfo=timezone.utc).astimezone(TZ), n)
                for i, s, n in rows]

    def add_callback(self, reason: str, name: str | None, day: date | None, at: time | None,
                     spelled: str | None, now: datetime) -> Callback:
        """D-043: record a call-back request. An unknown reason is "other";
        an empty or overlong name is kept as unknown, never cut short."""
        reason = reason if reason in CALLBACK_REASONS else "other"
        name = " ".join((name or "").split()) or None
        if name and len(name) > MAX_NAME:
            name = None
        now = _local(now)
        with self._db:
            cur = self._db.execute(
                "INSERT INTO callbacks (created_utc, reason, name, day, time, spelled) VALUES (?, ?, ?, ?, ?, ?)",
                (now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"), reason, name,
                 day.isoformat() if day else None, at.strftime("%H:%M") if at else None, spelled),
            )
        return Callback(cur.lastrowid, now.replace(microsecond=0), reason, name, day, at, spelled)

    def callbacks(self) -> list[Callback]:
        """D-043: every call-back request, oldest first."""
        rows = self._db.execute(
            "SELECT id, created_utc, reason, name, day, time, spelled FROM callbacks ORDER BY created_utc, id"
        ).fetchall()
        return [Callback(i, datetime.fromisoformat(c).replace(tzinfo=timezone.utc).astimezone(TZ), r, n,
                         date.fromisoformat(d) if d else None, time.fromisoformat(t) if t else None, sp)
                for i, c, r, n, d, t, sp in rows]

    def _taken(self, start: datetime) -> bool:
        return self._db.execute("SELECT 1 FROM bookings WHERE start_utc = ?", (_key(start),)).fetchone() is not None

    def _insert(self, start: datetime, name: str) -> Booking:
        created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        try:
            with self._db:  # one transaction
                cur = self._db.execute(
                    "INSERT INTO bookings (start_utc, name, created_utc) VALUES (?, ?, ?)",
                    (_key(start), name, created),
                )
        except sqlite3.IntegrityError:
            raise Refused("taken") from None  # the UNIQUE start time caught it
        return Booking(cur.lastrowid, _local(start), name)


# Made-up names only: demo data, never real people.
_DEMO = [("Alex Morgan", 0, 2), ("Jordan Lee", 0, 5), ("Casey Brown", 1, 0), ("Riley Chen", 1, 3),
         ("Taylor Singh", 2, 1), ("Morgan Ali", 2, 6), ("Jamie Park", 3, 4), ("Drew Patel", 4, 2)]


def seed_demo(store: Appointments, now: datetime) -> int:
    """Take a few slots over the next five working days so "that one's taken"
    can happen in a demo. Does nothing if any booking exists already."""
    if store._db.execute("SELECT 1 FROM bookings LIMIT 1").fetchone():
        return 0
    days, day = [], _local(now).date()
    while len(days) < 5:
        day += timedelta(days=1)
        if is_open(day):   # D-041: a holiday has no slots to take
            days.append(day)
    n = 0
    for name, d, slot in _DEMO:
        store.book(slots_on(days[d])[slot], name, now)
        n += 1
    return n
