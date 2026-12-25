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

# Reasons check() and Refused give, as stable codes for code to act on.
REASONS = ("closed", "outside_hours", "off_boundary", "past", "too_far", "taken", "bad_name")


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


def _local(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        raise ValueError("times must carry a time zone")  # a bug in our code, not caller input
    return moment.astimezone(TZ)


def _key(moment: datetime) -> str:
    """Storage key: the instant in UTC, so one moment has exactly one key."""
    return _local(moment).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M")


def day_reason(day: date, now: datetime) -> str | None:
    """D-037: why no time on `day` can ever be booked, or None. A time
    that has passed today is about the time, not the day: None."""
    if day.weekday() not in WORKDAYS:
        return "closed"
    if datetime.combine(day, OPEN, tzinfo=TZ) - _local(now) > MAX_AHEAD:
        return "too_far"
    return None


def slots_on(day: date) -> list[datetime]:
    """Every slot start on `day`, booked or not (none on closed days)."""
    if day.weekday() not in WORKDAYS:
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
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def check(self, start: datetime, now: datetime) -> str | None:
        """None if `start` can be booked now, else the reason it can't."""
        start, now = _local(start), _local(now)
        if start.weekday() not in WORKDAYS:
            return "closed"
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
        if day.weekday() in WORKDAYS:
            days.append(day)
    n = 0
    for name, d, slot in _DEMO:
        store.book(slots_on(days[d])[slot], name, now)
        n += 1
    return n
