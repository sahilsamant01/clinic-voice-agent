"""The clinic's calendar: opening hours, free slots, and bookings (D-020).

Everything that must be true about a booking is enforced here, in code,
never by the model (THREAT T-002: the model proposes, code decides).
Bookings live in a local SQLite file; a UNIQUE start time means the file
itself refuses a double booking. D-046: a booking lasts its service's
length, and code refuses one that overlaps another; the UNIQUE start
stays as a second guard.

The hours, open days, slot length and holidays come from the business
file (D-044); the rules that use them are here.
"""

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from clinic_voice.business import BUSINESS, Service

# D-044: the calendar's rules come from the business file
# (businesses/clinic.toml), checked at startup. The names stay here so
# every other module keeps importing them from this one.
_CAL = BUSINESS.calendar
TZ = _CAL.tz
OPEN = _CAL.opens
CLOSE = _CAL.closes
SLOT = _CAL.slot
WORKDAYS = _CAL.workdays
MAX_AHEAD = _CAL.max_ahead
MAX_NAME = 80                         # an engine limit, not the business's
SERVICES = BUSINESS.services          # D-046: the first is booked when none is named
DEFAULT_SERVICE = BUSINESS.default_service

# D-041: public holidays with names; the list and its sources are in the
# business file. HOLIDAYS_UNTIL: the list is complete up to here.
HOLIDAYS = dict(_CAL.holidays)
HOLIDAYS_UNTIL = _CAL.holidays_until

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
    service: str = DEFAULT_SERVICE.name   # D-046
    end: datetime | None = None           # D-046: start + the service's length
    phone: str | None = None              # D-046 step 3: confirmed digits, or None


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


def _from_key(key: str) -> datetime:
    """A storage key back to clinic local time."""
    return datetime.fromisoformat(key).replace(tzinfo=timezone.utc).astimezone(TZ)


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
            " created_utc TEXT NOT NULL,"
            " service TEXT,"
            " end_utc TEXT,"
            " phone TEXT)"
        )
        self._add_service_columns()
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

    def _add_service_columns(self) -> None:
        """D-046: a bookings file from before services gets the two new
        columns, and its old rows become the first service, one slot
        long: what they were when booked. No row is lost or moved."""
        cols = {row[1] for row in self._db.execute("PRAGMA table_info(bookings)")}
        with self._db:
            for col in ("service", "end_utc", "phone"):   # D-046 step 3: phone, empty in old rows
                if col not in cols:
                    self._db.execute(f"ALTER TABLE bookings ADD COLUMN {col} TEXT")
            old = self._db.execute("SELECT id, start_utc FROM bookings WHERE end_utc IS NULL").fetchall()
            for i, start in old:
                self._db.execute("UPDATE bookings SET service = ?, end_utc = ? WHERE id = ?",
                                 (DEFAULT_SERVICE.name, _key(_from_key(start) + SLOT), i))

    def close(self) -> None:
        self._db.close()

    def check(self, start: datetime, now: datetime, service: Service | None = None) -> str | None:
        """None if `start` can be booked now, else the reason it can't.
        D-046: the whole service must fit before closing and overlap no
        booking. Left out, the service is the first one."""
        service = service or DEFAULT_SERVICE
        start, now = _local(start), _local(now)
        end = start + service.length
        if start.weekday() not in WORKDAYS:
            return "closed"
        if start.date() in HOLIDAYS:
            return "holiday"   # D-041
        if start.time() < OPEN or end > datetime.combine(start.date(), CLOSE, tzinfo=TZ):
            return "outside_hours"
        if start not in slots_on(start.date()):
            return "off_boundary"
        if start <= now:
            return "past"
        if start - now > MAX_AHEAD:
            return "too_far"
        if self._overlaps(start, end):
            return "taken"
        return None

    def free_slots(self, day: date, now: datetime, service: Service | None = None) -> list[datetime]:
        """Starts on `day` where the whole service fits (D-046)."""
        return [s for s in slots_on(day) if self.check(s, now, service) is None]

    def book(self, start: datetime, name: str, now: datetime, service: Service | None = None,
             phone: str | None = None) -> Booking:
        """Write a booking, or raise Refused. Checks everything again here:
        whatever the caller or the model said, nothing unchecked is written."""
        service = service or DEFAULT_SERVICE
        name = " ".join(name.split())
        if not name or len(name) > MAX_NAME:
            raise Refused("bad_name")
        if reason := self.check(start, now, service):
            raise Refused(reason)
        return self._insert(start, name, service, phone)

    def bookings_on(self, day: date) -> list[Booking]:
        lo = datetime.combine(day, time(0), tzinfo=TZ)
        rows = self._db.execute(
            "SELECT id, start_utc, name, service, end_utc, phone FROM bookings"
            " WHERE start_utc >= ? AND start_utc < ? ORDER BY start_utc",
            (_key(lo), _key(lo + timedelta(days=1))),
        ).fetchall()
        return [Booking(i, _from_key(s), n, sv, _from_key(e), ph) for i, s, n, sv, e, ph in rows]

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

    def _overlaps(self, start: datetime, end: datetime) -> bool:
        """D-046: any booking that starts before this one ends and ends
        after it starts. Keys are UTC text in one format, so they compare
        in time order."""
        return self._db.execute(
            "SELECT 1 FROM bookings WHERE start_utc < ? AND end_utc > ?", (_key(end), _key(start))
        ).fetchone() is not None

    def _insert(self, start: datetime, name: str, service: Service | None = None,
                phone: str | None = None) -> Booking:
        service = service or DEFAULT_SERVICE
        created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        end = _local(start) + service.length
        try:
            with self._db:  # one transaction
                cur = self._db.execute(
                    "INSERT INTO bookings (start_utc, name, created_utc, service, end_utc, phone)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (_key(start), name, created, service.name, _key(end), phone),
                )
        except sqlite3.IntegrityError:
            raise Refused("taken") from None  # the UNIQUE start time caught it
        return Booking(cur.lastrowid, _local(start), name, service.name, end, phone)


# Made-up names only: demo data, never real people.
_DEMO = [("Alex Morgan", 0, 2), ("Jordan Lee", 0, 5), ("Casey Brown", 1, 0), ("Riley Chen", 1, 3),
         ("Taylor Singh", 2, 1), ("Morgan Ali", 2, 6), ("Jamie Park", 3, 4), ("Drew Patel", 4, 2)]


def seed_demo(store: Appointments, now: datetime) -> int:
    """Take a few slots over the next five working days so "that one's taken"
    can happen in a demo. Does nothing if any booking exists already.
    D-044 step 3: fits any business. A slot number past the end of a short
    day wraps round, and a slot that can't be booked (taken by the wrap,
    or beyond a short booking window) is skipped, never a startup crash."""
    if store._db.execute("SELECT 1 FROM bookings LIMIT 1").fetchone():
        return 0
    days, day = [], _local(now).date()
    while len(days) < 5:
        day += timedelta(days=1)
        if is_open(day):   # D-041: a holiday has no slots to take
            days.append(day)
    n = 0
    for name, d, slot in _DEMO:
        slots = slots_on(days[d])
        start = slots[slot % len(slots)]
        if store.check(start, now) is None:
            store.book(start, name, now)
            n += 1
    return n
