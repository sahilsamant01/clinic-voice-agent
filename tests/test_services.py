"""D-046 step 1: services. A booking lasts its service's length; the
calendar refuses one that overlaps another or runs past closing; the
business file's service list is checked at startup."""

import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from clinic_voice.appointments import DEFAULT_SERVICE, SLOT, TZ, Appointments, Refused
from clinic_voice.business import BusinessFileError, Service, load_business

# A business file with no services: slot 60, open 10:00 to 16:00 (6 hours).
BASE = """\
kind = "a small hair salon"
called = "the salon"
team = "the salon team"
rules = []

[calendar]
timezone = "Australia/Sydney"
opens = "10:00"
closes = "16:00"
open_days = ["Tuesday", "Wednesday"]
slot_minutes = 60
book_ahead_days = 30
holidays_until = 2027-12-31

[calendar.holidays]
2027-01-26 = "Australia Day"
"""

NOW = datetime(2026, 12, 14, 8, 0, tzinfo=TZ)   # a Monday, before opening
TUE = date(2026, 12, 15)
HOUR = Service(name="long consultation", minutes=60)
TWO = Service(name="colour", minutes=120)


def at(hh, mm=0, day=TUE):
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=TZ)


@pytest.fixture
def store(tmp_path):
    s = Appointments(tmp_path / "bookings.db")
    yield s
    s.close()


# The calendar.

def test_the_first_service_is_one_slot_so_nothing_changes():
    assert DEFAULT_SERVICE.length == SLOT


def test_leaving_out_the_service_is_the_first_one(store):
    for start in (at(10), at(16, 30), at(17)):
        assert store.check(start, NOW) == store.check(start, NOW, DEFAULT_SERVICE)


def test_a_long_booking_blocks_the_slots_it_covers(store):
    store.book(at(10), "Priya Shah", NOW, TWO)               # 10:00 to 12:00
    for start in (at(10), at(10, 30), at(11), at(11, 30)):
        assert store.check(start, NOW) == "taken", start
    assert store.check(at(12), NOW) is None                  # it ends at 12, so 12 is free
    assert store.check(at(9, 30), NOW) is None               # 9:30 to 10:00 ends as it starts


@pytest.mark.parametrize("start, service, reason", [
    (at(9, 30), HOUR, "taken"),    # runs into it from before
    (at(10), DEFAULT_SERVICE, "taken"),
    (at(10, 30), DEFAULT_SERVICE, "taken"),   # starts inside it
    (at(10, 30), HOUR, "taken"),   # starts inside, runs past it
    (at(9), HOUR, None),           # ends exactly when it starts
    (at(11), HOUR, None),          # starts exactly when it ends
])
def test_an_overlap_from_either_side_is_refused(store, start, service, reason):
    store.book(at(10), "Priya Shah", NOW, HOUR)               # 10:00 to 11:00
    assert store.check(start, NOW, service) == reason


def test_a_long_booking_around_a_short_one_is_refused(store):
    store.book(at(11), "Priya Shah", NOW)                    # 11:00 to 11:30
    assert store.check(at(10), NOW, TWO) == "taken"          # 10 to 12 covers it
    with pytest.raises(Refused) as e:
        store.book(at(10), "Sam Nguyen", NOW, TWO)
    assert e.value.reason == "taken"


@pytest.mark.parametrize("start, service, reason", [
    (at(16, 30), HOUR, "outside_hours"),   # would end at 17:30
    (at(16), HOUR, None),                  # ends at 17:00 exactly
    (at(15, 30), TWO, "outside_hours"),
    (at(15), TWO, None),
])
def test_a_service_must_end_by_closing(store, start, service, reason):
    assert store.check(start, NOW, service) == reason


def test_free_times_are_where_the_whole_service_fits(store):
    assert len(store.free_slots(TUE, NOW)) == 16
    assert len(store.free_slots(TUE, NOW, HOUR)) == 15        # not 16:30
    store.book(at(12), "Priya Shah", NOW)                    # 12:00 to 12:30
    free = store.free_slots(TUE, NOW, HOUR)
    assert at(11, 30) not in free and at(12) not in free      # both would cover 12:00
    assert at(11) in free and at(12, 30) in free


def test_a_booking_keeps_its_service_and_end(store):
    b = store.book(at(10), "Priya Shah", NOW, TWO)
    assert (b.service, b.end) == ("colour", at(12))
    [got] = store.bookings_on(TUE)
    assert (got.start, got.name, got.service, got.end) == (at(10), "Priya Shah", "colour", at(12))


def test_the_default_booking_says_its_service(store):
    b = store.book(at(10), "Priya Shah", NOW)
    assert (b.service, b.end) == (DEFAULT_SERVICE.name, at(10) + SLOT)


def test_an_old_bookings_file_is_filled_in(tmp_path):
    path = tmp_path / "bookings.db"
    db = sqlite3.connect(path)   # the table as it was before D-046
    db.execute("CREATE TABLE bookings (id INTEGER PRIMARY KEY, start_utc TEXT NOT NULL UNIQUE,"
               " name TEXT NOT NULL, created_utc TEXT NOT NULL)")
    db.execute("INSERT INTO bookings (start_utc, name, created_utc) VALUES (?, ?, ?)",
               ("2026-12-14T23:00", "Priya Shah", "2026-12-01T00:00:00"))   # Tue 10:00 Sydney
    db.commit()
    db.close()
    store = Appointments(path)
    try:
        [b] = store.bookings_on(TUE)
        assert (b.start, b.name, b.service, b.end) == (at(10), "Priya Shah", DEFAULT_SERVICE.name, at(10) + SLOT)
        assert store.check(at(10), NOW) == "taken"
        assert store.check(at(9, 30), NOW, HOUR) == "taken"
        assert store.check(at(10, 30), NOW) is None
    finally:
        store.close()
    Appointments(path).close()   # opening it again changes nothing
    rows = sqlite3.connect(path).execute("SELECT name, service, end_utc FROM bookings").fetchall()
    assert rows == [("Priya Shah", DEFAULT_SERVICE.name, "2026-12-14T23:30")]


def test_the_file_itself_still_refuses_the_same_start(store):
    store.book(at(10), "Priya Shah", NOW, HOUR)
    with pytest.raises(Refused) as e:
        store._insert(at(10), "Sam Nguyen", DEFAULT_SERVICE)
    assert e.value.reason == "taken"


# The business file.

SERVICE = '\n[[services]]\nname = "{name}"\nminutes = {minutes}\n'


def _with(tmp_path: Path, *services: tuple[str, object], extra: str = "", top: str = "") -> Path:
    p = tmp_path / "biz.toml"   # slot 60, open 10:00 to 16:00 (6 hours)
    p.write_text(top + BASE + "".join(SERVICE.format(name=n, minutes=m) for n, m in services) + extra)
    return p


def _refused(path: Path, *words: str) -> None:
    with pytest.raises(BusinessFileError) as e:
        load_business(path)
    for w in words:
        assert w in str(e.value), str(e.value)


def test_the_clinic_and_salon_files_list_their_services():
    root = Path(__file__).resolve().parents[1] / "businesses"
    clinic = load_business(root / "clinic.toml")
    salon = load_business(root / "salon.toml")
    assert [(s.name, s.minutes) for s in clinic.services] == [("standard consultation", 30), ("long consultation", 60)]
    assert [(s.name, s.minutes) for s in salon.services] == [("haircut", 60), ("colour", 120)]
    for b in (clinic, salon):   # the first service is one slot: callers hear no change in step 1
        assert b.default_service.minutes == b.calendar.slot_minutes


def test_no_services_listed_is_one_appointment_one_slot_long(tmp_path):
    b = load_business(_with(tmp_path))
    assert [(s.name, s.minutes) for s in b.services] == [("appointment", 60)]


def test_a_service_is_found_by_name_in_any_case(tmp_path):
    b = load_business(_with(tmp_path, ("haircut", 60), ("colour", 120)))
    assert b.service(None).name == "haircut"
    assert b.service("Colour").minutes == 120
    assert b.service("perm") is None


def test_an_empty_list_is_refused(tmp_path):
    _refused(_with(tmp_path, top="services = []\n"), "services", "at least 1")


def test_more_than_six_is_refused(tmp_path):
    _refused(_with(tmp_path, *[(f"service {i}", 60) for i in range(7)]), "services")


def test_two_with_the_same_name_are_refused(tmp_path):
    _refused(_with(tmp_path, ("Haircut", 60), ("haircut", 120)), "same name")


@pytest.mark.parametrize("name", ["", "   ", " haircut"])
def test_a_bad_name_is_refused(tmp_path, name):
    _refused(_with(tmp_path, (name, 60)), "name")


def test_a_length_that_is_not_whole_slots_is_refused(tmp_path):
    _refused(_with(tmp_path, ("haircut", 90)), "haircut", "whole number of 60-minute slots")


def test_a_length_longer_than_the_day_is_refused(tmp_path):
    _refused(_with(tmp_path, ("haircut", 60), ("perm", 420)), "perm", "longer than the open day")
    load_business(_with(tmp_path, ("all day", 360)))   # exactly the day is allowed


@pytest.mark.parametrize("minutes", [0, -60, '"60"'])
def test_minutes_must_be_a_positive_number(tmp_path, minutes):
    _refused(_with(tmp_path, ("haircut", minutes)), "minutes")


def test_a_misspelt_service_field_is_refused(tmp_path):
    _refused(_with(tmp_path, extra='\n[[services]]\nname = "haircut"\nminutes = 60\nprice = 40\n'), "price")
