from datetime import date, datetime, timedelta, timezone

import pytest

from clinic_voice.appointments import TZ, Appointments, Refused, seed_demo

NOW = datetime(2026, 12, 14, 8, 0, tzinfo=TZ)   # a Monday, before opening
TUE = date(2026, 12, 15)


def at(day, hh, mm=0):
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=TZ)


@pytest.fixture
def store(tmp_path):
    s = Appointments(tmp_path / "bookings.db")
    yield s
    s.close()


def test_a_weekday_has_sixteen_half_hour_slots(store):
    slots = store.free_slots(TUE, NOW)
    assert len(slots) == 16
    assert slots[0] == at(TUE, 9) and slots[-1] == at(TUE, 16, 30)  # last one ends at 17:00


@pytest.mark.parametrize("start, reason", [
    (at(date(2026, 12, 19), 10), "closed"),            # Saturday
    (at(TUE, 8, 30), "outside_hours"),
    (at(TUE, 17), "outside_hours"),                     # would end after closing
    (at(TUE, 10, 15), "off_boundary"),
    (at(date(2026, 12, 11), 10), "past"),               # last Friday
    (at(date(2027, 2, 15), 10), "too_far"),             # a Monday, 63 days ahead
])
def test_check_says_why_a_slot_cannot_be_booked(store, start, reason):
    assert store.check(start, NOW) == reason


def test_check_is_none_for_a_free_slot(store):
    assert store.check(at(TUE, 10), NOW) is None


def test_book_then_the_slot_is_taken(store):
    b = store.book(at(TUE, 10), "  Priya Shah ", NOW)
    assert b.start == at(TUE, 10) and b.name == "Priya Shah"
    assert store.check(at(TUE, 10), NOW) == "taken"
    assert at(TUE, 10) not in store.free_slots(TUE, NOW)
    with pytest.raises(Refused) as e:
        store.book(at(TUE, 10), "Sam Nguyen", NOW)
    assert e.value.reason == "taken"


def test_book_runs_the_checks_itself(store):
    with pytest.raises(Refused) as e:
        store.book(at(date(2026, 12, 19), 10), "Sam Nguyen", NOW)
    assert e.value.reason == "closed"
    assert store.bookings_on(date(2026, 12, 19)) == []


@pytest.mark.parametrize("name", ["", "   ", "x" * 81])
def test_book_refuses_a_missing_or_silly_name(store, name):
    with pytest.raises(Refused) as e:
        store.book(at(TUE, 11), name, NOW)
    assert e.value.reason == "bad_name"


def test_the_database_itself_refuses_a_double_booking(store):
    # Even if our check were skipped, the UNIQUE start time stops it.
    store.book(at(TUE, 10), "Priya Shah", NOW)
    with pytest.raises(Refused) as e:
        store._insert(at(TUE, 10), "Sam Nguyen")
    assert e.value.reason == "taken"


def test_same_moment_in_another_time_zone_is_the_same_slot(store):
    store.book(at(TUE, 10), "Priya Shah", NOW)
    utc = at(TUE, 10).astimezone(timezone.utc)       # 23:00 the day before, in UTC
    assert store.check(utc, NOW) == "taken"


def test_times_without_a_time_zone_are_a_bug(store):
    with pytest.raises(ValueError):
        store.check(datetime(2026, 12, 15, 10), NOW)


def test_past_slots_today_are_not_offered(store):
    noon = at(date(2026, 12, 14), 12, 5)
    slots = store.free_slots(date(2026, 12, 14), noon)
    assert slots[0] == at(date(2026, 12, 14), 12, 30)


def test_bookings_survive_a_restart(tmp_path):
    path = tmp_path / "bookings.db"
    s = Appointments(path)
    s.book(at(TUE, 10), "Priya Shah", NOW)
    s.close()
    s = Appointments(path)
    assert [b.name for b in s.bookings_on(TUE)] == ["Priya Shah"]
    s.close()


def test_seed_demo_takes_some_slots_and_only_once(store):
    n = seed_demo(store, NOW)
    assert n > 0
    taken = sum(len(store.bookings_on(NOW.date() + timedelta(days=d))) for d in range(14))
    assert taken == n
    assert seed_demo(store, NOW) == 0          # already seeded: adds nothing


def test_a_booking_reads_back_at_the_same_local_time(store):
    store.book(at(TUE, 10), "Priya Shah", NOW)
    [b] = store.bookings_on(TUE)
    assert b.start == at(TUE, 10) and b.start.tzinfo is not None
    assert b.start.hour == 10                     # local clinic time, not UTC


def test_no_slot_runs_past_closing():
    from clinic_voice.appointments import CLOSE, SLOT, slots_on
    slots = slots_on(TUE)
    assert len(slots) == 16
    assert (slots[-1] + SLOT).time() == CLOSE
