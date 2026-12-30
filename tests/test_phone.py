"""D-046 step 3: a required phone number. Code reads it from the caller's
words, says it back in groups, tries twice, and stores it only in the
bookings file."""

import sqlite3
from datetime import date, datetime
from pathlib import Path

import pytest

from clinic_voice.appointments import TZ, Appointments
from clinic_voice.booking import BookingState
from clinic_voice.business import BusinessFileError, load_business
from clinic_voice.phone import grouped, phone_from_words, spoken_number
from clinic_voice.prompts import phone_back_line

ROOT = Path(__file__).resolve().parents[1] / "businesses"


# Reading the number.

@pytest.mark.parametrize("said, number", [
    ("0412 345 678.", "0412345678"),
    ("It's 0412345678.", "0412345678"),
    ("0412-345-678", "0412345678"),
    ("zero four one two, three four five, six seven eight.", "0412345678"),
    ("Oh four one two three four five six seven eight.", "0412345678"),
    ("0 4 double 1, 2 3 4, 5 6 7.", "0411234567"),
    ("oh four triple one two three four five six", "0411123456"),
    ("+61 412 345 678", "0412345678"),
    ("61 412 345 678", "0412345678"),
    ("My number is 02 9876 5432, thanks.", "0298765432"),
    ("03 9123 4567", "0391234567"),
    ("07 3123 4567", "0731234567"),
    ("08 9123 4567", "0891234567"),
])
def test_a_number_is_read_from_the_caller_s_words(said, number):
    assert phone_from_words(said) == number


@pytest.mark.parametrize("said", [
    "0412 345 67",          # nine digits
    "0412 345 6789",        # eleven
    "0512 345 678",         # not an Australian start
    "1412 345 678",
    "0112 345 678",
    "I'm not sure.",
    "",
    "Yes.",
])
def test_anything_else_is_not_a_number(said):
    assert phone_from_words(said) is None


def test_double_applies_to_the_next_digit_only():
    # a word between cancels it: "uh" leaves 0412345678, not 0411... (11 digits)
    assert phone_from_words("0 4 double, uh, 1 2 3 4 5 6 7 8") == "0412345678"
    assert phone_from_words("0 4 double 1 2 3 4 5 6 7") == "0411234567"


@pytest.mark.parametrize("number, groups, said", [
    ("0412345678", ["0412", "345", "678"], "0 4 1 2, 3 4 5, 6 7 8"),
    ("0298765432", ["02", "9876", "5432"], "0 2, 9 8 7 6, 5 4 3 2"),
])
def test_it_is_said_back_in_groups(number, groups, said):
    assert grouped(number) == groups and spoken_number(number) == said
    assert phone_back_line(number) == f"I have {said}. Is that right?"


# The business file.

def test_the_salon_requires_a_phone_and_the_clinic_does_not():
    assert load_business(ROOT / "salon.toml").needs_phone
    clinic = load_business(ROOT / "clinic.toml")
    assert clinic.required == ["name"] and not clinic.needs_phone


@pytest.mark.parametrize("required, words", [
    ('["name", "email"]', "'email' is not a field code can collect"),
    ('["phone"]', '"name" must be required'),
    ('["name", "phone", "phone"]', "listed twice"),
    ("[]", '"name" must be required'),
])
def test_a_bad_required_list_stops_the_server(tmp_path, required, words):
    text = (ROOT / "clinic.toml").read_text().replace("\nask_service = false\n",
                                                      f"\nask_service = false\nrequired = {required}\n")
    p = tmp_path / "clinic.toml"
    p.write_text(text)
    with pytest.raises(BusinessFileError) as e:
        load_business(p)
    assert words in str(e.value)


# The booking state.

def test_a_number_said_back_and_confirmed_is_kept():
    s = BookingState(phone_asked=1)
    assert s.phone_answered()
    assert s.take_phone("0412345678") == "confirm" and s.phone_confirming() and s.phone is None
    assert s.take_phone_confirmation("Yes, that's right.") == "given"
    assert (s.phone, s.phone_result, s.phone_confirming(), s.phone_answered()) == ("0412345678", "given", False, False)


@pytest.mark.parametrize("answer", ["No.", "No, it's 0413.", "Yes, no, wait.", "Hmm."])
def test_anything_but_a_clear_yes_asks_again(answer):
    s = BookingState(phone_asked=1, phone_candidate="0412345678")
    assert s.take_phone_confirmation(answer) == "again"
    assert s.phone is None and s.phone_result is None and s.phone_answered()


def test_after_two_asks_it_is_missing():
    s = BookingState(phone_asked=1)
    assert s.take_phone(None) == "again"
    s.phone_asked = 2
    assert s.take_phone(None) == "missing"
    assert (s.phone, s.phone_result, s.phone_answered()) == (None, "missing", False)
    s2 = BookingState(phone_asked=2, phone_candidate="0412345678")
    assert s2.take_phone_confirmation("No.") == "missing"


def test_the_log_summary_holds_a_code_never_the_digits():
    s = BookingState(phone="0412345678", phone_result="given")
    summary = s.summary()
    assert summary["phone"] == "given" and "0412" not in str(summary) and "345" not in str(summary)


# The bookings file.

def test_a_booking_keeps_its_phone(tmp_path):
    store = Appointments(tmp_path / "b.db")
    now = datetime(2026, 12, 14, 8, 0, tzinfo=TZ)
    start = datetime(2026, 12, 15, 10, 0, tzinfo=TZ)
    b = store.book(start, "Priya Shah", now, phone="0412345678")
    assert b.phone == "0412345678"
    [got] = store.bookings_on(date(2026, 12, 15))
    assert got.phone == "0412345678"
    store.book(datetime(2026, 12, 15, 11, 0, tzinfo=TZ), "Sam Nguyen", now)
    assert [x.phone for x in store.bookings_on(date(2026, 12, 15))] == ["0412345678", None]
    store.close()


def test_a_file_from_before_gets_an_empty_phone_column(tmp_path):
    path = tmp_path / "b.db"
    db = sqlite3.connect(path)   # as step 1 left it: service and end, no phone
    db.execute("CREATE TABLE bookings (id INTEGER PRIMARY KEY, start_utc TEXT NOT NULL UNIQUE, name TEXT NOT NULL,"
               " created_utc TEXT NOT NULL, service TEXT, end_utc TEXT)")
    db.execute("INSERT INTO bookings VALUES (1, '2026-12-14T23:00', 'Priya Shah', '2026-12-01T00:00:00',"
               " 'standard consultation', '2026-12-14T23:30')")
    db.commit()
    db.close()
    store = Appointments(path)
    [b] = store.bookings_on(date(2026, 12, 15))
    assert (b.name, b.service, b.phone) == ("Priya Shah", "standard consultation", None)
    store.close()
