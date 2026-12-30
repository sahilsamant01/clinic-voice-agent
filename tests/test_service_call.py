"""D-046 step 2: the call knows which service. The reply's service is
checked against the business's list; a business that asks gets the
question first; free times fit the chosen service; the read-back and
booked lines say it."""

from datetime import date, datetime, time
from pathlib import Path

import pytest

from clinic_voice import business, prompts
from clinic_voice.appointments import TZ, Appointments
from clinic_voice.booking import BookingState, offered_days
from clinic_voice.business import load_business
from clinic_voice.facts import REPLY_SCHEMA, Facts, parse_facts
from clinic_voice.notes import clinic_note

CLINIC = Path(__file__).resolve().parents[1] / "businesses" / "clinic.toml"
TODAY = date(2027, 2, 3)                           # a Wednesday
NOW = datetime(2027, 2, 3, 10, 0, tzinfo=TZ)
THU = date(2027, 2, 4)
DAYS = set(offered_days(TODAY))


def _clinic_that(tmp_path, old: str, new: str):
    text = CLINIC.read_text()
    assert text.count(old) == 1
    p = tmp_path / "clinic.toml"   # same stem: same hours, only the services part changed
    p.write_text(text.replace(old, new))
    return load_business(p)


@pytest.fixture
def asks(tmp_path, monkeypatch):
    """The clinic, but it asks which service."""
    biz = _clinic_that(tmp_path, "\nask_service = false\n", "\nask_service = true\n")
    monkeypatch.setattr(business, "BUSINESS", biz)
    return biz


@pytest.fixture
def one_service(tmp_path, monkeypatch):
    """The clinic with only its first service."""
    biz = _clinic_that(tmp_path, '\n[[services]]\nname = "long consultation"\nminutes = 60\n', "")
    monkeypatch.setattr(business, "BUSINESS", biz)
    return biz


@pytest.fixture
def cal(tmp_path):
    c = Appointments(tmp_path / "b.db")
    yield c
    c.close()


# The reply's service field.

def test_the_schema_allows_only_the_business_s_services():
    assert REPLY_SCHEMA["schema"]["properties"]["service"] == {
        "type": ["string", "null"], "enum": ["standard consultation", "long consultation", None]}


@pytest.mark.parametrize("given, kept, status", [
    ("long consultation", "long consultation", "ok"),
    ("Long Consultation", "long consultation", "ok"),   # kept as the file writes it
    (None, None, "ok"),
    ("haircut", None, "invalid"),
    (7, None, "invalid"),
])
def test_the_service_is_checked_against_the_list(given, kept, status):
    facts, got = parse_facts({"service": given}, DAYS)
    assert (facts.service, got) == (kept, status)


def test_a_bad_service_keeps_the_good_fields():
    facts, status = parse_facts({"service": "perm", "name": "Jo Lee", "time": "10:00"}, DAYS)
    assert (facts.service, facts.name, facts.time, status) == (None, "Jo Lee", time(10), "invalid")


def test_the_prompt_lists_the_services():
    assert ("- service: the one the caller asked for, copied from this list: "
            "standard consultation, long consultation. Otherwise null.") in prompts.system_prompt(TODAY)


# The booking details.

def test_the_clinic_books_its_first_service_when_none_is_named():
    s = BookingState(name="Jo Lee", date=THU, time=time(10))
    assert s.details() == ("Jo Lee", THU, time(10), "standard consultation")
    assert s.chosen().minutes == 30


def test_a_named_service_is_kept_and_a_null_does_not_erase_it():
    s = BookingState()
    s.merge(Facts(service="long consultation"))
    s.merge(Facts(name="Jo Lee"))
    assert s.service == "long consultation" and s.chosen().minutes == 60


def test_a_business_that_asks_needs_the_service_before_a_read_back(asks):
    s = BookingState(name="Jo Lee", date=THU, time=time(10))
    assert s.details() is None
    s.merge(Facts(service="long consultation"))
    assert s.details() == ("Jo Lee", THU, time(10), "long consultation")


# What the caller hears.

def test_the_read_back_and_booked_line_say_the_service():
    assert prompts.readback_line("Jo Lee", THU, time(10), "long consultation") == (
        "Just to check: Jo Lee, a long consultation on Thursday 4 February at 10 am. Shall I book that?")
    assert prompts.booked_line(THU, time(10), "long consultation") == (
        "You're booked for a long consultation on Thursday 4 February at 10 am. See you then.")
    assert prompts.readback_line("Jo Lee", THU, time(10)) == (   # none named: the first, said aloud
        "Just to check: Jo Lee, a standard consultation on Thursday 4 February at 10 am. Shall I book that?")


def test_a_service_starting_with_a_vowel_gets_an(tmp_path, monkeypatch):
    biz = _clinic_that(tmp_path, 'name = "long consultation"', 'name = "extended consultation"')
    monkeypatch.setattr(business, "BUSINESS", biz)
    assert "an extended consultation on" in prompts.booked_line(THU, time(10), "extended consultation")


def test_one_service_is_never_said(one_service):
    assert prompts.readback_line("Jo Lee", THU, time(10), "standard consultation") == (
        "Just to check: Jo Lee, Thursday 4 February at 10 am. Shall I book that?")
    assert prompts.booked_line(THU, time(10)) == "You're booked for Thursday 4 February at 10 am. See you then."


def test_one_service_is_never_asked_even_if_the_file_says_so(tmp_path, monkeypatch):
    text = CLINIC.read_text().replace("\nask_service = false\n", "\nask_service = true\n").replace(
        '\n[[services]]\nname = "long consultation"\nminutes = 60\n', "")
    p = tmp_path / "clinic.toml"
    p.write_text(text)
    biz = load_business(p)
    assert biz.ask_service and not biz.asks_service and not biz.says_service


# The note.

def test_the_clinic_note_never_asks_for_the_service(cal):
    note = clinic_note(BookingState(), "Hi, I'd like an appointment.", TODAY, DAYS, cal, NOW)
    assert "service" not in note and "- Ask next for: the day." in note


def test_a_business_that_asks_asks_for_the_service_first(asks, cal):
    note = clinic_note(BookingState(), "Hi, I'd like an appointment.", TODAY, DAYS, cal, NOW)
    assert "- Still needed: service, day, time, name." in note
    assert "- Ask next for: the service (standard consultation or long consultation)." in note


def test_once_named_the_service_is_known_and_the_day_is_next(asks, cal):
    note = clinic_note(BookingState(service="long consultation"), "", TODAY, DAYS, cal, NOW)
    assert "- Known: service long consultation." in note
    assert "- Ask next for: the day." in note


def test_a_service_the_clinic_caller_named_is_known(cal):
    note = clinic_note(BookingState(service="long consultation"), "", TODAY, DAYS, cal, NOW)
    assert "- Known: service long consultation." in note and "- Ask next for: the day." in note


def test_free_times_in_the_note_fit_the_service(cal):
    cal.book(datetime(2027, 2, 4, 12, 0, tzinfo=TZ), "Alex Morgan", NOW)        # 12:00 to 12:30
    short = clinic_note(BookingState(date=THU), "", TODAY, DAYS, cal, NOW)
    long = clinic_note(BookingState(date=THU, service="long consultation"), "", TODAY, DAYS, cal, NOW)
    assert "9 am to 11:30 am" in short and "12:30 pm to 4:30 pm" in short
    assert "9 am to 11 am" in long and "12:30 pm to 4 pm" in long   # each must end by 12:00 or 17:00


def test_the_time_check_in_the_note_uses_the_service(cal):
    st = BookingState(date=THU, time=time(16, 30), service="long consultation")
    note = clinic_note(st, "", TODAY, DAYS, cal, NOW)
    assert "4:30 pm on Thursday 4 February is free" not in note
    assert "4:30 pm on Thursday 4 February is free" in clinic_note(
        BookingState(date=THU, time=time(16, 30)), "", TODAY, DAYS, cal, NOW)


def test_the_next_free_times_fit_the_service(cal):
    cal.book(datetime(2027, 2, 3, 11, 0, tzinfo=TZ), "Alex Morgan", NOW)        # today 11:00 to 11:30
    short = clinic_note(BookingState(), "", TODAY, DAYS, cal, NOW)
    long = clinic_note(BookingState(service="long consultation"), "", TODAY, DAYS, cal, NOW)
    assert "Wednesday 3 February: morning 10:30 am, afternoon every half hour from 12 pm to 4:30 pm" in short
    # 10:30 to 11:30 would cover 11:00, and nothing long starts after 4 pm
    assert "Wednesday 3 February: morning 11:30 am, afternoon every half hour from 12 pm to 4 pm" in long
