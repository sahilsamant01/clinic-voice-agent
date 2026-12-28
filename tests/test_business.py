"""D-044: the business file. It loads the clinic as before, refuses a
wrong file with the field's name, and the sentences that state the
hours and open days are built from it."""

import os
import subprocess
import sys
from datetime import date, time, timedelta
from pathlib import Path

import pytest

from clinic_voice import business, prompts
from clinic_voice.business import DEFAULT_FILE, BusinessFileError, Calendar, load_business

GOOD = """\
[calendar]
timezone = "Australia/Melbourne"
opens = "{opens}"
closes = "{closes}"
open_days = {days}
slot_minutes = {slot}
book_ahead_days = {ahead}
holidays_until = 2027-12-31

[calendar.holidays]
2027-01-26 = "Australia Day"
"""


def _file(tmp_path: Path, text: str | None = None, **over) -> Path:
    values = {"opens": "10:00", "closes": "16:00", "days": '["Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]',
              "slot": 60, "ahead": 30} | over
    p = tmp_path / "biz.toml"
    p.write_text(text if text is not None else GOOD.format(**values))
    return p


def _refused(tmp_path, *words, text=None, **over) -> str:
    with pytest.raises(BusinessFileError) as e:
        load_business(_file(tmp_path, text, **over))
    msg = str(e.value)
    for w in words:
        assert w in msg, msg
    return msg


# The clinic's own file.

def test_the_clinic_file_holds_the_clinic():
    c = load_business(DEFAULT_FILE).calendar
    assert c.timezone == "Australia/Sydney"
    assert (c.opens, c.closes) == (time(9), time(17))
    assert c.workdays == {0, 1, 2, 3, 4}
    assert c.slot == timedelta(minutes=30)
    assert c.max_ahead == timedelta(days=60)
    assert c.holidays_until == date(2027, 12, 31)
    assert len(c.holidays) == 27
    assert c.holidays[date(2026, 12, 28)] == "Boxing Day"


def test_the_calendar_uses_the_loaded_file():
    from clinic_voice import appointments as a
    c = business.BUSINESS.calendar
    assert (a.TZ, a.OPEN, a.CLOSE, a.SLOT, a.WORKDAYS, a.MAX_AHEAD, a.HOLIDAYS_UNTIL) == (
        c.tz, c.opens, c.closes, c.slot, c.workdays, c.max_ahead, c.holidays_until)
    assert a.HOLIDAYS == c.holidays


def test_another_file_loads_its_own_values(tmp_path):
    c = load_business(_file(tmp_path)).calendar
    assert c.tz.key == "Australia/Melbourne"
    assert (c.opens, c.closes, c.slot) == (time(10), time(16), timedelta(hours=1))
    assert c.workdays == {1, 2, 3, 4, 5}
    assert c.max_ahead == timedelta(days=30)
    assert c.holidays == {date(2027, 1, 26): "Australia Day"}


# Refused files: each names what is wrong.

def test_missing_file(tmp_path):
    with pytest.raises(BusinessFileError, match="not found"):
        load_business(tmp_path / "nope.toml")


def test_not_toml(tmp_path):
    _refused(tmp_path, "not valid TOML", text="[calendar\nopens = 9")


def test_missing_field(tmp_path):
    _refused(tmp_path, "slot_minutes", "Field required", text=GOOD.format(
        opens="09:00", closes="17:00", days='["Monday"]', slot=30, ahead=60).replace("slot_minutes = 30\n", ""))


def test_misspelt_field_is_not_ignored(tmp_path):
    text = GOOD.format(opens="09:00", closes="17:00", days='["Monday"]', slot=30, ahead=60)
    _refused(tmp_path, "slot_minute", "Extra inputs", text=text.replace("book_ahead_days = 60",
                                                                      "book_ahead_days = 60\nslot_minute = 15"))


def test_unknown_table_is_not_ignored(tmp_path):
    text = GOOD.format(opens="09:00", closes="17:00", days='["Monday"]', slot=30, ahead=60)
    _refused(tmp_path, "salon", "Extra inputs", text=text + "\n[salon]\nname = 'x'\n")


def test_unknown_time_zone(tmp_path):
    text = GOOD.format(opens="09:00", closes="17:00", days='["Monday"]', slot=30, ahead=60)
    _refused(tmp_path, "timezone", "unknown time zone", text=text.replace("Australia/Melbourne", "Australia/Gotham"))


@pytest.mark.parametrize("opens,closes", [("17:00", "09:00"), ("09:00", "09:00")])
def test_opens_must_be_before_closes(tmp_path, opens, closes):
    _refused(tmp_path, "opens must be before closes", opens=opens, closes=closes)


def test_slots_must_fit_the_day(tmp_path):
    _refused(tmp_path, "45-minute slots don't fit", opens="09:00", closes="17:00", slot=45)


def test_a_time_with_seconds_is_refused(tmp_path):
    _refused(tmp_path, "don't fit", opens="09:00:30", closes="17:00", slot=30)


def test_not_a_time(tmp_path):
    _refused(tmp_path, "opens", opens="nine")


@pytest.mark.parametrize("slot", [0, -30])
def test_slot_must_be_positive(tmp_path, slot):
    _refused(tmp_path, "slot_minutes", slot=slot)


def test_slot_must_be_a_number_not_text(tmp_path):
    _refused(tmp_path, "slot_minutes", slot='"30"')


@pytest.mark.parametrize("ahead", [0, -1])
def test_days_ahead_must_be_positive(tmp_path, ahead):
    _refused(tmp_path, "book_ahead_days", ahead=ahead)


@pytest.mark.parametrize("days,words", [
    ('["monday"]', "not a day name"),
    ('["Mon"]', "not a day name"),
    ('["Monday", "Monday"]', "listed twice"),
    ("[]", "at least 1"),
])
def test_open_days_are_checked(tmp_path, days, words):
    _refused(tmp_path, "open_days", words, days=days)


def test_holiday_date_must_be_a_date(tmp_path):
    text = GOOD.format(opens="09:00", closes="17:00", days='["Monday"]', slot=30, ahead=60)
    _refused(tmp_path, "holidays", text=text.replace("2027-01-26", "2027-13-26"))


def test_holiday_needs_a_name(tmp_path):
    text = GOOD.format(opens="09:00", closes="17:00", days='["Monday"]', slot=30, ahead=60)
    _refused(tmp_path, "has no name", text=text.replace('"Australia Day"', '"  "'))


# The same facts in words.

@pytest.mark.parametrize("opens,closes,words", [
    ("09:00", "17:00", "9am to 5pm"),
    ("08:30", "12:00", "8:30am to 12pm"),
    ("00:00", "11:45", "12am to 11:45am"),
    ("12:15", "20:15", "12:15pm to 8:15pm"),
])
def test_hours_words(tmp_path, opens, closes, words):
    assert load_business(_file(tmp_path, opens=opens, closes=closes, slot=15)).calendar.hours_words() == words


@pytest.mark.parametrize("days,words", [
    ('["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]', "Monday to Friday"),
    ('["Friday", "Monday", "Wednesday"]', "Monday, Wednesday and Friday"),
    ('["Tuesday", "Monday"]', "Monday and Tuesday"),
    ('["Saturday"]', "Saturday"),
    ('["Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]', "Tuesday to Saturday"),
])
def test_days_words(tmp_path, days, words):
    assert load_business(_file(tmp_path, days=days)).calendar.days_words() == words


def test_the_prompt_states_the_files_hours(tmp_path, monkeypatch):
    other = load_business(_file(tmp_path, opens="08:00", closes="18:00"))
    monkeypatch.setattr(business, "BUSINESS", other)
    text = prompts.system_prompt(date(2027, 2, 3))
    assert "The clinic is open 8am to 6pm, so" in text
    assert "9am" not in text


def test_the_closed_day_line_states_the_files_days(tmp_path, monkeypatch):
    other = load_business(_file(tmp_path))   # Tuesday to Saturday
    monkeypatch.setattr(business, "BUSINESS", other)
    line = prompts.closed_day_line(date(2027, 2, 1), date(2027, 2, 2))
    assert "We're open Tuesday to Saturday. " in line


# BUSINESS_FILE picks the file, without API keys.

def _python(code: str, **env) -> subprocess.CompletedProcess:
    clean = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")} | env
    return subprocess.run([sys.executable, "-c", code], env=clean, capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parents[1] / "tests", timeout=60)


def test_business_file_setting_picks_the_file(tmp_path):
    r = _python("from clinic_voice.appointments import OPEN, WORKDAYS; print(OPEN, sorted(WORKDAYS))",
                BUSINESS_FILE=str(_file(tmp_path)))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "10:00:00 [1, 2, 3, 4, 5]"


def test_a_bad_file_stops_the_import(tmp_path):
    r = _python("import clinic_voice.appointments", BUSINESS_FILE=str(_file(tmp_path, slot=50)))   # 6 hours: 50 does not fit
    assert r.returncode != 0
    assert "BusinessFileError" in r.stderr and "50-minute slots don't fit" in r.stderr


def test_default_is_the_clinic_without_keys():
    r = _python("from clinic_voice.appointments import OPEN; print(OPEN)")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "09:00:00"


def test_calendar_is_frozen():
    with pytest.raises(Exception):
        business.BUSINESS.calendar.slot_minutes = 15   # type: ignore[misc]
    assert isinstance(business.BUSINESS.calendar, Calendar)
