from datetime import date, datetime, time

from clinic_voice.appointments import TZ
from clinic_voice.booking import BookingState, offered_days
from clinic_voice.facts import Facts
from clinic_voice.prompts import system_prompt


def test_offered_days_are_today_and_the_next_fourteen():
    days = offered_days(date(2026, 12, 14))
    assert days[0] == date(2026, 12, 14) and days[-1] == date(2026, 12, 28) and len(days) == 15


def test_merge_fills_corrects_and_keeps():
    s = BookingState()
    s.merge(Facts(date=date(2026, 12, 14), time=time(10)))
    s.merge(Facts(name="Jordan Lee"))                      # null date/time: keep them
    assert (s.name, s.date, s.time) == ("Jordan Lee", date(2026, 12, 14), time(10))
    s.merge(Facts(date=date(2026, 12, 15)))                # "actually make it Tuesday"
    assert s.date == date(2026, 12, 15) and s.time == time(10)


def test_slot_needs_both_date_and_time():
    s = BookingState()
    s.merge(Facts(date=date(2026, 12, 15)))
    assert s.slot() is None
    s.merge(Facts(time=time(14, 30)))
    assert s.slot() == datetime(2026, 12, 15, 14, 30, tzinfo=TZ)


def test_summary_has_no_words():
    s = BookingState()
    s.merge(Facts(name="Jordan Lee", date=date(2026, 12, 15)))
    s.count("ok"); s.count("missing")
    summary = s.summary()
    assert "Jordan" not in str(summary)
    assert summary == {"name": True, "date": True, "time": False, "check": None,
                       "facts": {"ok": 1, "missing": 1, "invalid": 0}}


def test_system_prompt_lists_days_to_copy_and_asks_for_json():
    p = system_prompt(date(2026, 12, 14))
    assert "Monday 14 December = 2026-12-14 (today)" in p
    assert "Tuesday 15 December = 2026-12-15 (tomorrow)" in p
    assert "Monday 28 December = 2026-12-28" in p
    assert "Reply as JSON" in p and 'Only "answer" is spoken' in p


def test_fields_are_the_known_details_as_text():
    s = BookingState()
    assert s.fields() == {"name": None, "date": None, "time": None}
    s.merge(Facts(name="Jo", date=date(2026, 12, 17), time=time(10, 0)))
    assert s.fields() == {"name": "Jo", "date": "2026-12-17", "time": "10:00"}
