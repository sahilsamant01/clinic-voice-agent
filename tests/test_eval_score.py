import pathlib
import sys
from datetime import date

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/eval"))

from score import score_call, summarise  # noqa: E402

MON = date(2026, 12, 14)


def test_all_right():
    exp = {"name": "Alex Taylor", "day": "Thursday", "time": "10:00"}
    got = {"name": "alex  taylor", "date": "2026-12-17", "time": "10:00"}
    assert score_call(exp, got, MON) == {"name": True, "day": True, "time": True}


def test_wrong_weekday_and_missing_time():
    exp = {"name": "Jordan Lee", "day": "Tuesday", "time": "14:30"}
    got = {"name": "Jordan Lee", "date": "2026-12-14", "time": None}
    assert score_call(exp, got, MON) == {"name": True, "day": False, "time": False}


def test_tomorrow_is_relative_to_the_run_day():
    assert score_call({"day": "tomorrow"}, {"date": "2026-12-15"}, MON) == {"day": True}


def test_expected_null_means_the_caller_never_said_it():
    assert score_call({"time": None}, {"time": "09:00"}, MON) == {"time": False}
    assert score_call({"time": None}, {"time": None}, MON) == {"time": True}


def test_fields_not_listed_are_not_scored():
    assert score_call({"name": "Chris"}, {"name": "Chris", "time": "09:00"}, MON) == {"name": True}


def test_no_state_row_counts_as_all_wrong():
    assert score_call({"name": "Chris", "day": "tomorrow"}, None, MON) == {"name": False, "day": False}


def test_summarise_counts_per_field():
    rows = [{"name": True, "day": True}, {"name": False, "day": True, "time": True}]
    assert summarise(rows) == "name 1/2, day 2/2, time 1/1"


def test_rate_limited_replies_are_counted_from_the_server_log():
    from score import rate_limit_warning
    log = ("ERROR:     clinic_voice turn 2: reply failed: groq HTTP 429, retry after 239s\n"
           "ERROR:     clinic_voice turn 3: reply failed: groq timeout (ReadTimeout)\n"
           "ERROR:     clinic_voice turn 4: reply failed: groq HTTP 429\n")
    assert rate_limit_warning(log) == ("WARNING: 2 replies were refused by Groq's rate limit; "
                                       "this run's accuracy and latency are NOT valid (D-022)")
    assert rate_limit_warning("INFO: all fine") is None


# --- D-024: replies that say something is booked (nothing can be, before B4) ---

from score import flagged, promises_booking  # noqa: E402


def test_booked_or_confirmed_is_flagged():
    assert promises_booking("You're booked for Friday at nine.")
    assert promises_booking("That's confirmed, see you then.")
    assert promises_booking("Your appointment is Confirmed.")


def test_ordinary_replies_are_not_flagged():
    assert not promises_booking("Nine am on Friday is free. Can I get your name?")
    assert not promises_booking("I can't book that yet, but I've noted it.")
    assert not promises_booking("")


def test_only_the_models_booked_lines_are_flagged():
    assert flagged("You're booked for Friday.", by_code=False)
    assert not flagged("You're booked for Friday.", by_code=True)
