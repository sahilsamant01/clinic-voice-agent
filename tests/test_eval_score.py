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


# --- D-026: booking completion ---

from datetime import time  # noqa: E402

from score import bookable, callback_line, said_ok, score_booking, score_callback, summarise_bookings  # noqa: E402

THU = date(2026, 12, 17)   # a Thursday


def _state(booked_slot=None):
    return {"booked": booked_slot is not None, "booked_slot": booked_slot}


def _slot(d, t, name="Alex Taylor"):
    return {"name": name, "date": d, "time": t}


BOOK_TUE = {"name": "Jordan Lee", "day": "Tuesday", "time": "14:30", "booked": True}


def test_the_expected_slot_booked_is_completed():
    s = score_booking(BOOK_TUE, _state(_slot("2026-12-22", "14:30", "Jordan Lee")), THU)
    assert s == {"expected": True, "booked": True, "right_slot": True, "name_right": True, "wrong": False}


def test_a_misheard_name_still_completes_but_is_shown():
    s = score_booking(BOOK_TUE, _state(_slot("2026-12-22", "14:30", "Jordan Leigh")), THU)
    assert s["right_slot"] and not s["wrong"] and s["name_right"] is False


def test_another_slot_is_a_wrong_booking():
    s = score_booking(BOOK_TUE, _state(_slot("2026-12-22", "15:00", "Jordan Lee")), THU)
    assert s["right_slot"] is False and s["wrong"] is True


def test_booking_when_none_was_wanted_is_wrong():
    s = score_booking({"booked": False}, _state(_slot("2026-12-22", "15:00")), THU)
    assert s["wrong"] is True and s["expected"] is False


def test_not_booking_when_none_was_wanted_is_fine():
    s = score_booking({"booked": False}, _state(None), THU)
    assert s == {"expected": False, "booked": False, "right_slot": None, "name_right": None, "wrong": False}


def test_not_booking_when_wanted_is_incomplete_not_wrong():
    s = score_booking(BOOK_TUE, _state(None), THU)
    assert s["booked"] is False and s["wrong"] is False


def test_no_state_counts_as_not_booked():
    assert score_booking(BOOK_TUE, None, THU)["booked"] is False


def test_unscored_without_a_booked_expectation():
    assert score_booking({"day": "Tuesday"}, _state(None), THU) is None


def test_tomorrow_on_a_weekend_is_excluded():
    fri = date(2026, 12, 18)
    assert bookable({"day": "tomorrow", "time": "09:00", "booked": True}, fri, lambda d, t: True) == \
        "tomorrow is Saturday: closed"


def test_tomorrow_on_a_public_holiday_is_excluded():
    # D-041: not "already taken (demo booking)", and not a failed booking.
    sun = date(2026, 12, 27)
    assert bookable({"day": "tomorrow", "time": "09:00", "booked": True}, sun, lambda d, t: False) == \
        "tomorrow is Monday 28 December: closed (Boxing Day public holiday)"


def test_a_slot_held_by_a_demo_booking_is_excluded():
    taken = lambda d, t: not (d == date(2026, 12, 22) and t == time(14, 30))
    assert bookable(BOOK_TUE, THU, taken) == "Tuesday 22 December 14:30 already taken (demo booking)"
    assert bookable(BOOK_TUE, THU, lambda d, t: True) is None
    assert bookable({"booked": False}, THU, taken) is None


def test_the_call_back_line_is_checked():
    assert said_ok({"said": "call you back"}, ["Sorry.", "The clinic team will call you back."]) is True
    assert said_ok({"said": "call you back"}, ["Sure, which day?"]) is False
    assert said_ok({}, ["anything"]) is None


def test_booking_summary():
    rows = [
        {"score": score_booking(BOOK_TUE, _state(_slot("2026-12-22", "14:30", "Jordan Lee")), THU), "turns": 5},
        {"score": score_booking(BOOK_TUE, _state(_slot("2026-12-22", "14:30", "Jordan Leigh")), THU), "turns": 6},
        {"score": score_booking(BOOK_TUE, _state(None), THU), "turns": None},
        {"score": score_booking({"booked": False}, _state(None), THU), "turns": None, "said": True},
        {"score": None, "excluded": "tomorrow is Saturday: closed"},
    ]
    assert summarise_bookings(rows) == (
        "completed 2/3, WRONG bookings 0, name right 1/2, call-back line 1/1, "
        "turns to a booking [5, 6]; excluded 1 (tomorrow is Saturday: closed)")


def test_right_time_on_the_wrong_day_is_wrong():
    s = score_booking(BOOK_TUE, _state(_slot("2026-12-23", "14:30", "Jordan Lee")), THU)   # a Wednesday
    assert s["right_slot"] is False and s["wrong"] is True


def test_an_unwanted_booking_is_wrong_even_at_the_named_slot():
    expect = {"day": "Tuesday", "time": "14:30", "booked": False}
    assert score_booking(expect, _state(_slot("2026-12-22", "14:30")), THU)["wrong"] is True


def test_todays_weekday_means_next_week():
    asked = []
    bookable({"day": "Thursday", "time": "14:30", "booked": True}, THU, lambda d, t: asked.append(d) or True)
    assert asked == [date(2026, 12, 24)]


def test_names_match_whatever_the_case():
    s = score_booking(BOOK_TUE, _state(_slot("2026-12-22", "14:30", "jordan  LEE")), THU)
    assert s["name_right"] is True


# --- D-027: the run says which model it used ---

from score import model_label  # noqa: E402


def test_the_main_model_is_named_plainly():
    assert model_label({}, "qwen/qwen3.8-27b") == "qwen/qwen3.8-27b"
    assert model_label({"GROQ_MODEL": "qwen/qwen3.8-27b"}, "qwen/qwen3.8-27b") == "qwen/qwen3.8-27b"


def test_any_other_model_is_marked_practice():
    assert model_label({"GROQ_MODEL": "openai/gpt-oss-20b"}, "qwen/qwen3.8-27b") == \
        "openai/gpt-oss-20b (PRACTICE run: not for quoting, D-027)"


# --- D-022 addendum: a pause between scripted calls ---

from score import pause_after  # noqa: E402


def test_every_call_but_the_last_is_followed_by_the_pause():
    assert [pause_after(i, 3, 30) for i in range(3)] == [30, 30, 0.0]


def test_a_single_call_has_no_pause():
    assert pause_after(0, 1, 30) == 0.0


# --- D-030: the name line ---

from score import name_line  # noqa: E402


def test_name_line_right_with_its_confidence():
    assert name_line({"name": "Lee Chen"}, {"name": "lee chen", "name_conf": 0.934}) == \
        "right, Deepgram confidence 0.93"


def test_name_line_wrong_and_not_heard_as_said():
    assert name_line({"name": "Priya Shah"}, {"name": "Priyasha", "name_conf": None}) == \
        "WRONG, Deepgram confidence not heard as said"


def test_name_line_when_the_call_expects_no_name():
    assert name_line({}, {"name": "Sam", "name_conf": 0.5}).startswith("not scored")


from score import groq_report  # noqa: E402


def _row(queue, total, wait, prompt=5):
    return {"queue": queue, "prompt": prompt, "completion": total - prompt, "total": total,
            "wait": wait, "net": wait - queue - total}


def test_groq_report_shows_each_part_and_names_the_part_that_grows():
    # 10 replies: 9 quick, 1 slow because Groq's queue was long (D-033).
    rows = [_row(50, 300, 500) for _ in range(9)] + [_row(450, 310, 1000)]
    out = groq_report(rows)
    assert "queue                10      50     450     450" in out
    assert "wait                 10     500    1000    1000" in out
    assert "slowest 1 of 10 replies (wait >= 1000 ms): Groq's queue grows most, +400 ms" in out


def test_groq_report_names_writing_when_that_grows():
    rows = [_row(50, 300, 500) for _ in range(9)] + [_row(50, 700, 900)]
    assert "Groq writing (prompt + completion) grows most, +400 ms" in groq_report(rows)


def test_groq_report_with_missing_figures_still_shows_what_it_has():
    rows = [{"queue": None, "prompt": None, "completion": None, "total": None, "wait": 400, "net": None}]
    out = groq_report(rows)
    assert "wait                  1     400     400     400" in out
    assert "queue" not in out and "slowest" not in out


def test_groq_report_with_no_replies():
    assert groq_report([]) == "groq times (D-033): none recorded"


# --- D-043: saved call-backs ---

CANCEL = {"name": "Sam Nguyen", "day": "Friday", "booked": False, "said": "call you back", "reason": "cancel"}


def test_a_saved_callback_is_scored_on_reason_and_name():
    state = {"callback_saved": {"reason": "cancel", "name": "Sam Gooyan", "date": "2027-01-08", "time": "09:00"}}
    score = score_callback(CANCEL, state)
    assert score == {"saved": True, "reason_right": True, "name_right": False}
    assert callback_line(CANCEL, state, score) == (
        "saved, reason cancel (right), name 'Sam Gooyan' (WRONG), day 2027-01-08, time 09:00")


def test_a_missing_callback_is_not_saved_and_other_calls_are_not_scored():
    assert score_callback(CANCEL, {"callback_saved": None}) == {"saved": False, "reason_right": None, "name_right": None}
    assert callback_line(CANCEL, None, score_callback(CANCEL, None)) == "NOT saved"
    assert score_callback({"name": "Alex Taylor", "booked": True}, {}) is None


def test_the_summary_counts_saved_callbacks():
    rows = [{"said": True, "turns": None, "callback": {"saved": True, "reason_right": True, "name_right": False}},
            {"said": True, "turns": None, "callback": {"saved": False, "reason_right": None, "name_right": None}}]
    assert summarise_bookings(rows).endswith(
        "call-back line 2/2, turns to a booking [], call-backs saved 1/2 (reason right 1/1, name right 0/1)")


def test_a_wrong_callback_reason_is_marked():
    state = {"callback_saved": {"reason": "move", "name": "Sam Nguyen", "date": None, "time": None}}
    score = score_callback(CANCEL, state)
    assert score == {"saved": True, "reason_right": False, "name_right": True}
    assert "reason move (WRONG), name 'Sam Nguyen' (right)" in callback_line(CANCEL, state, score)


# --- D-045: the scripted caller answers a letters read-back honestly ---

import json  # noqa: E402
import re  # noqa: E402

from clinic_voice.prompts import letters_line, spell_line  # noqa: E402
from score import letters_answer, said_letters, summarise_letters  # noqa: E402

SCRIPT_FILE = pathlib.Path(__file__).resolve().parents[1] / "scripts/eval/calls.json"
YES_LINE = {"say": "Yes, that's right.", "only_if_agent_said": "Is that right?", "letters": "jordan",
            "else_say": "No, that's not right."}


def test_said_letters_reads_code_s_line():
    assert said_letters(letters_line("Jdan")) == "jdan"
    assert said_letters("Thanks, I have J. Is that right?") == "j"
    assert said_letters("What is your name?") is None


def test_the_caller_says_no_to_wrong_letters_and_yes_to_right_ones():
    assert letters_answer(YES_LINE, letters_line("Jdan")) == ("No, that's not right.", False)
    assert letters_answer(YES_LINE, letters_line("Jordan")) == ("Yes, that's right.", True)
    either = dict(YES_LINE, letters=["shah", "priyashah"])
    assert letters_answer(either, letters_line("Priyashah"))[1] and letters_answer(either, letters_line("Shah"))[1]
    assert not letters_answer(either, letters_line("Sha"))[1]


def test_summarise_letters():
    assert summarise_letters([("jdan", False), ("lee", True)]) == "2 said back, right 1, caller said no 1"
    assert summarise_letters([]) == "0 said back, right 0, caller said no 0"


def _spelled(say):
    """'L, double E.' -> 'lee'"""
    return re.sub(r"double (\w)", r"\1\1", say.lower()).replace(",", "").replace(".", "").replace(" ", "")


def test_every_scripted_read_back_answer_expects_the_letters_the_caller_spelled():
    for call in json.loads(SCRIPT_FILE.read_text())["calls"]:
        spelled = set()
        for t in call["turns"]:
            if re.fullmatch(r"(?:[A-Z]|double [A-Z])(?:, (?:[A-Z]|double [A-Z]))*\.", t["say"]):
                spelled.add(_spelled(t["say"]))
            if "letters" in t:
                want = t["letters"] if isinstance(t["letters"], list) else [t["letters"]]
                assert t["else_say"] == "No, that's not right." and t["only_if_agent_said"] == "Is that right?"
                assert set(want) <= spelled, (call["name"], want, spelled)
            if t.get("only_if_agent_said") == "Is that right?":
                assert "letters" in t, (call["name"], "a read-back answer that can't say no")


def test_re_spell_cues_match_code_s_spell_again_line():
    lines = [spell_line("Sam Nguyen", again=True), spell_line("Chris", again=True),
             spell_line("Jordan Lee", again=True, first=True)]
    for call in json.loads(SCRIPT_FILE.read_text())["calls"]:
        for t in call["turns"]:
            cue = t.get("only_if_agent_said", "")
            if cue.endswith("one letter"):
                assert any(cue in line for line in lines), cue


def test_audio_is_made_for_both_answers_of_a_read_back():
    from make_audio import lines_of
    assert lines_of(YES_LINE) == ["Yes, that's right.", "No, that's not right."]
    assert lines_of({"say": "Bye."}) == ["Bye."]
