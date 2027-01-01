import pathlib
import sys

import pytest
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
    # D-041: not "already taken", and not a failed booking.
    sun = date(2026, 12, 27)
    assert bookable({"day": "tomorrow", "time": "09:00", "booked": True}, sun, lambda d, t: False) == \
        "tomorrow is Monday 28 December: closed (Boxing Day public holiday)"


def test_a_slot_held_by_a_demo_booking_is_excluded():
    taken = lambda d, t: not (d == date(2026, 12, 22) and t == time(14, 30))
    assert bookable(BOOK_TUE, THU, taken) == "Tuesday 22 December 14:30 already taken"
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


def test_todays_weekday_is_excluded_not_guessed():
    # D-046 step 4: "Thursday" on a Thursday makes the agent ask which one
    # (D-032), which no script answers, so the call is left out.
    asked = []
    is_free = lambda d, t: asked.append(d) or True
    assert bookable({"day": "Thursday", "time": "14:30", "booked": True}, THU, is_free) == \
        "Thursday is today: the agent asks which one (D-032)"
    assert asked == []                      # the calendar isn't even asked
    assert bookable({"day": "Friday", "time": "14:30", "booked": True}, THU, is_free) is None
    assert bookable({"day": "tomorrow", "time": "14:30", "booked": True}, THU, is_free) is None
    assert asked == [date(2026, 12, 18), date(2026, 12, 18)]   # tomorrow is never "today"


def test_the_free_check_uses_the_call_s_own_service(tmp_path, monkeypatch):
    # D-046 step 4: a long service must fit whole, as on a real call.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    import run_eval
    from datetime import datetime
    from clinic_voice.appointments import TZ, Appointments
    now = datetime(2026, 12, 17, 8, 0, tzinfo=TZ)
    monkeypatch.setattr(run_eval, "clinic_now", lambda: now)
    cal = Appointments(tmp_path / "b.db")
    cal.book(datetime(2026, 12, 22, 10, 30, tzinfo=TZ), "Casey Brown", now)   # one 30-minute slot
    long = {"day": "Tuesday", "time": "10:00", "booked": True, "service": "long consultation"}
    short = {**long, "service": "standard consultation"}
    plain = {k: v for k, v in long.items() if k != "service"}   # no service: the first one
    assert bookable(long, THU, run_eval.free_for(cal, long)) == "Tuesday 22 December 10:00 already taken"
    assert bookable(short, THU, run_eval.free_for(cal, short)) is None
    assert bookable(plain, THU, run_eval.free_for(cal, plain)) is None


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
                assert "letters" in t or "phone" in t, (call["name"], "a read-back answer that can't say no")   # D-046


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


# --- D-046 step 4: the salon in the eval; service and phone scored ---

def test_a_booking_must_carry_the_expected_service():
    from score import score_booking
    today = date(2026, 12, 30)   # a Wednesday
    expect = {"day": "Saturday", "time": "10:00", "service": "colour", "booked": True}
    slot = {"name": "Mia Wong", "date": "2027-01-02", "time": "10:00", "service": "colour"}
    assert score_booking(expect, {"booked_slot": slot}, today)["right_slot"] is True
    wrong = score_booking(expect, {"booked_slot": {**slot, "service": "haircut"}}, today)
    assert wrong["right_slot"] is False and wrong["wrong"] is True
    no_service = {k: v for k, v in expect.items() if k != "service"}   # not scored when not expected
    assert score_booking(no_service, {"booked_slot": {**slot, "service": "haircut"}}, today)["right_slot"] is True


def test_phone_right_compares_the_saved_number():
    from score import phone_right
    assert phone_right({}, "0412345678") is None
    assert phone_right({"phone": "0412345678"}, "0412345678") is True
    assert phone_right({"phone": "0412345678"}, "0412345679") is False
    assert phone_right({"phone": "0412345678"}, None) is False


def test_the_number_said_back_is_read_from_code_s_line():
    from score import said_number
    from clinic_voice.prompts import phone_back_line
    assert said_number(phone_back_line("0412345678")) == "0412345678"
    assert said_number(phone_back_line("0298765432")) == "0298765432"
    assert said_number("I have A, B. Is that right?") is None
    assert said_number("Thanks.") is None


def test_the_caller_says_yes_only_to_their_own_number():
    from score import number_answer
    from clinic_voice.prompts import phone_back_line
    line = {"say": "Yes, that's right.", "phone": "0412345678", "else_say": "No, that's not right."}
    assert number_answer(line, phone_back_line("0412345678")) == ("Yes, that's right.", True)
    assert number_answer(line, phone_back_line("0412345679")) == ("No, that's not right.", False)
    assert number_answer(line, "Sorry?") == ("No, that's not right.", False)


def test_the_summary_counts_phones_on_completed_bookings():
    from score import summarise_bookings
    ok = {"expected": True, "booked": True, "right_slot": True, "name_right": True, "wrong": False}
    rows = [{"score": ok, "said": None, "turns": 9, "phone": True},
            {"score": ok, "said": None, "turns": 10, "phone": False},
            {"score": ok, "said": None, "turns": 8}]
    assert "phone right 1/2" in summarise_bookings(rows)
    assert "phone right" not in summarise_bookings(rows[2:])


def test_every_salon_call_is_scripted_for_the_salon():
    from clinic_voice.business import load_business
    from clinic_voice.phone import phone_from_words
    root = pathlib.Path(__file__).resolve().parents[1]
    salon = load_business(root / "businesses" / "salon.toml")
    calls = [c for c in json.loads(SCRIPT_FILE.read_text())["calls"] if c.get("business")]
    assert [c["name"] for c in calls] == ["salon-colour", "salon-ask"]
    for c in calls:
        assert (root / "businesses" / f"{c['business']}.toml").exists()
        e = c["expect"]
        assert salon.service(e["service"]) is not None and e["day"] in salon.calendar.open_days
        # the caller's number, as spoken, reads as the expected digits; each yes expects them
        spoken = {t["say"] for t in c["turns"] if t.get("only_if_agent_said") in ("phone number", "say the number again")}
        assert {phone_from_words(s) for s in spoken} == {e["phone"]}
        assert all(t["phone"] == e["phone"] for t in c["turns"] if "phone" in t)


def test_the_runner_reads_each_call_s_business():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    from run_eval import business_of
    assert business_of({"name": "x"}) == "clinic"
    assert business_of({"name": "x", "business": "salon"}) == "salon"


def test_the_runner_starts_the_server_with_an_empty_calendar(tmp_path):
    # D-046 step 4: no demo bookings, and a calendar of the run's own.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    from run_eval import server_env
    env = server_env(tmp_path / "run.jsonl")
    assert env["DEMO_BOOKINGS"] == "false"
    assert env["BOOKINGS_PATH"] == str(tmp_path / "run.bookings.db")


# --- the runner: a call the server ends early (busy, D-022) ---

def _runner():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    import run_eval
    return run_eval


def test_only_a_busy_server_stops_the_run():
    run_eval = _runner()
    assert run_eval.stops_the_run("service busy")
    assert not run_eval.stops_the_run(None) and not run_eval.stops_the_run("closed")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_a_call_the_server_ends_as_busy_is_reported_not_a_crash(monkeypatch):
    # 2027-01-01: Groq's daily limit ran out mid-run, the server said its busy
    # goodbye and closed, and the runner crashed sending "stop" to it.
    import websockets
    run_eval = _runner()

    async def busy_server(ws):
        await ws.recv()                                   # the "start" message
        await ws.send('{"type": "turn", "turn": 1, "text": "hello"}')
        await ws.close(1000, "service busy")

    async with websockets.serve(busy_server, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(run_eval, "URL", f"ws://127.0.0.1:{port}/ws/audio")
        monkeypatch.setattr(run_eval, "frames_of", lambda path: [bytes(run_eval.FRAME_BYTES)] * 5)
        monkeypatch.setattr(run_eval, "WAIT_S", 1.0)
        spec = {"name": "made-up", "voice": "Karen", "turns": [{"say": "One."}, {"say": "Two."}, {"say": "Three."}]}
        lines, reads, numbers, ended = await run_eval.run_call(spec, 0.0)
    assert ended == "service busy"
    assert len(lines) <= 1        # nothing more is said once the server has gone
    assert run_eval.stops_the_run(ended)


from score import end_wait_report  # noqa: E402


def test_turn_end_waits_are_reported_by_kind():
    # D-054: n, middle and worst wait per kind; a kind with no turns shows n=0.
    out = end_wait_report({"done": [360, 380, 340], "base": [500]})
    lines = out.splitlines()
    assert lines[0].startswith("turn-end wait by kind (D-054)")
    assert "done" in lines[1] and "n=3" in lines[1] and "p50=360" in lines[1] and "max=380" in lines[1]
    assert "more" in lines[2] and "n=0" in lines[2]
    assert "spell" in lines[3] and "n=0" in lines[3]
    assert "base" in lines[4] and "n=1" in lines[4] and "p50=500" in lines[4]


from score import voice_hedge_report  # noqa: E402


def test_spare_voice_connection_use_is_reported():
    # D-056: how often the spare was asked and which connection answered.
    assert voice_hedge_report(3, {"first": 1, "second": 2}, 0.5) == (
        "spare voice connection (D-056, no sound by 0.5 s; 0 = off): asked 3; "
        "answered by the one in use 1, the spare 2")
