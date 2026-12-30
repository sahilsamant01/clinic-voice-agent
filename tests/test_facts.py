from datetime import date, time

import pytest

from clinic_voice.facts import REPLY_SCHEMA, Facts, parse_facts, read_reply

DAYS = {date(2026, 12, 15), date(2026, 12, 17)}


# --- field checks ---

def test_parse_good_line():
    f, status = parse_facts('{"name": " Priya  Shah ", "date": "2026-12-17", "time": "14:30", "readback": null}', DAYS)
    assert status == "ok"
    assert f == Facts(name="Priya Shah", date=date(2026, 12, 17), time=time(14, 30), readback=None)


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", "", '{"name": "Pri'])
def test_parse_broken_json_is_invalid_and_empty(raw):
    f, status = parse_facts(raw, DAYS)
    assert status == "invalid" and f == Facts()


@pytest.mark.parametrize("field, value", [
    ("date", "2026-12-16"),       # not in the list of days offered
    ("date", "Thursday"),
    ("time", "25:00"),
    ("time", "10am"),
    ("name", "x" * 81),
    ("name", 42),
    ("readback", "maybe"),
])
def test_a_bad_field_is_dropped_the_good_ones_kept(field, value):
    import json
    line = {"name": "Sam Nguyen", "date": "2026-12-15", "time": "09:00", "readback": None}
    line[field] = value
    f, status = parse_facts(json.dumps(line), DAYS)
    assert status == "invalid"
    assert getattr(f, field) is None
    kept = {"name": "Sam Nguyen", "date": date(2026, 12, 15), "time": time(9, 0)}
    for k, v in kept.items():
        if k != field:
            assert getattr(f, k) == v


def test_missing_keys_mean_not_said():
    f, status = parse_facts('{"readback": "yes"}', DAYS)
    assert status == "ok" and f == Facts(readback="yes")


def test_missing_line_is_reported_as_missing():
    assert parse_facts(None, DAYS) == (Facts(), "missing")


# --- the whole reply as JSON (D-021) ---

def test_read_reply_splits_answer_from_details():
    raw = '{"answer": "Sure, \\"ten\\" it is.", "date": "2026-12-17", "name": null, "readback": null, "time": "10:00"}'
    answer, facts, status = read_reply(raw, DAYS)
    assert answer == 'Sure, "ten" it is.'
    assert status == "ok" and facts == Facts(date=date(2026, 12, 17), time=time(10, 0))


def test_plain_text_reply_is_spoken_and_counted_missing():
    assert read_reply("Sure, what time?", DAYS) == ("Sure, what time?", Facts(), "missing")


@pytest.mark.parametrize("raw", ['{"answer": "Sure, wh', '{"answer": 42}', '{"date": "2026-12-17"}', "[1]"])
def test_broken_json_reply_has_no_answer_and_is_invalid(raw):
    answer, facts, status = read_reply(raw, DAYS)
    assert answer == "" and status == "invalid"


def test_bad_detail_keeps_the_answer():
    raw = '{"answer": "Okay.", "date": "2030-01-01", "name": "Sam Nguyen", "readback": null, "time": null}'
    answer, facts, status = read_reply(raw, DAYS)
    assert answer == "Okay." and status == "invalid" and facts == Facts(name="Sam Nguyen")


def test_schema_puts_answer_first_and_requires_every_field():
    props = list(REPLY_SCHEMA["schema"]["properties"])
    assert sorted(props)[0] == "answer"          # Groq orders fields alphabetically
    assert set(REPLY_SCHEMA["schema"]["required"]) == set(props) == {"answer", "name", "date", "time", "readback",
                                                                      "service"}
    assert REPLY_SCHEMA["strict"] is True


def test_reply_json_matches_what_groq_writes():
    # Same field order as Groq's replies (alphabetical), so history shows the format.
    from clinic_voice.facts import reply_json
    assert reply_json("Hi.", {}) == ('{"answer": "Hi.", "date": null, "name": null, "readback": null, '
                                     '"service": null, "time": null}')
    assert reply_json("Ok.", {"name": "Jo", "date": "2026-12-17", "time": "10:00"}) == (
        '{"answer": "Ok.", "date": "2026-12-17", "name": "Jo", "readback": null, "service": null, "time": "10:00"}')


def test_plain_messages_turn_a_json_request_into_plain_speech():
    from clinic_voice.facts import plain_messages, reply_json
    msgs = [{"role": "system", "content": "RULES\nReply as JSON..."},
            {"role": "assistant", "content": reply_json("Hi.", {})},
            {"role": "user", "content": "Book Thursday"},
            {"role": "assistant", "content": reply_json("Sure, what time?", {"date": "2026-12-17"})},
            {"role": "system", "content": "The caller interrupted your last reply."},
            {"role": "user", "content": "{weird but said by the caller}"}]
    assert plain_messages(msgs, "RULES") == [
        {"role": "system", "content": "RULES"},
        {"role": "assistant", "content": "Hi."},
        {"role": "user", "content": "Book Thursday"},
        {"role": "assistant", "content": "Sure, what time?"},
        {"role": "system", "content": "The caller interrupted your last reply."},
        {"role": "user", "content": "{weird but said by the caller}"},  # only the agent's replies change
    ]


def test_plain_messages_leave_plain_replies_alone():
    from clinic_voice.facts import plain_messages
    msgs = [{"role": "system", "content": "X"}, {"role": "assistant", "content": "Hello there."}]
    assert plain_messages(msgs, "R") == [{"role": "system", "content": "R"},
                                         {"role": "assistant", "content": "Hello there."}]
