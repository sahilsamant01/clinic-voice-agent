import json
import pytest

from clinic_voice.bargein import echo_score, for_model, heard_text, judge_interruption

S1 = "Thank you."                          # 10 chars
S2 = "What time on Thursday suits you?"    # 32 chars


@pytest.mark.parametrize(
    "played_ms, expected",
    [
        (0, ""),                                       # nothing played
        (500, "Thank"),                                # 5 of 10 chars: "Thank" then a space
        (1000, "Thank you."),                          # exactly sentence 1
        (1500, "Thank you. What"),                     # 1/4 of sentence 2 = "What tim" -> "What"
        (3000, "Thank you. What time on Thursday suits you?"),  # all of it
        (99999, "Thank you. What time on Thursday suits you?"),
    ],
)
def test_heard_text_with_exact_audio_lengths(played_ms, expected):
    # sentence 1 lasted 1000 ms, sentence 2 2000 ms (both finished)
    assert heard_text([(S1, 1000.0), (S2, 2000.0)], played_ms) == expected


def test_half_a_short_sentence_keeps_whole_words_only():
    # 600 of 1000 ms of "Thank you." -> char 6 is inside "you." -> keep "Thank"
    assert heard_text([(S1, 1000.0)], 600) == "Thank"


def test_unfinished_chunk_uses_speaking_speed():
    # Sentence 2 still being generated (None): ~18 chars/s -> 32 chars ~ 1778 ms.
    # 1000 ms (sentence 1) + 889 ms = half of sentence 2 -> "What time on"
    assert heard_text([(S1, 1000.0), (S2, None)], 1889) == "Thank you. What time on"


def test_trailing_comma_is_trimmed():
    assert heard_text([("Sure, what time?", 1000.0)], 330) == "Sure"


@pytest.mark.parametrize(
    "caller, agent, score",
    [
        ("Thursday at ten please", "What time on Thursday suits you?", 0.25),
        ("what time on Thursday", "What time on Thursday suits you?", 1.0),   # echo
        ("No, Friday.", "What time on Thursday suits you?", 0.0),
        ("", "anything", 0.0),
    ],
)
def test_echo_score(caller, agent, score):
    assert echo_score(caller, agent) == score


def test_for_model_turns_interrupted_replies_into_full_text_plus_note():
    history = [
        {"role": "assistant", "content": "Hi there. How can I help?", "heard": "Hi there."},
        {"role": "user", "content": "Book Friday"},
        {"role": "assistant", "content": "Sure, what time?", "heard": ""},
        {"role": "user", "content": "Ten"},
        {"role": "assistant", "content": "Okay."},
    ]
    assert for_model(history) == [
        {"role": "assistant", "content": "Hi there. How can I help?"},
        {"role": "system", "content": 'The caller interrupted your last reply. They only heard: "Hi there."'},
        {"role": "user", "content": "Book Friday"},
        {"role": "assistant", "content": "Sure, what time?"},
        {"role": "system", "content": "The caller interrupted your last reply before hearing any of it."},
        {"role": "user", "content": "Ten"},
        {"role": "assistant", "content": "Okay."},
    ]


# --- D-019: echo guard verdicts ---

AGENT = "Thanks for calling the clinic. What day would you like to come in?"


@pytest.mark.parametrize("caller, final, verdict", [
    ("", False, None),                         # no words yet: keep waiting
    ("", True, "noise"),                       # sound ended with no words
    ("stop please", False, "real"),            # not the agent's words
    ("what day would", False, "echo"),         # the agent's own words
    ("calling the clinic", True, "echo"),
    ("day", False, None),                      # one word the agent also said: wait
    ("day", True, "real"),                     # ...and at the end it counts as real
    ("hello", False, "real"),                  # one word the agent did not say
    ("what day tomorrow please", False, "real"),  # 2 of 4 = 50% agent words
])
def test_judge_interruption(caller, final, verdict):
    assert judge_interruption(caller, AGENT, final=final) == verdict


def test_for_model_can_show_replies_as_json():
    from clinic_voice.bargein import for_model
    history = [{"role": "assistant", "content": "Hi."},
               {"role": "user", "content": "Book Thursday"},
               {"role": "assistant", "content": "Sure, what time?", "details": {"date": "2026-12-17"}, "heard": "Sure"}]
    out = for_model(history, style="json")
    assert json.loads(out[0]["content"]) == {"answer": "Hi.", "date": None, "name": None, "readback": None,
                                             "service": None, "time": None}
    assert out[1] == {"role": "user", "content": "Book Thursday"}
    assert json.loads(out[2]["content"])["date"] == "2026-12-17"
    assert out[3]["role"] == "system"            # the interrupted note still follows
    assert for_model(history)[0] == {"role": "assistant", "content": "Hi."}

