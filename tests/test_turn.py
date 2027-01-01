"""TurnDetector with exact, made-up probabilities. 0.1 s windows keep the
arithmetic readable; real windows are 0.032 s."""

import dataclasses

import pytest

from clinic_voice.turn import SilenceHeld, SpeechResumed, SpeechStarted, State, TurnConfig, TurnDetector, TurnEnded  # noqa: F401

W = 0.1  # window length in these tests


NO_EARLY = TurnConfig(early_s=0)  # most tests are about the turn itself


def run(probs, config=NO_EARLY, floor=False):
    """Feed probabilities one window each; return (window_end_s, event) pairs.
    floor=True: the agent is talking (stricter speech start, D-011)."""
    detector = TurnDetector(config)
    detector.agent_has_floor = floor
    events = []
    for i, p in enumerate(probs, start=1):
        event = detector.feed(p, round(i * W, 3), W)
        if event:
            # Round float noise (0.30000000000000004) for readable asserts.
            rounded = dataclasses.replace(
                event, **{f.name: round(getattr(event, f.name), 6) for f in dataclasses.fields(event)}
            )
            events.append((round(i * W, 3), rounded))
    return events, detector


def test_speech_then_silence_is_one_turn():
    # 0.0-0.2 quiet, 0.2-1.0 speech, then quiet.
    events, detector = run([0.0, 0.0] + [0.9] * 8 + [0.0] * 6)
    assert events == [
        (0.4, SpeechStarted(at_s=0.2)),   # confirmed after 0.2 s >= 0.15 s
        (1.5, TurnEnded(speech_start_s=0.2, speech_end_s=1.0, decided_at_s=1.5)),
    ]
    assert detector.state is State.SILENT


def test_speech_end_is_end_of_speech_not_decision_time():
    events, _ = run([0.9] * 5 + [0.0] * 5)
    turn = events[-1][1]
    assert turn.speech_end_s == 0.5          # caller stopped here
    assert turn.decided_at_s == 1.0          # we knew here
    # The 0.5 s between them is OUR wait and must count against latency.


def test_short_blip_is_ignored():
    events, detector = run([0.0, 0.9, 0.0, 0.0])  # 0.1 s < 0.15 s minimum
    assert events == []
    assert detector.state is State.SILENT


def test_pause_shorter_than_silence_does_not_end_turn():
    # "I'd like to book..." 0.3 s pause "...Thursday", then done.
    events, _ = run([0.9] * 4 + [0.0] * 3 + [0.9] * 4 + [0.0] * 5)
    assert [type(e) for _, e in events] == [SpeechStarted, TurnEnded]
    assert events[-1][1].speech_end_s == pytest.approx(1.1)  # after "Thursday"


def test_pause_longer_than_silence_splits_into_two_turns():
    events, _ = run([0.9] * 4 + [0.0] * 6 + [0.9] * 4 + [0.0] * 5)
    assert [type(e) for _, e in events] == [SpeechStarted, TurnEnded, SpeechStarted, TurnEnded]


def test_hysteresis_middle_scores_do_not_flip_state():
    # Scores between 0.35 and 0.5 neither start nor end speech.
    events, _ = run([0.45] * 10)
    assert events == []
    events, detector = run([0.9] * 3 + [0.45] * 10)
    assert [type(e) for _, e in events] == [SpeechStarted]
    assert detector.state is State.SPEAKING  # still speaking: 0.45 isn't quiet


def test_middle_scores_while_ending_neither_resume_nor_reset_timer():
    # Quiet starts at 0.3; 0.4 scores in between don't restart the 0.5 s clock.
    events, _ = run([0.9] * 3 + [0.0, 0.4, 0.0, 0.4, 0.0])
    assert events[-1] == (0.8, TurnEnded(speech_start_s=0.0, speech_end_s=0.3, decided_at_s=0.8))


def test_silence_setting_changes_when_turn_ends():
    events, _ = run([0.9] * 3 + [0.0] * 10, TurnConfig(silence_s=0.8, early_s=0))
    assert events[-1][1].decided_at_s == pytest.approx(1.1)  # 0.3 + 0.8


def test_bad_thresholds_rejected():
    with pytest.raises(ValueError):
        TurnConfig(start_threshold=0.3, end_threshold=0.5)


# --- SilenceHeld (D-008): ask for text early, once per pause ---

def test_silence_held_comes_once_before_turn_ends():
    events, _ = run([0.9] * 3 + [0.0] * 6, TurnConfig(early_s=0.2))
    assert events == [
        (0.2, SpeechStarted(at_s=0.0)),   # 2 windows >= 150 ms minimum
        (0.5, SilenceHeld(quiet_since_s=0.3)),   # 0.2 s into the quiet
        (0.8, TurnEnded(speech_start_s=0.0, speech_end_s=0.3, decided_at_s=0.8)),
    ]


def test_each_pause_can_trigger_silence_held_again():
    # pause 0.3 s (held, not ended), resume, then a final pause
    events, _ = run([0.9] * 3 + [0.0] * 3 + [0.9] * 3 + [0.0] * 6, TurnConfig(early_s=0.2))
    kinds = [type(e).__name__ for _, e in events]
    assert kinds == ["SpeechStarted", "SilenceHeld", "SpeechResumed", "SilenceHeld", "TurnEnded"]


def test_breath_shorter_than_early_does_not_trigger():
    events, _ = run([0.9] * 3 + [0.0] + [0.9] * 3 + [0.0] * 6, TurnConfig(early_s=0.2))
    assert [type(e).__name__ for _, e in events].count("SilenceHeld") == 1  # only the final pause


def test_early_zero_turns_it_off():
    events, _ = run([0.9] * 3 + [0.0] * 6, TurnConfig(early_s=0))
    assert not any(isinstance(e, SilenceHeld) for _, e in events)


def test_early_must_be_shorter_than_silence():
    with pytest.raises(ValueError):
        TurnConfig(early_s=0.5, silence_s=0.5)


# --- D-011: stricter start while the agent is talking ---

def test_speech_needs_250_ms_while_agent_talks():
    # 200 ms of speech: enough normally (150 ms), not while the agent talks
    short = [0.9] * 2 + [0.0] * 8
    assert run(short)[0][0] == (0.2, SpeechStarted(at_s=0.0))
    assert run(short, floor=True)[0] == []
    # 300 ms: an interruption, confirmed after the 3rd window
    longer = [0.9] * 3 + [0.0] * 8
    assert run(longer, floor=True)[0][0] == (0.3, SpeechStarted(at_s=0.0))


def test_floor_off_behaves_as_before():
    probs = [0.9] * 4 + [0.0] * 8
    assert run(probs, floor=False)[0] == run(probs)[0]


def test_barge_in_bar_cannot_be_below_normal_bar():
    with pytest.raises(ValueError):
        TurnConfig(min_speech_s=0.3, barge_in_min_speech_s=0.2)


# --- D-013: speech resumed after SilenceHeld ---

def test_short_pause_before_silence_held_is_not_resumed():
    # 0.1 s quiet: no SilenceHeld was sent, so nothing to take back
    probs = [0.9] * 3 + [0.0] * 1 + [0.9] * 2 + [0.0] * 8
    kinds = [type(e).__name__ for _, e in run(probs, config=TurnConfig())[0]]
    assert "SpeechResumed" not in kinds


# --- D-054: the words choose the pause's silence wait ---

def feed_all(detector, probs, start=1):
    """Feed windows numbered from `start`; return (window_end_s, event) pairs."""
    out = []
    for i, p in enumerate(probs, start=start):
        if event := detector.feed(p, round(i * W, 3), W):
            out.append((round(i * W, 3), event))
    return out


def test_a_shorter_wait_for_this_pause_ends_the_turn_sooner():
    d = TurnDetector(NO_EARLY)
    feed_all(d, [0.9] * 5 + [0.0])          # speech to 0.5, quiet since 0.5
    d.set_pause_wait(0.3)
    [(at, ended)] = feed_all(d, [0.0] * 5, start=7)
    assert at == 0.8 and isinstance(ended, TurnEnded)
    assert ended.speech_end_s == 0.5 and round(ended.wait_s, 6) == 0.3


def test_a_longer_wait_keeps_a_long_pause_in_the_same_turn():
    # 0.6 s pause: the usual 0.5 s wait would end the turn; 0.9 s does not.
    d = TurnDetector(NO_EARLY)
    feed_all(d, [0.9] * 5 + [0.0])
    d.set_pause_wait(0.9)
    assert feed_all(d, [0.0] * 5 + [0.9] * 3, start=7) == []
    assert d.state is State.SPEAKING


def test_a_wait_already_passed_ends_the_turn_at_the_next_quiet_window():
    d = TurnDetector(NO_EARLY)
    feed_all(d, [0.9] * 5 + [0.0] * 4)      # quiet for 0.4 s already
    d.set_pause_wait(0.3)
    [(at, ended)] = feed_all(d, [0.0], start=10)
    assert at == 1.0 and isinstance(ended, TurnEnded)


def test_the_wait_is_cleared_when_speech_resumes():
    d = TurnDetector(NO_EARLY)
    feed_all(d, [0.9] * 5 + [0.0])
    d.set_pause_wait(0.9)
    feed_all(d, [0.9] * 3, start=7)          # speaks again: those words weren't the last
    events = feed_all(d, [0.0] * 6, start=10)
    assert [(at, type(e)) for at, e in events] == [(1.4, TurnEnded)]   # 0.9 quiet start + the usual 0.5
    assert round(events[0][1].wait_s, 6) == 0.5


def test_the_wait_is_cleared_for_a_new_turn():
    d = TurnDetector(NO_EARLY)
    feed_all(d, [0.9] * 5 + [0.0])
    d.set_pause_wait(0.2)
    feed_all(d, [0.0] * 2, start=7)          # turn 1 ends on the short wait
    events = feed_all(d, [0.9] * 5 + [0.0] * 6, start=9)
    assert round(events[-1][1].wait_s, 6) == 0.5


def test_the_wait_is_ignored_unless_mid_pause():
    d = TurnDetector(NO_EARLY)
    feed_all(d, [0.9] * 5)
    d.set_pause_wait(0.1)                    # still speaking: nothing to shorten
    events = feed_all(d, [0.0] * 6, start=6)
    assert round(events[-1][1].wait_s, 6) == 0.5


def test_a_wait_must_be_positive():
    with pytest.raises(ValueError):
        TurnDetector(NO_EARLY).set_pause_wait(0)


def test_the_early_text_request_still_comes_before_a_short_wait():
    d = TurnDetector(TurnConfig(early_s=0.1))
    feed_all(d, [0.9] * 5)
    [(_, held)] = feed_all(d, [0.0, 0.0], start=6)   # quiet 0.5-0.7: held at 0.1 s
    assert isinstance(held, SilenceHeld)
    d.set_pause_wait(0.3)
    [(at, ended)] = feed_all(d, [0.0] * 2, start=8)
    assert at == 0.8 and isinstance(ended, TurnEnded)


@pytest.mark.parametrize("text, sound", [
    ("Wednesday works.", "done"), ("Is ten free?", "done"), ("Yes!", "done"),
    ("What's it for?", "done"),               # a question mark beats a connecting word
    ("Can you fit me in?", "done"),
    ("For Thursday and", "more"), ("For Thursday, and.", "more"), ("Yes, at", "more"),
    ("Um.", "more"), ("Uh?", "more"),         # a filler is never finished
    ("I'd like to book for", "more"), ("Well,", "more"), ("Tuesday -", "more"),
    ("Tuesday \u2014", "more"), ("Nine...", "more"), ("Nine\u2026", "more"),
    ("Hello", None), ("", None), ("   ", None),
])
def test_what_the_words_sound_like(text, sound):
    from clinic_voice.turn import words_sound
    assert words_sound(text) == sound
