import json

import pytest

from clinic_voice.latency import Event, LatencyLog
from clinic_voice.latency_report import load, percentile, report


class FakeClock:
    """Returns whatever time we set, so results are exact."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def write_turn(log, clock, session, turn, start, offsets_ms):
    """Mark SPEECH_END at `start`, then each event at start + offset."""
    clock.now = start
    log.mark(session, turn, Event.SPEECH_END)
    for event, ms in offsets_ms.items():
        clock.now = start + ms / 1000
        log.mark(session, turn, event)


def test_mark_writes_one_json_line_per_event(tmp_path):
    clock = FakeClock()
    path = tmp_path / "lat.jsonl"
    log = LatencyLog(path, clock=clock)
    clock.now = 12.5
    log.mark("s1", 1, Event.SPEECH_END)
    clock.now = 12.75
    log.mark("s1", 1, "stt_final")  # plain string is accepted if valid

    # Read BEFORE close: proves each line is on disk immediately,
    # which is what keeps events safe if the server crashes.
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [
        {"session": "s1", "turn": 1, "event": "speech_end", "t": 12.5},
        {"session": "s1", "turn": 1, "event": "stt_final", "t": 12.75},
    ]
    log.close()


def test_typo_in_event_name_is_rejected(tmp_path):
    log = LatencyLog(tmp_path / "lat.jsonl")
    with pytest.raises(ValueError):
        log.mark("s1", 1, "stt_finl")
    log.close()


def test_log_appends_across_restarts(tmp_path):
    path = tmp_path / "lat.jsonl"
    for _ in range(2):
        log = LatencyLog(path)
        log.mark("s1", 1, Event.SPEECH_END)
        log.close()
    assert len(path.read_text().splitlines()) == 2


@pytest.mark.parametrize(
    ("p", "expected"),
    [(50, 50), (95, 95), (100, 100), (1, 1)],
)
def test_percentile_nearest_rank_on_1_to_100(p, expected):
    assert percentile(list(range(1, 101)), p) == expected


def test_percentile_is_always_a_real_value():
    # 20 turns: p95 is rank ceil(19.0) = 19, the second-worst.
    values = [100.0] * 18 + [900.0, 3000.0]
    assert percentile(values, 95) == 900.0


def test_percentile_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        percentile([], 50)


def test_report_numbers_and_incomplete_turns(tmp_path):
    clock = FakeClock()
    path = tmp_path / "lat.jsonl"
    log = LatencyLog(path, clock=clock)
    # Three complete turns: 600, 800, 1500 ms total.
    for turn, total in enumerate([600, 800, 1500], start=1):
        write_turn(log, clock, "s1", turn, start=turn * 10.0, offsets_ms={
            Event.STT_FINAL: 300,
            Event.PLAYBACK_STARTED: total,
        })
    # One interrupted turn: no playback_started.
    write_turn(log, clock, "s1", 4, start=50.0, offsets_ms={Event.STT_FINAL: 300})
    log.close()
    with path.open("a") as f:
        f.write('{"session": "s1", "turn": 5, "ev')  # half-written line after a crash

    loaded = load(path)
    text = report(loaded)
    print(text)  # visible with pytest -s

    assert "3 complete, 1 incomplete, 1 unreadable lines" in text
    assert "turn latency p95 = 1500 ms, target < 1200 ms: FAIL" in text
    stt_row = next(line for line in text.splitlines() if line.startswith("stt_final"))
    # Stage rows include the interrupted turn 4: it still measured STT.
    assert stt_row.split() == ["stt_final", "4", "300", "300", "300"]


def test_report_passes_when_fast(tmp_path):
    clock = FakeClock()
    path = tmp_path / "lat.jsonl"
    log = LatencyLog(path, clock=clock)
    for turn in range(1, 21):
        write_turn(log, clock, "s1", turn, start=turn * 10.0,
                   offsets_ms={Event.PLAYBACK_STARTED: 900})
    log.close()
    assert "target < 1200 ms: PASS" in report(load(path))


def test_same_turn_number_in_two_sessions_is_two_turns(tmp_path):
    clock = FakeClock()
    path = tmp_path / "lat.jsonl"
    log = LatencyLog(path, clock=clock)
    write_turn(log, clock, "a", 1, start=1.0, offsets_ms={Event.PLAYBACK_STARTED: 500})
    write_turn(log, clock, "b", 1, start=1.0, offsets_ms={Event.PLAYBACK_STARTED: 700})
    log.close()
    assert "2 complete" in report(load(path))


def test_report_shows_stages_before_any_turn_is_complete(tmp_path):
    clock = FakeClock()
    path = tmp_path / "lat.jsonl"
    log = LatencyLog(path, clock=clock)
    for turn in (1, 2):
        write_turn(log, clock, "s1", turn, start=turn * 10.0,
                   offsets_ms={Event.TURN_END: 510, Event.STT_FINAL: 600 + turn * 100})
    log.close()
    text = report(load(path))
    print(text)
    assert "0 complete, 2 incomplete" in text
    turn_end = next(l for l in text.splitlines() if l.startswith("turn_end"))
    assert turn_end.split() == ["turn_end", "2", "510", "510", "510"]
    assert "no complete turns yet" in text


def test_report_has_barge_in_section(tmp_path):
    clock = FakeClock()
    path = tmp_path / "lat.jsonl"
    log = LatencyLog(path, clock=clock)
    for turn, stop_ms in enumerate([200, 250, 280, 400], start=1):
        clock.now = turn * 10.0
        log.mark("s1", turn, Event.BARGE_IN_SPEECH)
        clock.now = turn * 10.0 + stop_ms / 1000
        log.mark("s1", turn, Event.AGENT_STOPPED)
    log.close()
    text = report(load(path))
    assert "barge-in: n=4 p50=250 ms, p95 = 400 ms, target < 300 ms: FAIL" in text
    assert "barge_in_speech" not in text and "agent_stopped" not in text  # not turn stages


def test_report_splits_duck_and_full_stop_with_the_echo_guard(tmp_path):
    clock = FakeClock()
    path = tmp_path / "lat.jsonl"
    log = LatencyLog(path, clock=clock)
    # turns 1-3: ducked; 1 and 2 then really stopped, 3 was echo (no stop)
    for turn, duck_ms, stop_ms in [(1, 250, 600), (2, 270, 700), (3, 260, None)]:
        clock.now = turn * 10.0
        log.mark("s1", turn, Event.BARGE_IN_SPEECH)
        clock.now = turn * 10.0 + duck_ms / 1000
        log.mark("s1", turn, Event.AGENT_DUCKED)
        if stop_ms:
            clock.now = turn * 10.0 + stop_ms / 1000
            log.mark("s1", turn, Event.AGENT_STOPPED)
    log.close()
    text = report(load(path))
    assert "barge-in, agent backs off (duck): n=3 p50=260 ms, p95 = 270 ms, target < 300 ms: PASS" in text
    assert "barge-in, full stop after real words: n=2 p50=600 ms, p95 = 700 ms" in text
    assert "agent_ducked" not in text
