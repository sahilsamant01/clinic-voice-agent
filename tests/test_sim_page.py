import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/eval"))

from sim_page import SimPage  # noqa: E402

ONE_S = 32000  # bytes of audio in one second


def test_started_once_then_ended_after_audio_plus_drain():
    page = SimPage()
    page.audio_start(3)
    assert page.audio(ONE_S, now=10.0) == [{"type": "playback_started", "turn": 3}]
    assert page.audio(ONE_S, now=10.1) == []           # still the same reply
    assert page.tick(11.9) == []                         # 2 s of audio not over yet
    assert page.tick(12.1) == []                         # over, but 200 ms dry not reached
    assert page.tick(12.2) == [{"type": "playback_ended", "turn": 3}]
    assert page.tick(12.5) == []                         # only once


def test_audio_arriving_after_a_dry_spell_plays_from_then():
    page = SimPage()
    page.audio_start(1)
    page.audio(ONE_S // 2, now=0.0)        # plays 0.0 - 0.5
    page.audio(ONE_S // 2, now=0.6)        # arrives late: plays 0.6 - 1.1
    assert page.tick(1.25) == []
    assert page.tick(1.3)[0]["type"] == "playback_ended"


def test_stop_reports_what_was_heard():
    page = SimPage()
    page.audio_start(2)
    page.audio(ONE_S * 3, now=5.0)
    assert page.played_ms(5.8) == 800
    assert page.stop(5.8) == [{"type": "playback_stopped", "turn": 2, "played_ms": 800}]
    assert page.tick(9.0) == []                          # stopped: no 'ended' later


def test_nothing_played_before_audio_arrives():
    page = SimPage()
    page.audio_start(4)
    assert page.played_ms(1.0) == 0
    assert page.stop(1.0)[0]["played_ms"] == 0
