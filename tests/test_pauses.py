import struct

import pytest

from clinic_voice.pauses import PauseCapper

RATE = 16000
WIN = 640  # bytes in 20 ms


def loud(ms):
    n = RATE * ms // 1000
    return struct.pack(f"<{n}h", *([3000, -3000] * (n // 2)))


def quiet(ms):
    return b"\x00\x00" * (RATE * ms // 1000)


def ms(pcm):
    return len(pcm) / 2 / RATE * 1000


def capper(**kw):
    kw = {"max_pause_ms": 250, "max_lead_ms": 60} | kw
    c = PauseCapper(RATE, **kw)
    c.start_reply()
    return c


def run(c, *pieces):
    out = b"".join(c.feed(p) for p in pieces)
    return out + c.end()


def test_long_pause_inside_a_reply_is_cut_to_the_cap():
    c = capper()
    out = run(c, loud(200) + quiet(700) + loud(200))
    assert ms(out) == pytest.approx(200 + 250 + 200)
    assert c.trimmed_ms == pytest.approx(450)


def test_short_pause_is_left_alone():
    c = capper()
    audio = loud(200) + quiet(200) + loud(200)
    assert run(c, audio) == audio
    assert c.trimmed_ms == 0


def test_cut_keeps_both_edges_of_the_pause():
    c = capper()
    edge = b"\x05\x00" * 160              # 10 ms of near-silence right after speech
    audio = loud(100) + edge + quiet(690) + loud(100)
    out = run(c, audio)
    assert out.startswith(loud(100) + edge)    # head of the pause kept
    assert out.endswith(quiet(100) + loud(100))  # tail of the pause kept


def test_opening_silence_is_cut_to_the_lead_cap():
    c = capper()
    out = run(c, quiet(280) + loud(200))
    assert out == quiet(60) + loud(200)
    assert c.lead_trimmed_ms == pytest.approx(220)


def test_pause_split_across_pieces_is_still_cut():
    c = capper()
    pieces = [loud(100) + quiet(30), quiet(333), quiet(337) + loud(100)]
    out = run(c, *pieces)
    assert ms(out) == pytest.approx(100 + 250 + 100)


def test_odd_sized_pieces_lose_no_speech():
    c = capper()
    audio = loud(500)
    cuts = [0, 7 * 2, 333 * 2, 640 * 2 + 2, len(audio)]
    out = run(c, *[audio[a:b] for a, b in zip(cuts, cuts[1:])])
    assert out == audio


def test_speech_is_not_held_back():
    c = capper()
    c.feed(quiet(100))
    out = c.feed(loud(40))
    assert out.endswith(loud(40))         # sent as soon as it arrives


def test_pause_across_a_sentence_end_counts_as_one_pause():
    c = capper()
    # 410 ms: the sentence ends part-way through a 20 ms window
    out = c.feed(loud(100) + quiet(410)) + c.end() + c.feed(quiet(290) + loud(100)) + c.end()
    # A 20 ms window that is half silence, half speech counts as speech,
    # so up to one window of extra silence can stay.
    assert ms(out) == pytest.approx(100 + 250 + 100, abs=20)


def test_new_reply_drops_held_silence_and_restarts_the_lead():
    c = capper()
    c.feed(loud(100) + quiet(500))
    c.start_reply()
    out = run(c, quiet(200) + loud(100))
    assert out == quiet(60) + loud(100)


def test_new_reply_starting_with_speech_carries_no_old_silence():
    c = capper()
    c.feed(loud(100) + quiet(500) + loud(5)[:10])   # held silence and a part-window
    c.start_reply()
    assert run(c, loud(100)) == loud(100)


def test_faint_hiss_counts_as_silence_but_soft_speech_does_not():
    hiss = struct.pack("<4h", 120, -120, 90, -90) * (RATE * 700 // 1000 // 4)
    c = capper()
    assert ms(run(c, loud(100) + hiss + loud(100))) == pytest.approx(450)
    soft = struct.pack("<2h", 600, -600) * (RATE * 700 // 1000 // 2)
    c = capper()
    audio = loud(100) + soft + loud(100)
    assert run(c, audio) == audio


def test_zero_turns_it_off():
    c = capper(max_pause_ms=0)
    audio = quiet(300) + loud(100) + quiet(900) + loud(100)
    assert run(c, audio) == audio
    assert c.summary() == {"trimmed_ms": 0, "lead_trimmed_ms": 0}


def test_opening_silence_within_the_cap_goes_out_at_once():
    # Held silence delayed the first byte to the page by ~250 ms (B2 run):
    # opening silence we keep must not wait for the speech after it.
    c = capper(max_lead_ms=400)
    assert c.feed(quiet(100)) == quiet(100)
    assert c.feed(quiet(200) + loud(40)) == quiet(200) + loud(40)
    assert c.lead_trimmed_ms == 0


def test_opening_silence_beyond_the_cap_is_dropped_as_it_comes():
    c = capper(max_lead_ms=60)
    assert c.feed(quiet(100)) == quiet(60)
    assert c.feed(quiet(200)) == b""
    assert c.lead_trimmed_ms == pytest.approx(240)


def test_each_reply_gets_its_own_opening_allowance():
    c = capper(max_lead_ms=60)
    run(c, quiet(60) + loud(100))
    c.start_reply()
    assert run(c, quiet(60) + loud(100)) == quiet(60) + loud(100)
