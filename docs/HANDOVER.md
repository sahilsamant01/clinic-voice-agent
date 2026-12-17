# HANDOVER

Read this first, with BUILD_PROMPT.md and CONSTRAINTS.md. Updated 2026-12-17
(booking: B1 calendar, B2 booking details (shadow mode), D-022 rate limits and D-023 day words committed).

## Where it stands
A browser voice loop built by hand, no managed voice platform. The caller
speaks; the speech is transcribed live; a turn is detected; the LLM writes a
reply (often before the turn is over, on a hidden start); it is spoken
sentence by sentence; the caller can interrupt. Latency is logged on every
turn. **No booking is made yet**: the agent only talks about appointments and
never claims to book. A calendar exists (B1, D-020), and each reply carries
the booking details as enforced JSON that code checks in shadow mode (B2,
D-021): nothing the caller hears changes yet. A JSON reply Groq rejects is
asked again as plain text. On a Groq rate limit the agent says it is slow,
or says goodbye and ends the call (D-022).

Pipeline, one call = one WebSocket (`/ws/audio`):

    mic (AudioWorklet, 16 kHz, 20 ms frames)
      -> Silero VAD (turn.py: start/end of speech, 500 ms silence = turn over)
      -> Deepgram Nova-3 streaming STT (Finalize sent early, at 100 ms quiet)
      -> hidden reply starts on final text during the pause (D-015)
      -> Groq qwen3.8-27b, streamed (last 10 turns); empty reply retried once
      -> first sentence -> Deepgram Aura-2 TTS -> pause cap (250 ms) -> page
      -> speech over the agent: duck to 20%, stop only for real words (D-019)

The greeting waits for 1 s of caller audio first (Bluetooth headsets, D-016).

## How to run
```
uv sync
uv run uvicorn clinic_voice.app:app --port 8000          # open http://localhost:8000
uv run pytest -q                                          # 181 tests, no network
uv run python -m clinic_voice.latency_report logs/<file>.jsonl
uv run python scripts/eval/make_audio.py                 # once: caller audio (free)
uv run python scripts/run_eval.py [call names]           # scripted run, ~9 cents for all 6
```
Keys: `.env` holds DEEPGRAM_API_KEY and GROQ_API_KEY. Never commit it.
Tests that wait for a reply hang instead of failing when broken: run them
under `perl -e 'alarm 120; exec @ARGV' uv run pytest -q`.

## Numbers (measured)
Scripted runs after D-014/D-015 (no STT timeouts): turn latency p50 ~990 ms,
**p95 1499-1572 ms (FAIL vs 1.2 s)**; with STT timeouts p95 reaches ~2.0 s.
Barge-in stop p95 ~264 ms (PASS). Week 1 baseline was p50 1123 / p95 1736.

Live (headphones, today): p50 990 / p95 1551 ms. The p95 tail is now
mostly Deepgram: finals sometimes arrive 1.5-5 s late (lag spikes), and a
turn then waits the full 1000 ms finalize timeout.

Where the time goes (p50): silence wait ~520 ms, hidden reply hides most of
the LLM, TTS first byte ~350 ms after the first sentence.

With B2's JSON replies (scripted, 2026-12-16/17): p50 1037-1094 ms, p95
1436-1693 ms. A JSON reply arrives in one piece, so speech can't start on
its first sentence while the rest is written (~50-100 ms at p50).

## Decisions to know (docs/DECISIONS.md)
- D-003/7/8/14: own VAD decides turns; ask Deepgram for final text at 100 ms.
- D-009: Groq, own SSE client. D-017: empty reply -> ask once more.
- D-010: Aura-2 over WebSocket, sentence by sentence.
- D-011: barge-in keeps the FULL reply plus a note of what was heard.
- D-012: scripted run with `say` voices and a simulated page.
- D-013 (no-go) / D-015: hidden reply on final text, adopted 49/49.
- D-016: greet after 1 s of mic audio.
- D-018: Aura's 300-700 ms pauses capped at 250 ms; its opening silence is
  KEPT (trimming it made playback run dry: 2 of 6 replies).
- D-019: echo guard (duck, then decide). Never seen trigger live yet.

## Open problems (watch items)
1. Turn latency p95 ~1.5 s, over 1.2 s. Biggest fixed pieces: the 500 ms
   silence wait and ~350 ms TTS first byte.
2. Deepgram lag spikes cause 1 s finalize timeouts (diagnostic line logs
   speech_end / finals_cover / audio_sent / finals_since_turn_end).
   One live timeout had finals that stopped 0.3 s short of speech_end
   (tolerance is 0.05 s): worth a look.
3. Echo guard (D-019) not yet seen working live: test on speakers, volume
   up, staying quiet through a reply; expect "ducked" lines in the log.
   Risk: a short real reply made of the agent's own words counts as echo.
4. Greeting at 1 s wait not yet confirmed on Bluetooth headphones.
5. A pause longer than 500 ms splits a sentence into two turns.
6. STT mishears names ("Sam Nguyen" -> "Sam Gooyan", "Priya Shah" -> "Priyasha").
   The agent forgot to ask for a name after the caller changed topic:
   booking state must live in code (B3/B4).
7. Groq free tier for qwen has two daily caps: **200K tokens a day** (rolling
   24 h; shown only in the 429 body, not the headers) and 100 requests a day.
   Each turn sends ~800-900 tokens; a full scripted run uses ~30 requests /
   ~27K tokens. Check with ONE full-size request before a run. On 2026-12-14
   the token cap ran out: the B2 JSON runs (6 calls, then 2) were almost all
   429 fallbacks, so their numbers are meaningless.
8. JSON replies come from Groq in one piece (no streaming inside a reply).
   Probe says similar speed for short replies; the B2 run must confirm.

## Next
1. (Done 2026-12-17, D-023: code fills a day the model left blank from the
   caller's own clear day word; day 6/6 in the last run.)
2. B3, rest (D-024): BUILT 2026-12-17, NOT COMMITTED (uncommitted files:
   notes.py, test_notes.py, session/config/prompts, run_eval.py, score.py,
   tests, DECISIONS D-024, THREAT T-002 note). Each request ends with code's
   "clinic system note": known, still needed, free times; never the name.
   325 tests pass, 15 breakages caught. Waiting on ONE full scripted run
   (Groq was at 14 requests left; resets ~2026-12-18 10:00 IST). First
   check the allowance with one full-size request. Look for: 0 replies
   flagged booked/confirmed; every offered time free in the calendar (the
   runner now prints each agent reply; book-simple's Thursday 10:00 is a
   seeded taken slot); details still ~day 6/6; latency no worse (~100 more
   input tokens a turn). Then commit, or fix what the run shows.
3. B4: read-back and the booking write, in code (THREAT T-002).
4. B5: booking completion rate on the scripted set.
5. Live checks of items 3 and 4 above (~2 cents).

## Cost so far
Deepgram: about $1-2 of the $200 free credit. Groq: free tier.
Note: `.env` was once in iCloud-synced Desktop; consider rotating both keys.
