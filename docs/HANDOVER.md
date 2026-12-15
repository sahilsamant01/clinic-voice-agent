# HANDOVER

Read this first, with BUILD_PROMPT.md and CONSTRAINTS.md. Updated 2026-12-14
(booking: B1 calendar committed; B2 built but NOT committed and not yet measured).

## Where it stands
A browser voice loop built by hand, no managed voice platform. The caller
speaks; the speech is transcribed live; a turn is detected; the LLM writes a
reply (often before the turn is over, on a hidden start); it is spoken
sentence by sentence; the caller can interrupt. Latency is logged on every
turn. **No booking is made yet**: the agent only talks about appointments and
never claims to book. A calendar exists (B1, D-020) and, uncommitted, each
reply now carries the booking details as enforced JSON that code checks in
shadow mode (B2, D-021): nothing the caller hears changes yet.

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
(D-022, built 2026-12-15, uncommitted with B2: on a Groq rate limit the
agent says "a little slow" (wait <= 60 s) or says goodbye and ends the call
(wait > 60 s, or 3 in a row); the runner warns when a run was rate-limited.)
0. B2 status (2026-12-15): JSON replies work. Full run with plain history:
   8/29 rejected by Groq's JSON check. With JSON history (now in code):
   28/28 valid, but the model copies `"date": null` and drops days (probe:
   "Monday" blank 2/2 vs right 2/2 with a plain greeting). Next: probe
   history that shows the format WITHOUT nulls: built as
   LLM_HISTORY_FORMAT=known (uncommitted; default still "json"). Probe:
   `uv run python scripts/eval/history_probe.py` (15 requests, ~2 min,
   compares plain/json/known on validity and dates), then set the winner
   as default and do one full run. Fallback: plain history
   + the json_validate_failed retry (right details, ~0.5 s on ~1 in 4 turns).
   Latency with JSON: p50 ~1114 ms, p95 ~1405 ms.
1. (Superseded by 0.) After the Groq daily reset: one full scripted run (`uv run python
   scripts/run_eval.py`, ~9 cents of Deepgram). Look at: booking details
   accuracy, replies ok/missing/invalid, turn latency (was p50 ~990 ms before
   B2), and that the pause-filter fix holds (TTS first byte -> page ~0 ms).
   If good, commit B2 (+ the D-018 opening-silence fix).
   The first B2 design (a hidden `<facts>` line) failed: 4/29 replies wrote it.
2. B3: tell the model what code knows / still needs; drop "can't see calendar".
3. B4: read-back and the booking write, in code (THREAT T-002).
4. B5: booking completion rate on the scripted set.
5. Live checks of items 3 and 4 above (~2 cents).

## Cost so far
Deepgram: about $1-2 of the $200 free credit. Groq: free tier.
Note: `.env` was once in iCloud-synced Desktop; consider rotating both keys.
