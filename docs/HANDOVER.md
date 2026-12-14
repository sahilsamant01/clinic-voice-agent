# HANDOVER

Read this first, with BUILD_PROMPT.md and CONSTRAINTS.md. Updated 2026-12-14
(end of week 1).

## Where it stands
Week 1 goal done: a browser voice loop built by hand, no managed voice
platform. The caller speaks; the speech is transcribed live; a turn is
detected; the LLM writes a reply; it is spoken sentence by sentence; the
caller can interrupt. Latency is logged on every turn. **No booking logic
yet**: the agent only talks about appointments and never claims to book.

Pipeline, one call = one WebSocket (`/ws/audio`):

    mic (AudioWorklet, 16 kHz, 20 ms frames)
      -> Silero VAD (turn.py: start/end of speech, 500 ms silence = turn over)
      -> Deepgram Nova-3 streaming STT (Finalize sent early, at 200 ms quiet)
      -> Groq qwen3.8-27b, streamed (last 10 turns of history)
      -> first sentence -> Deepgram Aura-2 TTS -> page playback worklet
      -> caller speaks over the agent for 250 ms -> barge-in: stop all, note what was heard

## How to run
```
uv sync
uv run uvicorn clinic_voice.app:app --port 8000          # open http://localhost:8000
uv run pytest -q                                          # 140 tests, no network
uv run python -m clinic_voice.latency_report logs/<file>.jsonl
uv run python scripts/eval/make_audio.py                 # once: caller audio (free)
uv run python scripts/run_eval.py                        # scripted run, ~9 cents
```
Keys: `.env` holds DEEPGRAM_API_KEY and GROQ_API_KEY. Never commit it.

## Numbers (measured)
Scripted baseline (D-012, 6 calls / 30 lines, best case):
turn latency p50 1123 / **p95 1736 ms (FAIL)**, n=28; barge-in stop p95 264 ms (PASS, n=5).
Per stage p50 after speech end: turn_end 521, stt_final 548, llm_first_token 735,
tts_first_byte 1122. The p95 tail is Groq: time to first token is usually
130-190 ms but hit 300-550 ms on 6 of 29 turns and 1022 ms once (free tier).
Log: logs/eval-20261214T111226.jsonl (local).

Live calls (step 7, real voice, headphones and speakers): turn latency
p95 1350 ms (FAIL vs 1.2 s); barge-in stop p95 264 ms (PASS vs 300 ms).

Where the time goes (live p50): silence wait ~520 ms, STT final +~40 ms,
LLM first token +~150 ms, TTS first byte +~350 ms, page +~20 ms.
The silence wait and TTS are the two big pieces.

## Decisions to know (docs/DECISIONS.md)
- D-003/7/8: own VAD decides turns; ask Deepgram for the final text early.
- D-009: Groq, own SSE client, no retry, fixed apology on failure.
- D-010: Aura-2 over WebSocket, first sentence spoken as soon as complete,
  at most 2 Flushes per reply; stale audio after Clear is dropped.
- D-011: barge-in. History keeps the FULL reply plus a note of what was
  heard (fragments made the model answer in fragments: 8/10 vs 0/10).
- D-012: scripted run with `say` voices and a simulated page.

## Open problems (watch items)
1. Turn latency p95 over 1.2 s live. Planned fix: speculative start (begin
   the LLM at the 200 ms early-finalize point, throw it away if the caller
   keeps talking). Measure with the scripted run before/after.
2. A pause longer than 500 ms splits a sentence into two turns. Trade-off
   with latency; tune with the scripted run.
3. Echo on speakers caused one false stop. Headphones are the supported
   setup for now.
4. STT mishears names ("Sharia"). Revisit with Nova-3 keyterms when booking
   has names and dates.
5. The greeting's first word may be clipped on some devices (unconfirmed;
   possible fix: ~150 ms of leading silence).

## Next (week 2)
1. Speculative start, measured with run_eval (one change).
2. Booking: a calendar, availability check, confirmation, write the booking.
   Enforce in code, not the prompt (THREAT T-002).
3. Booking completion rate on a scripted eval set (extend calls.json with
   expected outcomes).

## Cost so far
Deepgram: well under $1 of the $200 free credit. Groq: free tier.
Note: `.env` was once in iCloud-synced Desktop; consider rotating both keys.
