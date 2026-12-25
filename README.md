# Clinic Voice Agent

An inbound phone-style voice agent that books appointments for a small
clinic. You talk to it in the browser; it listens, answers in a voice, lets
you interrupt, and books a real slot in a calendar once you confirm the
details.

**No managed voice platform.** No Vapi, Retell, Bland, ElevenLabs Agents or
Pipecat Cloud. The orchestration is built here: audio streaming, voice
activity detection, turn-taking, barge-in, partial transcripts, the
conversation state and the booking logic. Only the speech-to-text,
text-to-speech and language model are external APIs.

## How a call works

```
Browser                                  FastAPI server (one session per call)
mic -> AudioWorklet (16 kHz PCM) ──WS──> Silero VAD: is someone speaking?
                                         Deepgram Nova-3: streaming transcript
                                         turn logic: has the caller finished?
                                         Groq LLM: the reply, as strict JSON
                                           {answer, name, date, time, readback}
                                         code: checks the calendar, reads back,
                                           books in SQLite
speaker <- playback worklet <────WS──── Deepgram Aura-2: reply spoken sentence
                                           by sentence; cut off on barge-in
```

- **Turn-taking.** Our own VAD decides when the caller has stopped, then
  asks Deepgram to finalize the transcript at once instead of waiting.
- **Speculative start.** A reply starts in the background while the caller's
  final words are still being confirmed, so most of the model's time is
  hidden.
- **Barge-in.** If the caller talks over the agent, playback ducks within
  ~260 ms and stops once real words are heard; the unheard part of the reply
  is dropped from the history.
- **The model proposes, code decides.** The model extracts the details; a
  note from code each turn tells it what is known, what is still needed and
  which times are really free. Code reads the booking back ("Just to check:
  Alex Taylor, Thursday 24 December at 10 am. Shall I book that?") and books
  only on a clear yes. The model is never allowed to say something is booked.
- **Safe refusals.** Cancelling or moving a booking needs caller identity
  (telephony), so the agent says the clinic team will call back, and code
  stops booking for the rest of that call.

## Measured results

From scripted calls: macOS voices played into the real pipeline in real time
(`scripts/run_eval.py`), on the free tiers.

| What | Result |
|---|---|
| Bookings completed | **7 of 7** expected bookings over two clean full runs (21 and 25 December 2026) |
| Wrong bookings | **0** in both runs; one found earlier and fixed (see below) |
| Turn latency, end of speech to first audio | latest full run (25 Dec): p50 920 ms, **p95 1196 ms (target 1.2 s: met, by 4 ms)**; 21 Dec: p50 1053, p95 1369 ms |
| Barge-in, agent backs off | p95 ~263 ms (target 300 ms: met) |
| Cancel / move requests | call-back line heard 2 of 2 in each run, nothing booked |

**Honest caveats.** The scripted set is 7 calls (3-4 of them expected to
book, depending on the date), so these are small samples, not a rate to
generalise. The 21 December run came before D-034; a run between them
(23 December) booked 0 of 3, 0 wrong: the model offered the caller two
times instead of taking the one they said. That run led to D-034, where
code reads the caller's clear time and tells the model whether it is
free. The 25 December p95 passes by only 4 ms; its slow turns are Groq's
queue (D-033), now retried after 0.9 s (D-035, not yet triggered in a
run). Deepgram still mishears some names ("Priyasha" for Priya Shah); the
read-back says the name aloud, so the caller can say no before anything
is booked. One earlier scripted run made a wrong booking: a JSON failure
at the caller's "No, make it two thirty" left the old read-back open. It
is fixed and covered by tests (D-025 addendum in
[DECISIONS.md](docs/DECISIONS.md)).

## Run it

Needs Python 3.13, [uv](https://docs.astral.sh/uv/), Chrome, and free-tier
keys for [Deepgram](https://deepgram.com) and [Groq](https://groq.com).

```bash
cp .env.example .env    # then add DEEPGRAM_API_KEY and GROQ_API_KEY
uv sync
uv run uvicorn clinic_voice.app:app --port 8000
```

Open http://localhost:8000 and click to start a call. Headphones help: the
echo guard handles speakers, but headphones are cleaner.

```bash
uv run pytest -q                              # 552 tests, no network, no keys
uv run python scripts/eval/make_audio.py      # once: scripted caller audio (macOS say)
uv run python scripts/run_eval.py             # scripted run (uses Deepgram credit)
```

Calls are recorded to `recordings/` and bookings kept in `data/`, both on
your machine and git-ignored. Logs hold lengths, counts and codes, never
what anyone said.

## Stack

FastAPI and asyncio, Silero VAD (ONNX, bundled in `models/`), Deepgram
Nova-3 (speech-to-text) and Aura-2 (text-to-speech) on Deepgram's
Australian endpoint (D-031: ~60 ms faster to first audio, and call audio
stays in Australia), Groq
`qwen/qwen3.8-27b` with enforced-JSON replies, SQLite for the calendar.

The clinic is open Monday to Friday, 9 am to 5 pm (Sydney time), in
30-minute slots, bookable up to 14 days ahead.

## Read more

- [docs/DECISIONS.md](docs/DECISIONS.md): every non-trivial decision, with
  the measurement before and after (D-001 to D-035).
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/FLOW.md](docs/FLOW.md):
  how the pieces fit.
- [docs/TESTING.md](docs/TESTING.md): the tests and the scripted runs.
- [docs/THREAT.md](docs/THREAT.md), [docs/FAILURE.md](docs/FAILURE.md):
  what can go wrong and what the agent does then.
