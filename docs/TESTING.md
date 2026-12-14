# TESTING

## Unit and integration tests (no network, ~4 s)
`uv run pytest -q`. Real Deepgram, Groq and Aura are replaced by fakes
(tests/test_audio_ws.py: FakeStt, FakeVad, FakeLlm, FakeTts) so tests are
fast, free and exact. Each behaviour change was also checked by breaking
it on purpose and confirming a test fails (recorded in DECISIONS.md).
Known weakness: when a reply never arrives, the WebSocket tests hang
instead of failing (the test client cannot time out a receive); run
them under a time limit.

## Scripted latency run (real services, ~9 cents, ~5 min) — D-012
1. `uv run python scripts/eval/make_audio.py` makes the caller audio from
   `scripts/eval/calls.json` with macOS `say` (free; WAVs are git-ignored).
2. `uv run python scripts/run_eval.py [call names]` starts a server on
   port 8001, plays the calls in real time, acts as the page, and prints
   what was heard per line plus the latency report.
Logs: `logs/eval-<time>.jsonl` (latency) and `.server.log` (lengths only).

Best case by design: `say` is clean speech, and the simulated page skips
the ~20 ms the real playback worklet buffers. Compare runs with each
other, not with live calls. Use 2 runs before calling a change a win.

## Live check
Open http://localhost:8000 with headphones; talk, then talk over it.
