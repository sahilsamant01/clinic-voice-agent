# DECISIONS

One entry per non-trivial decision, written before the change. Newest last.
Format: context, decision, alternatives rejected, consequences.

---

## D-001 Week 1 audio pipeline shape (2026-12-13)

**Context.** Week 1 goal: browser mic → STT → LLM → TTS → browser speaker,
with barge-in and per-turn latency from day one. No managed voice platform.

**Decision.**
- Transport: AudioWorklet captures mic, downsamples to 16 kHz 16-bit mono PCM,
  sends binary frames over one WebSocket to FastAPI.
- Voice activity: our own server-side VAD (Silero via onnxruntime) owns
  speech start/stop. Deepgram's `speech_final` is a hint for transcript
  completeness. A turn state machine (LISTENING / THINKING / SPEAKING) decides.
- LLM to TTS: stream Groq tokens, cut at sentence boundaries, send each
  sentence to TTS as soon as it completes.
- TTS: Deepgram Aura first, behind an interface so Kokoro can be benchmarked.
- Playback: AudioWorklet ring buffer in the browser so barge-in can flush it
  instantly.

**Rejected.** WebRTC via aiortc (complexity, discarded when Twilio arrives);
MediaRecorder Opus chunks (100–250 ms chunking delay, server-side decode);
Deepgram-only endpointing (outsources the turn decision we are meant to own);
whole-reply TTS (adds full generation time to latency); token-level TTS
(prosody glitches).

**Consequences.** Same WebSocket server shape works for Twilio Media Streams
later (8 kHz μ-law instead of 16 kHz PCM). No browser echo cancellation on
our own playback is guaranteed, so development uses headphones until tested.

---

## D-002 Project skeleton: Python version, layout, config (2026-12-13)

**Context.** Step 0 needs a runnable server before any audio work.

**Decision.**
- Python 3.13 managed by `uv` (already installed locally; the plan said 3.12,
  corrected because 3.13 is present and our planned deps support it).
- `src/` layout: package `clinic_voice` under `src/`. Tests import the
  installed package, not files that happen to sit next to them.
- Settings via `pydantic-settings`: reads `.env`, validates at startup, holds
  keys as `SecretStr` so they print as `**********` in logs and tracebacks.
- `/health` returns only `{"status": "ok"}`. It never reports which keys
  are set: health checks are often public, and config is attacker information.
- `.env.example` committed with empty values, documenting required keys.

**Rejected.**
- `python-dotenv` + `os.environ[...]`: no types, a missing key fails at the
  first API call mid-conversation instead of at boot.
- Flat layout (`app.py` at root): works until tests accidentally import the
  local file and pass while the installed package is broken.
- Poetry / pip-tools: `uv` is faster and already on the machine; lockfile
  gives reproducible installs for whoever clones the repo.

**Consequences.** Server refuses to start without both keys. That is
deliberate: a voice agent that boots and then fails on the first caller is
worse than one that does not boot.
