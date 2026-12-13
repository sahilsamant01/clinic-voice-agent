# ARCHITECTURE

Status: draft for week 1. Boxes marked (planned) do not exist yet.

```
 Browser (Chrome)                         FastAPI server (Python, asyncio)
 ┌──────────────────────┐   WebSocket    ┌──────────────────────────────────────┐
 │ mic → AudioWorklet   │  binary PCM    │  Session (one per WebSocket)         │
 │  48k → 16k int16 ────┼──────────────► │   ├─ VAD (Silero)        (planned)   │
 │                      │                │   ├─ STT client ──► Deepgram (planned)│
 │ playback AudioWorklet│  binary PCM    │   ├─ TurnStateMachine     (planned)  │
 │  ring buffer ◄───────┼─────────────── │   ├─ LLM client ──► Groq  (planned)  │
 │                      │  JSON control  │   ├─ TTS client ──► Deepgram Aura    │
 │ transcript / state UI│ ◄────────────► │   └─ LatencyLog → latency.jsonl      │
 └──────────────────────┘                └──────────────────────────────────────┘
```

## Components

| Component | Responsibility | Exists |
|---|---|---|
| `clinic_voice.config` | Load and validate settings from `.env` | step 0 |
| `clinic_voice.app` | FastAPI app, `/health`, later the audio WebSocket | step 0 |
| Capture worklet | Mic to 16 kHz int16 frames | step 1 |
| LatencyLog | Timestamped per-turn events, JSONL | step 2 |
| STT client | Stream frames to Deepgram, emit interim/final text | step 3 |
| VAD + TurnStateMachine | Decide speech start/end and whose turn it is | step 4 |
| LLM client | Stream Groq reply, split into sentences | step 5 |
| TTS client + playback worklet | Sentence to audio, play, flush on barge-in | step 6 |
| Barge-in | Cancel LLM/TTS, flush playback, truncate history | step 7 |

## Boundaries

- One WebSocket = one call session. All per-call state lives in the session
  object, never in module globals, so two callers cannot see each other.
- External services (Deepgram, Groq) are reached only from the server.
  The browser never sees an API key.
- Every component is an asyncio task owned by the session; ending the
  session cancels them all.
