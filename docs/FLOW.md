# FLOW

Status: draft for week 1. Describes the target loop, not what exists yet.

## Turn states

```
            VAD speech_end + transcript final
 LISTENING ───────────────────────────────────► THINKING
     ▲                                              │ first TTS audio sent
     │ playback finished                            ▼
     └──────────────────────────────────────── SPEAKING
     ▲                                              │
     └─────── VAD speech_start ≥ ~250 ms ───────────┘   (barge-in, also from THINKING)
```

## One normal turn

1. Browser streams 16 kHz PCM frames continuously.
2. Server forwards frames to Deepgram and to the VAD.
3. VAD reports speech_start, then speech_end. Log `speech_end`.
4. Wait for Deepgram's final transcript for that span. Log `stt_final`.
5. Send conversation history + new user text to Groq, streaming. Log `llm_first_token`.
6. When a sentence completes, send it to TTS. Log `first_sentence`.
7. First TTS audio bytes arrive. Log `tts_first_byte`; forward to browser, log `audio_sent`.
8. Browser starts playing and reports back. Log `playback_started`.
9. Turn latency = `playback_started − speech_end`.

## Barge-in

1. In THINKING or SPEAKING, VAD reports sustained speech.
2. Server sends `{"type": "clear"}`; browser empties its playback buffer.
3. Server cancels the Groq and TTS tasks.
4. The assistant message in history is truncated to the text actually played.
5. State returns to LISTENING; the interruption is processed as a new turn.
