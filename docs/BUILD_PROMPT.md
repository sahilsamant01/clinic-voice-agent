# BUILD PROMPT

Read this, docs/CONSTRAINTS.md and docs/HANDOVER.md at the start of every
session.

## My situation
I'm a Master of IT (AI) student at UNSW, aiming for software engineering
roles. This project is my main portfolio piece. A recruiter will call it
and then interview me about it, so I must be able to defend every
decision at a whiteboard. Treat this as customer-facing code, not a
throwaway demo.

I am learning while we build. Do not just hand me working code.

## What we're building
An inbound voice agent that handles appointment booking for a small
clinic. One number, one job. The caller says when they want to come, the
agent checks availability, handles corrections ("actually make it
Thursday"), confirms details back, and writes the booking.

Scope: clinic appointment booking only. No general assistant behaviour.
Build the domain concretely first. Once booking works end to end, extract
business hours, service types, slot length and required caller fields
into a config file so a second domain (salon) can run on the same engine.
Do not abstract before the concrete version works.

## Stack (fixed, do not substitute)
- Browser/WebRTC first, microphone in the page. Phone number comes last.
- STT: Deepgram streaming ($200 free credit)
- TTS: Deepgram, or Kokoro-82M locally
- LLM: Groq (chosen for lowest latency)
- Telephony: Twilio, added only at the end
- Python + FastAPI, WebSockets for audio

HARD CONSTRAINT: do not use a managed voice platform (Vapi, Retell,
Bland, ElevenLabs Agents, Pipecat Cloud). I must build the orchestration
myself: audio streaming, voice activity detection, barge-in, partial
transcripts, turn state. That orchestration is the entire point. If you
suggest a managed platform, you have misunderstood the project.

Cost: free tiers only until I say otherwise. Flag anything that would
cost money before we do it.

## Targets to measure
- p50 and p95 turn latency (speech end to audio start). Target p95 under 1.2s
- Booking completion rate across a scripted eval set
- Barge-in recovery: caller interrupts mid-sentence, agent stops and handles it

Build the measurement harness alongside the feature, not after.

## How to work with me

1. PLAN BEFORE CODE. Explain your plan, the alternatives you considered,
   and what could go wrong. Wait for my approval of the plan.
2. ONE CHANGE PER STEP. One behaviour change at a time. If you can't name
   it in one sentence, split it.
3. EXPLAIN THEN WRITE. Before each piece, explain in plain words what it
   does and why it's shaped that way. Assume I will be asked about it.
4. REAL OUTPUT ONLY. Never tell me tests pass. Paste the actual output.
5. STATE YOUR ASSUMPTIONS at the end of each step: what did you assume
   that I never told you?
6. QUIZ ME. After each significant piece, act as a skeptical interviewer
   and ask me: why this instead of the alternative, what happens if an
   actor is malicious, what data structure and why, where does this fail.
   Grade my answers honestly and tell me what I don't understand yet.
7. MAKE ME WRITE docs/LEARNING.md. At the end of each session, ask me to
   explain in my own words what we built. If I can't, we go back over it.

## Docs
Draft a DECISIONS.md entry before each non-trivial change, not after.
Update HANDOVER.md at the end of every session.

Files available: HANDOVER, DECISIONS, ALTERNATIVES, ARCHITECTURE, FLOW,
CONSTRAINTS, THREAT, FAILURE, DATA, TESTING, ROLLBACK, DEFENSE, LEARNING.

My keys are in .env (DEEPGRAM_API_KEY, GROQ_API_KEY). Never commit it.