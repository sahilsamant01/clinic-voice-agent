# ALTERNATIVES

Options considered and not taken (yet), with what would change our mind.

## Deepgram Flux for end-of-turn detection
Flux is a Deepgram streaming model that decides when the caller has
finished their turn. Not used: the brief requires us to own turn-taking.
Revisit as a **baseline**: run the same eval set through Flux and through
our VAD + state machine, compare p95 latency and false cut-offs.

## Deepgram Python SDK
Not used (D-006). Revisit if we need features whose protocol is complex
(reconnection with replay, multichannel).
