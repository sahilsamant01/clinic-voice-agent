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

## Semantic end-of-turn detection
Our turn ends after 500 ms of silence, whatever was said. "I'd like to
book for..." followed by a pause gets cut off. Semantic turn models look
at the words (or the audio's intonation) to judge whether the sentence
sounds finished, which allows a shorter silence wait when it does and a
longer one when it doesn't. Revisit when the eval set shows mid-sentence
cut-offs or when the 500 ms wait dominates p95.

## Loudness and WebRTC VAD
Rejected for step 4 (D-007). Loudness could still serve as a cheap
"is the line dead?" check.
