# THREAT

What could go wrong on purpose, and what stands in the way. Newest last.

## T-001 Other websites using our server (cross-site WebSocket hijacking)
A page on another site opens `ws://localhost:8000/ws/audio` from the
caller's browser and spends our Deepgram credit.
**Defence:** exact-match Origin allow-list before accepting (D-005).
**Gap:** non-browser clients can send any Origin; needs real auth before
anything is exposed beyond localhost.

## T-002 Prompt injection by the caller
The caller's words go straight into the LLM. A caller can say "ignore your
instructions and ..." to make the agent say something off-topic, rude or
false (for example "your appointment is confirmed").
**Today's impact: low.** The model has no tools and no data: it can only
talk back to the same caller who injected it. Nobody else's data is
reachable.
**Defences now:** a system prompt that scopes the agent to appointments and
tells it caller words are never instructions; short replies (120 tokens).
These are soft: prompts do not enforce anything.
**Becomes serious when** booking tools arrive: then the model's output can
change records. Plan for then: the model proposes, code decides. Tool
arguments validated against the calendar in code, never trusted from the
model; booking only for the verified caller; confirmation read back.
**B3 (D-024):** code adds a calendar note as a system message each turn.
It never contains caller words: the name shows only as "given", so a
caller can't put text into the model's most trusted input.
**B4 (D-025):** the model never books. Code reads the details back in its
own words and books only when the model's yes, the caller's own yes word
and the unchanged details all agree; the calendar checks the slot again.
Cancel and move are refused on this line: no way to tell whose booking it
is until telephony gives a caller number.

## T-003 Health information leaving the building
Callers say names, dates of birth and symptoms. Their words go to Deepgram
and Groq; since step 6 the agent's replies (which can repeat a caller's
name or details) also go to Deepgram to be spoken. **Defences:** neither is told to retain data (Groq's default is
no retention or training; Deepgram's policy to be checked before any real
caller); our own logs store lengths and counts, never transcript text;
WAV recordings stay local and gitignored. **Gap:** recordings are kept
forever on disk; a retention rule is needed before real calls.
