# HANDOVER

Read this first, with BUILD_PROMPT.md and CONSTRAINTS.md. Updated 2026-12-17
(booking: B1 calendar, B2 booking details (shadow mode), D-022 rate limits, D-023 day words, D-024 clinic note, D-025 booking, D-026 booking eval and D-027 practice model committed).

## Where it stands
A browser voice loop built by hand, no managed voice platform. The caller
speaks; the speech is transcribed live; a turn is detected; the LLM writes a
reply (often before the turn is over, on a hidden start); it is spoken
sentence by sentence; the caller can interrupt. Latency is logged on every
turn. **Bookings are made by code** (D-025): code reads the details back and
books only on a clear yes; the model never claims to book. A calendar exists (B1, D-020), and each reply carries
the booking details as enforced JSON that code checks in shadow mode (B2,
D-021): nothing the caller hears changes yet. A JSON reply Groq rejects is
asked again as plain text. On a Groq rate limit the agent says it is slow,
or says goodbye and ends the call (D-022). Each request ends with code's clinic
note (D-024): what is known, the one thing to ask next, and the day's
free times from the calendar; a weekday word the model left blank is
filled by code (D-023).

Pipeline, one call = one WebSocket (`/ws/audio`):

    mic (AudioWorklet, 16 kHz, 20 ms frames)
      -> Silero VAD (turn.py: start/end of speech; silence wait 350/500/900 ms by the words, D-054/D-055)
      -> Deepgram Nova-3 streaming STT (Finalize sent early, at 100 ms quiet)
      -> hidden reply starts on final text during the pause (D-015)
      -> Groq qwen3.8-27b, streamed (last 10 turns); empty reply retried once
      -> first sentence -> Deepgram Aura-2 TTS (+ a spare connection, D-056) -> pause cap (250 ms) -> page
      -> speech over the agent: duck to 20%, stop only for real words (D-019)

The greeting waits for 1 s of caller audio first (Bluetooth headsets, D-016).

## How to run
```
uv sync
uv run uvicorn clinic_voice.app:app --port 8000          # open http://localhost:8000
uv run pytest -q                                          # 181 tests, no network
uv run python -m clinic_voice.latency_report logs/<file>.jsonl
uv run python scripts/eval/make_audio.py                 # once: caller audio (free)
uv run python scripts/run_eval.py [call names]           # scripted run, ~9 cents for all 6
GROQ_MODEL=openai/gpt-oss-20b GROQ_REASONING_EFFORT=low LLM_MAX_TOKENS=600 \
  uv run python scripts/run_eval.py                       # practice run on its own quota (D-027)
```
Keys: `.env` holds DEEPGRAM_API_KEY and GROQ_API_KEY. Never commit it.
Tests that wait for a reply hang instead of failing when broken: run them
under `perl -e 'alarm 120; exec @ARGV' uv run pytest -q`.

## Numbers (measured)
Scripted runs after D-014/D-015 (no STT timeouts): turn latency p50 ~990 ms,
**p95 1499-1572 ms (FAIL vs 1.2 s)**; with STT timeouts p95 reaches ~2.0 s.
Barge-in stop p95 ~264 ms (PASS). Week 1 baseline was p50 1123 / p95 1736.

Live (headphones, today): p50 990 / p95 1551 ms. The p95 tail is now
mostly Deepgram: finals sometimes arrive 1.5-5 s late (lag spikes), and a
turn then waits the full 1000 ms finalize timeout.

Where the time goes (p50): silence wait ~520 ms, hidden reply hides most of
the LLM, TTS first byte ~350 ms after the first sentence.

With B2's JSON replies (scripted, 2026-12-16/17): p50 1037-1094 ms, p95
1436-1693 ms. A JSON reply arrives in one piece, so speech can't start on
its first sentence while the rest is written (~50-100 ms at p50).

## Decisions to know (docs/DECISIONS.md)
- D-003/7/8/14: own VAD decides turns; ask Deepgram for final text at 100 ms.
- D-009: Groq, own SSE client. D-017: empty reply -> ask once more.
- D-010: Aura-2 over WebSocket, sentence by sentence.
- D-011: barge-in keeps the FULL reply plus a note of what was heard.
- D-012: scripted run with `say` voices and a simulated page.
- D-013 (no-go) / D-015: hidden reply on final text, adopted 49/49.
- D-016: greet after 1 s of mic audio.
- D-018: Aura's 300-700 ms pauses capped at 250 ms; its opening silence is
  KEPT (trimming it made playback run dry: 2 of 6 replies).
- D-019: echo guard (duck, then decide). Never seen trigger live yet.

## Open problems (watch items)
1. Turn latency p95 ~1.5 s, over 1.2 s. Biggest fixed pieces: the 500 ms
   silence wait and ~350 ms TTS first byte.
2. Deepgram lag spikes cause 1 s finalize timeouts (diagnostic line logs
   speech_end / finals_cover / audio_sent / finals_since_turn_end).
   One live timeout had finals that stopped 0.3 s short of speech_end
   (tolerance is 0.05 s): worth a look.
3. Echo guard (D-019) not yet seen working live: test on speakers, volume
   up, staying quiet through a reply; expect "ducked" lines in the log.
   Risk: a short real reply made of the agent's own words counts as echo.
4. Greeting at 1 s wait not yet confirmed on Bluetooth headphones.
5. A pause longer than 500 ms splits a sentence into two turns. D-054:
   words that trail off ("and", "um", a comma) or spelling and phone
   answers now wait 900 ms; finished words end at 350 ms, so a 350-500 ms
   pause after a finished sentence now splits. Spelling and phone answers
   wait 500 ms (D-055). "Wednesday works. Thanks." (576 ms pause) has
   split in every run since the baseline, D-054 or not.
6. STT mishears names ("Sam Nguyen" -> "Sam Gooyan", "Priya Shah" -> "Priyasha").
   The agent forgot to ask for a name after the caller changed topic:
   booking state must live in code (B3/B4).
7. Groq free tier for qwen has two daily caps: **200K tokens a day** (rolling
   24 h; shown only in the 429 body, not the headers) and 100 requests a day.
   Each turn sends ~800-900 tokens; a full scripted run uses ~30 requests /
   ~27K tokens. Check with ONE full-size request before a run. On 2026-12-14
   the token cap ran out: the B2 JSON runs (6 calls, then 2) were almost all
   429 fallbacks, so their numbers are meaningless.
8. JSON replies come from Groq in one piece (no streaming inside a reply).
   Probe says similar speed for short replies; the B2 run must confirm.

## Next
1. (Done 2026-12-17, D-023: code fills a day the model left blank from the
   caller's own clear day word; day 6/6 in the last run.)
2. (Done 2026-12-18, D-024: code's clinic note on each request: known,
   ask next, the day's free times as ranges; never the name. Last run:
   day 6/6, 0 booked/confirmed, every offered time free. Open items are at
   the end of D-024.)
3. (Done 2026-12-18, D-025: code reads back, books on a yes from both the
   model and the caller's words, confirms in its own words; cancel/move
   refused. A live call by the user booked one appointment.) STILL TO DO:
   one full scripted run (check Groq first): 0 model replies flagged
   booked/confirmed, no booking without a yes, cancel gets the call-back
   line, latency no worse.
4. B5 (D-026) and D-027 (practice model) COMMITTED 2026-12-18 as measuring
   equipment: scripted callers answer the read-back; the runner reports
   completed, WRONG bookings (must be 0), name right, call-back line, turns
   to a booking, and excludes calls that can't book on the run's date.
   Checked by an offline dry run, fix-at-readback alone on qwen (booked),
   and a practice run on gpt-oss-20b (3/3, 0 wrong; logs/eval-b5-practice.out).
   First full qwen run done 2026-12-19 (numbers in D-026): completed 3/3,
   WRONG 0, call-back 2/2. Back-to-back calls hit Groq's 8K tokens/minute
   limit (3 refusals; two calls rerun a minute apart, clean).
   (a) DONE 2026-12-19: the runner pauses 30 s between calls (D-022
   addendum; pause_between_calls_s in calls.json), not yet tried on a paid
run. (b) DONE 2026-12-19, D-028: closed days said plainly; the call-back
   line stops booking for the call (cancel, move, off-topic rerun clean).
   D-029 DONE 2026-12-19: with no day known the note gives each day's first
   morning AND afternoon times (off-topic now hears "afternoon slots on
   Monday, Tuesday, and Wednesday"). D-030 built 2026-12-19: name_conf
   (Deepgram's lowest confidence among the name's words) logged and printed
   per call; measurement only.
   2026-12-20: second full qwen run (logs/eval-qwen2.out) found two bugs,
   both fixed: (1) D-028 addendum, a call-back line while a read-back waits
   no longer stops booking; (2) D-025 addendum, a turn code doesn't check
   (plain fallback, failed or empty reply) drops a waiting read-back; this
   gap made one WRONG booking in a check run (logs/eval-d028b.out). Its
   completion rate (2/4) is not to be quoted. name_conf did not separate
   right from wrong names (Priyasha 0.94 wrong, Lee Chen 0.74 right).
   D-029 wording fixed (addendum): "earliest free times. Later times and
   other days are free too." short-answers now uses the natural voice
   Samantha instead of robotic "Albert" (D-026 addendum; Deepgram check
   3/5 -> 5/5); not yet tried in a streaming run.
   2026-12-21: README written; repo pushed to github.com/sahilsamant01/
   clinic-voice-agent. Clean full qwen run (logs/eval-qwen3.out): booked
   4/4, WRONG 0, call-back 2/2, 0 refusals; name 3/4 ("Li Chen" for Lee
   Chen); p50 1053 / p95 1369 ms. D-031: Deepgram's Australian endpoint is
   the default (voice p50 324 -> 265 ms; run logs/eval-au1.out booked 2/4,
   0 wrong: see D-031 for the two model misses: a time picked from
   offered times not recorded, and "Monday" said on a Monday).
   D-032: a weekday that is today means today while today still has free
   times, next week once it has none; the note asks "today or the 28th?"
   when today is open. 470 tests pass. Live check after hours: "Monday"
   booked Monday 28 December, no repeated question (date came via the note
   to the model; date_by=model). Morning branch not yet checked live.
   NEXT: (c) a second clean qwen run on Wednesday 23 December or later
   (not a Monday or Tuesday: the date-sensitive calls change) before quoting a completion rate.
   2026-12-22: latency analysis of both clean runs: every turn over 1.2 s
   (14 of 73) was slow because of the model; pause wait and Deepgram steady.
   D-033 logs where the model's time goes (Groq queue, writing, our wait,
   network; numbers only) and the eval report names the part that grows on
   the slowest replies. 484 tests pass.
   2026-12-23: second clean full qwen run (logs/eval-qwen4.out): booked
   0/3, WRONG 0, time 2/6: the model offered "9 am or 9:30 am?" instead of
   taking the caller's time; first audio p95 1152 ms (PASS, first time).
   Groq split (D-033): the slow tail is Groq's queue (+475 ms on the
   slowest 3), not writing time or network. D-034: code reads the caller's
   clear time and the note says it is free or taken; fills the time only
   when the model leaves it blank. 539 tests pass. Rerun of the three
   booking calls (logs/eval-d034b.out, Mac kept awake): booked 3/3, WRONG
   0, names 3/3; one 2.9 s Groq queue spike set that run's p95.
   Runs need `caffeinate -i` on battery: the Mac sleeps every ~15 min and
   drops the Deepgram sockets (logs/eval-d034.out was broken that way).
   D-035: no reply text 0.9 s after sending -> the same request once
   more (llm_first_text_s, 0 = off); slow_retries in the call summary and
   run report. 552 tests pass. Not yet seen in a run.
   2026-12-25: full clean run with D-034 and D-035 (logs/eval-qwen5.out
   + eval-qwen5b.out: the lid was closed after two calls, the other five
   rerun): booked 3/3, WRONG 0, names 3/3, call-back 2/2, 0 refusals;
   p50 920 / p95 1196 ms (PASS by 4 ms). 0 slow retries (slowest wait
   848 ms): D-035 not yet seen working. Two clean runs: 7/7 booked, 0
   wrong (12-21 before D-034, 12-25 after). Keep the lid OPEN during runs.
   README updated with both runs' numbers. D-036 built: after day, time
   and name, code asks the caller to spell the surname and reads the
   letters itself (Deepgram check 19/19 as single letters); spell_names
   setting. 586 tests pass.
   D-036 step 3 done: the four booking calls spell their surname after
   the name (calls.json; audio remade with make_audio.py).
   Scripted run with spelling (logs/eval-d036.out): booked 2/3, WRONG 0,
   names 2/2; Taylor and Chen spelled right, no split turns; "L E E" said
   fast heard as "L ye" (asked again; the script can't answer twice, not
   booked). p95 1288 ms (FAIL, longer calls). D-035 retried once (that
   turn 2,166 ms). short-answers repeated the closed-Saturday offer 4x
   (D-028 note).
   D-037: a closed (or too far) day is not a known day: the note asks
   for another day with the next free times, and the session clears it.
   Replay of the stuck turn: 1/5 -> 5/5 moved to Monday 9 am. 593 tests.
   D-038: streaming check (16 clips): "double S" comes back as ROSS (now
   read as a spelling); E is often misheard (LEP, LAA), so a spelling
   that changes the heard name is said back ("I have N, G, U, Y, E, N.
   Is that right?") and needs a clear yes. change-mind says "L, double
   E.". 605 tests pass.
   Full run 2026-12-26 (logs/eval-d038.out): booked 4/4, 0 wrong,
   names 3/4 (Li Chen: first name not spelled), double E booked Lee.
   p95 2,070 ms FAIL: Deepgram missed the 1 s finalize deadline on four
   off-topic turns in a row; the late text split a line and lost
   "Wednesday works". Model wording: Sunday moved to Monday without
   saying closed; Monday called "tomorrow".
   D-039 step 1: when Deepgram's text stops more than 0.5 s short of
   the caller's speech, code asks them to repeat (call-back offer on a
   second miss) and drops late text for that turn. 613 tests pass.
   D-039 step 2: a missed turn also opens a fresh Deepgram stream in
   the background, resends the audio since that turn and switches to it
   (at most 2 tries a call). 622 tests pass.
   D-040: a closed day in the caller's words gets code's line with the
   next open day (the model's day not taken); a weekend note names
   tomorrow too. 628 tests pass. short-answers books only on a Mon-Thu
   run now.
   D-041: NSW public holidays (2026-2027 list, now in the business file) are
   closed days: no slots, code's line names the holiday, notes and the
   day list say so, the scorer excludes them. Startup no longer crashes
   seeding demo bookings on a holiday. A startup warning from 2 November
   2027: add 2028's dates from nsw.gov.au. 643 tests pass.
   D-042: after the surname, a two-word name's first name is spelled
   too ("And could you spell your first name?"), with the same say-back
   and give-up rules; setting spell_first_names. Scripted calls spell
   first names; the runner's only_if_agent_said says "Yes, that's
   right." only when the letters were said back.
   Audio for the new lines made 2026-12-27 (49 lines, 0 missing).
   D-043 step 1: a call-back request is saved at the call's end in a
   callbacks table (reason from the caller's words, name, day, time);
   scripts/callbacks.py lists them for the team; the runner reports
   them. 681 tests pass.
   D-043 step 2: after the call-back line code asks once for the name,
   spells the surname, then says "Thanks, I've passed that on."; the
   saved call-back carries the spelled name. Scripted cancel and move
   spell (cued lines), audio made. Setting callback_name. 689 tests.
   D-044 step 1: the calendar (time zone, hours, open days, slot length,
   days ahead, holidays) is read from businesses/clinic.toml, checked at
   startup; BUSINESS_FILE picks the file (no keys needed). The prompt's
   "9am to 5pm" and the closed-day line's "Monday to Friday" are built
   from it. Holidays are now added in the file. Clinic behaviour
   unchanged. 729 tests.
   D-044 step 2: the business's words come from the file too: kind,
   called, team and its own rules (the emergency rule stays in code).
   Calendar facts still typed by hand in the note, the day list and the
   scorer now follow the file. Clinic texts unchanged word for word. 758
   tests. Known limit: model-only labels still say "clinic system".
   D-044 step 3: a second business runs. businesses/salon.toml (made-up
   hair salon, Tue-Sat 9-5, hourly, 30 days); run it with
   BUSINESS_FILE=businesses/salon.toml. Fixed for it: the bare-hour
   am/pm guess follows the opening hours (was 9-to-5 by hand); each
   business has its own bookings file (clinic keeps data/bookings.db,
   others data/bookings-<name>.db); demo seeding fits short days and
   short booking windows. Clinic unchanged (323 texts, readings and
   seeds compared). 771 tests. The salon's holiday list is a copy of
   the clinic's, kept equal by a test.
   D-044 step 4: the five model-only "clinic system" phrases say
   "booking system" (prompt and note); the salon's model never reads
   "clinic" (tested). Only those phrases changed (323 results compared).
   772 tests. Live run 2026-12-29 (logs/eval-d044.out, ~11 cents):
   0 booked/confirmed replies, 0 wrong bookings, completed 4/4, names
   3/4, call-back line 2/2, call-backs saved 2/2 (reason 2/2, name 0/2),
   p95 1239 ms. Off-topic call asked the name 3 times against the note;
   a free Groq check (old vs new labels, 9/10 each) cleared the labels.
   FOLLOW-UPS found by the run (none caused by step 4):
   - (Done, D-048.) the model asked the name when the note said ask the
     day: after closing, the note now says today is finished. And
     (D-049) code reads "today" with a booking word while today has
     free times: "Can I come in today?" now gets the time asked 10/10;
   - (Done, D-045, below.) D-042 spelling could damage a well-heard name
     ("Jordan" -> "Jdan"); the scripted caller always said yes;
   - (Done, D-045 and D-050.) call-back names: a dropped first letter is
     spelled again (D-045); a name heard as one word ("Priyasha") gets
     "And what's your surname?" and is split or joined (D-050). Live run
     of D-050 still to do (paid, ask first).
   - (Done, D-051.) call-back days: after the call-back line a closed or
     holiday day is kept for the team (the 29-30 Dec runs lost "Friday",
     New Year's Day). Not yet seen live.
   - (Done, D-052.) latency step 1: answers to code's own questions
     (surname, spelling, letters, phone, number) send no Groq request; code
     speaks at once. Estimate: turns over 1.2 s 19 -> ~11 of 82; p95 not
     moved. Step 2 (D-053, to plan): Groq queue stalls (hedged request).
     Needs a paid scripted run to measure.
   - (Done, D-053.) latency step 2: a slow Groq request gets a second one
     at 0.7 s and both are kept; the first to answer wins (llm_hedge_s
     replaces llm_first_text_s; hedges/hedge_wins replace slow_retries).
     Free probe (25 requests): median 378 ms, slowest 1,017 ms, no long
     stalls. Expected p95 ~1.9-2.0 s: still over 1.2 s. Next: one paid
     scripted run (~14 cents, ask first) to measure D-052 + D-053, then
     choose a bigger lever (silence wait, model, or a spoken filler).
   - Run 2027-01-01 (logs/eval-d053.out, partial): 4 of 6 clinic calls,
     all right; D-050 surname worked live; stopped at off-topic when
     Groq's daily requests ran out, and run_eval.py crashed sending
     "stop" on the closed socket. FIXED (same day): a call the server
     ends is reported ("the server ended the call early: service busy"),
     not a crash; a busy ending stops the run, still prints the report
     for the calls done, skips other businesses and exits 2. 977 tests;
     breakage 3/3. p95 1,239 ms over 40 turns
     (was 2,235); 4 turns over 1.2 s; Groq had no stalls that night.
     Still to do: rerun off-topic, short-answers and the salon calls
     when Groq's quota is back. (The salon rerun did run, 2027-01-01:
     valid, 2/2 booked, p95 1,147 ms; committed as e7f4f0d.)
   - (Done, D-054.) latency step 3: the silence wait follows the words.
     Once the final text covers the pause: 350 ms if it sounds finished
     (. ? !), 900 ms if it trails off (comma, dash, "...", a filler or a
     connecting word last) or answers code's spelling or phone question,
     else 500 ms. Settings turn_done_ms / turn_more_ms (both 500 = off).
     Logs "turn N end=done|more|spell|base"; run_eval.py prints the wait
     by kind. 1,017 tests; breakage 13/13. Expected p95 ~1,090 ms.
   - Run 2027-01-01 (logs/eval-d054.out): short wait worked (44 turns,
     352 ms); bookings 3/3, call-backs 2/2, 0 wrong. But spelling and
     phone answers at 900 ms took ~1,200 ms (6 of 10 clinic turns over
     1.2 s): clinic p95 1,339 ms. salon-ask cut off by Groq's daily limit.
   - (Done, D-055.) spelling and phone answers back to 500 ms
     (turn_spell_ms). Expected: clinic turns over 1.2 s 10 -> 4, salon
     p95 ~991 ms; clinic p95 still ~1,339 (two slow Aura starts, two slow
     Groq replies). 1,021 tests; breakage 7/7.
   - (Done, D-056.) slow Aura starts: ~1% of replies stall for 1-12 s. A
     reply with no sound after 0.5 s (tts_hedge_s) is also sent on a spare
     voice connection; the first to make sound carries on. Logs a ping of
     the stalled one, to tell network from Aura. 1,045 tests; breakage
     22/22. Not yet tried against real Aura. Next: a paid run (ask first).
   D-045: a spelling with 2+ letters of the heard word missing (in
   order, nothing else changed) is asked again once; the second try goes
   to the read-back. The scripted caller now says no to wrong letters
   and re-spells (calls.json "letters"/"else_say"; audio made). A test
   helper that broke on holidays fixed. 794 tests. Not yet live: the
   next scripted run shows the honest caller (or run_eval.py change-mind,
   ~1.5 cents, ask first).
   D-046 (planned in 4 steps: calendar, the call asks the service,
   required caller fields such as a phone, live check).
   D-046 step 1: services in the business file (clinic: standard 30 /
   long 60 consultation; salon: haircut 60 / colour 120; first is the
   default). A booking lasts its service's length; overlaps and running
   past closing are refused; free times fit the whole service. Bookings
   table has service and end_utc; old files filled in on open. Callers
   hear no change. 828 tests, breakage 15/15.
   D-046 step 2: the reply has a service field (only the file's names);
   ask_service in the file (salon true: asked first; clinic false: first
   service unless named). Free times and checks fit the service; the
   read-back and booked lines say it ("a standard consultation" at the
   clinic now). Clinic notes unchanged (38 texts compared). 854 tests,
   breakage 19/19, one free Groq check OK. NOT YET LIVE: a clinic eval
   run (~11 cents, ask first) to show nothing got worse.
   D-046 step 3: `required` in the file (name always; salon adds phone).
   Code asks for the number after the spelling, reads the digits from
   the caller's words (phone.py), says them back 4-3-3 / 2-4-4, two
   tries, then books without it. Stored only in data/; logs a code and
   a digit count. Clinic texts unchanged. 897 tests, breakage 21/21.
   D-046 step 4 (free part done): calls.json calls may name a business;
   run_eval.py runs the clinic, then itself again per other business
   (BUSINESS_FILE). Two salon calls (salon-colour, salon-ask) with
   honest phone answers; service and phone scored (phone from the run's
   bookings file). 904 tests. Deepgram check (~0.35 cents): 5 of 5 spoken
   numbers came back as plain digits and were read right. Full run
   2026-12-30 (logs/eval-d046.out, ~14 cents) NOT VALID: one Groq 429 in
   each section. Clinic 3/3 completed, 0 wrong; D-045 honest no worked
   twice live; salon-colour did service, spelling and phone right but
   its final yes was the refused reply (not booked); salon-ask excluded
   (demo slot). p95 2.3-2.7 s from Groq slow starts. A valid salon run
   is still needed (~4 cents, ask first). Salon rerun 2026-12-31: no
   429, but both calls hit the date (colour 10-12 overlaps a demo 11:00;
   "Thursday" said on a Thursday is asked about). Found: the runner's
   free-slot check ignores the service length, and doesn't treat today's
   weekday as ambiguous. FIXED (runner fix, same day): the check uses the
   call's own service, today's weekday is left out (D-032), and the eval
   server starts with no demo bookings (DEMO_BOOKINGS=false, new setting
   demo_bookings, default true). 907 tests pass; breakage 7/7. Salon
   rerun 2, 2027-01-01 (logs/eval-d046-salon2.out, ~4 cents): VALID, no
   429. Both calls booked (2/2, 0 wrong); service, name and phone right
   in both; 0 model replies said booked; p95 1,147 ms over 18 turns.
   Open choices for step 3: salon asks for a phone, clinic not
   (suggested). FIXED (D-047): tests get their own bookings file and
   latency log, and opening data/ in a test fails it.
   name_conf from the runs: compare it with
   name right/wrong to decide on a spell-it step (free) or keyterms (paid).
5. Live checks of items 3 and 4 above (~2 cents).

## Cost so far
Deepgram: about $1-2 of the $200 free credit. Groq: free tier.
Note: `.env` was once in iCloud-synced Desktop; consider rotating both keys.
