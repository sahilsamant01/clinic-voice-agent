"""Scripted latency run (D-012): the same callers, the same words, every run.

Usage:
    uv run python scripts/eval/make_audio.py      # once (free, macOS `say`)
    uv run python scripts/run_eval.py              # ~5 minutes
    uv run python scripts/run_eval.py book-simple  # just the named call(s)

D-046 step 4: a call may name its business ("business": "salon"; left
out, the clinic). This process runs the calls of the business it was
started for (BUSINESS_FILE, default the clinic), then runs itself again
for each other business with BUSINESS_FILE set, so every module there
(calendar, scorer, server) uses that business. Each business gets its
own server, bookings file, summary and latency report.

Starts its own server on port 8001 with a fresh latency log, plays each
scripted call into it in real time, and acts as the page's speaker
(scripts/eval/sim_page.py) so the server sees "started / ended / stopped"
exactly as from a browser. Prints what the server heard for each line and
the latency report.

COSTS DEEPGRAM CREDIT: about 9 cents a run (~3 min STT, ~2,100 TTS chars).
Groq: free tier, ~36 requests spread over the run.

Best-case numbers: `say` is clean speech, and the real page adds ~20 ms of
playback buffering that this simulated page does not.
"""

import asyncio
import json
import os
import pathlib
import subprocess
import sys
import time
import wave

from datetime import date, datetime

import httpx
import websockets

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/eval"))

from make_audio import SCRIPT, audio_path, lines_of  # noqa: E402
from sim_page import SimPage  # noqa: E402
from score import (  # noqa: E402
    bookable, callback_line, flagged, model_label, name_line, pause_after, rate_limit_warning, said_ok, score_booking, score_call, score_callback, summarise,
    summarise_bookings, groq_report, end_wait_report, voice_hedge_report, letters_answer, said_letters, summarise_letters, number_answer, said_number, phone_right,
)
from clinic_voice import business  # noqa: E402
from clinic_voice.config import Settings  # noqa: E402

from clinic_voice.bargein import words  # noqa: E402
from clinic_voice.appointments import TZ, Appointments  # noqa: E402
from clinic_voice.booking import clinic_now  # noqa: E402
from clinic_voice.latency_report import load, report  # noqa: E402

PORT = 8001
URL = f"ws://127.0.0.1:{PORT}/ws/audio"
ORIGIN = "http://localhost:8000"   # an allowed origin, as the real page sends
FRAME_BYTES = 640                  # 20 ms at 16 kHz, 16-bit
SILENCE = bytes(FRAME_BYTES)
WAIT_S = 15.0                      # longest we wait for any one thing


def frames_of(path: pathlib.Path) -> list[bytes]:
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000), path
        audio = w.readframes(w.getnframes())
    audio += bytes(-len(audio) % FRAME_BYTES)  # pad the last frame
    return [audio[i:i + FRAME_BYTES] for i in range(0, len(audio), FRAME_BYTES)]


class Call:
    """One scripted call over one WebSocket."""

    def __init__(self, ws) -> None:
        self.ws = ws
        self.page = SimPage()
        self.mic: list[bytes] = []       # frames waiting to be "spoken"
        self.heard: dict[int, str] = {}  # server turn -> text it heard
        self.replied: set[int] = set()   # turns with reply_done
        self.replies: dict[int, str] = {}  # server turn -> what the agent said (made-up calls; logs/ only)
        self.by_code: set[int] = set()     # turns where code spoke its own sentence (D-025)
        self.ended: set[int] = set()     # turns whose audio finished playing
        self.closed = False

    async def page_says(self, messages: list[dict]) -> None:
        for m in messages:
            if m["type"] == "playback_ended":
                self.ended.add(m["turn"])
            await self.ws.send(json.dumps(m))

    async def send_mic(self) -> None:
        """A microphone never stops: speech when queued, silence otherwise."""
        t0 = time.monotonic()
        i = 0
        while not self.closed:
            await asyncio.sleep(max(0.0, t0 + i * 0.02 - time.monotonic()))
            frame = self.mic.pop(0) if self.mic else SILENCE
            try:
                await self.ws.send(frame)
                await self.page_says(self.page.tick(time.monotonic()))
            except websockets.exceptions.ConnectionClosed:
                return
            i += 1

    async def receive(self) -> None:
        try:
            async for raw in self.ws:
                now = time.monotonic()
                if isinstance(raw, bytes):
                    await self.page_says(self.page.audio(len(raw), now))
                    continue
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "audio_start":
                    self.page.audio_start(msg["turn"])
                elif kind == "audio_stop":
                    await self.page_says(self.page.stop(now))
                elif kind == "turn":
                    self.heard[msg["turn"]] = msg["text"]
                elif kind == "reply_done":
                    self.replied.add(msg["turn"])
                    self.replies[msg["turn"]] = msg.get("text", "")
                    if msg.get("by") == "code":
                        self.by_code.add(msg["turn"])
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.closed = True

    async def until(self, ready, what: str) -> bool:
        deadline = time.monotonic() + WAIT_S
        while not ready():
            if self.closed or time.monotonic() > deadline:
                print(f"      ! gave up waiting for {what}")
                return False
            await asyncio.sleep(0.01)
        return True

    def latest_turn(self) -> int:
        return max(self.heard, default=0)

    async def finished(self, turn: int) -> None:
        """Wait until the agent's answer to `turn` has been fully played."""
        if turn and turn in self.heard and not self.heard[turn].strip() and turn not in self.replied:
            await asyncio.sleep(1.0)  # a wordless turn may get no answer: just pause
            return
        await self.until(lambda: turn in self.ended, f"turn {turn}'s answer to finish")


async def run_call(spec: dict, gap_s: float) -> list[tuple[str, str, str]]:
    async with websockets.connect(URL, origin=ORIGIN) as ws:
        await ws.send(json.dumps({"type": "start", "sample_rate": 16000, "encoding": "linear16"}))
        call = Call(ws)
        tasks = [asyncio.create_task(call.send_mic()), asyncio.create_task(call.receive())]
        results = []
        reads = []  # D-045: (letters said back, right) for each read-back answered
        numbers = []  # D-046 step 4: (digits said back, right) for each number answered
        last = 0  # the greeting is turn 0
        spoken = 0
        for n, line in enumerate(spec["turns"], start=1):
            if call.closed:
                break   # the server ended the call (busy, D-022): no one to speak to
            cut_ms = line.get("interrupt_after_ms")
            if cue := line.get("only_if_agent_said"):
                # D-042: a line said only when the agent's last reply asks for it
                # ("Is that right?" comes only when the spelling changed the name).
                await call.finished(last)
                if cue not in call.replies.get(last, ""):
                    continue
            if cut_ms:
                await call.until(
                    lambda: call.page.turn == last and call.page.playing
                    and call.page.played_ms(time.monotonic()) >= cut_ms,
                    f"{cut_ms} ms of turn {last}'s answer")
            else:
                await call.finished(last)
                await asyncio.sleep(gap_s)
            say = line["say"]
            if "letters" in line:
                # D-045: yes only if the letters said back are right, as a real caller would
                say, right = letters_answer(line, call.replies.get(last, ""))
                reads.append((said_letters(call.replies.get(last, "")), right))
            elif "phone" in line:
                # D-046 step 4: yes only if the digits said back are the caller's
                say, right = number_answer(line, call.replies.get(last, ""))
                numbers.append((said_number(call.replies.get(last, "")), right))
            call.mic.extend(frames_of(audio_path(spec["name"], n, spec["voice"], say)))
            await call.until(lambda: call.latest_turn() > last, f"the server to hear line {n}")
            last = call.latest_turn()
            spoken += 1
            results.append((say, call.heard.get(last, ""), last))
        ended = None
        if call.closed:
            ended = ws.close_reason or "closed"
        else:
            await call.finished(last)
            try:
                await ws.send(json.dumps({"type": "stop"}))
            except websockets.exceptions.ConnectionClosed:
                ended = ws.close_reason or "closed"   # it ended while the last answer played
        if ended:
            for t in tasks:
                t.cancel()
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=10)
        extra = len(call.heard) - spoken
        if extra:
            print(f"      ! server counted {len(call.heard)} turns for {spoken} lines")
        # Each line with what the agent said back (heard may be cut short by a later reply).
        return ([(said, heard, call.replies.get(turn, ""), turn in call.by_code) for said, heard, turn in results],
                reads, numbers, ended)


def free_for(calendar: Appointments, expect: dict):
    """is_free(date, time) for this call's own service (D-046 step 4): a
    long service must fit whole. No service named: the business's first."""
    service = business.BUSINESS.service(expect.get("service"))
    return lambda d, t: calendar.check(datetime.combine(d, t, tzinfo=TZ), clinic_now(), service) is None


def server_env(log_path: pathlib.Path) -> dict:
    return {**os.environ, "LATENCY_LOG_PATH": str(log_path),
           # D-021: the server writes each call's final booking details here
           # (made-up callers only), against a fresh calendar of its own.
           "EVAL_STATE_PATH": str(log_path.with_suffix(".state.jsonl")),
           "BOOKINGS_PATH": str(log_path.with_suffix(".bookings.db")),
           # D-046 step 4: start empty, so a scripted slot isn't lost to
           # demo bookings that move with the date.
           "DEMO_BOOKINGS": "false"}


def start_server(log_path: pathlib.Path) -> subprocess.Popen:
    env = server_env(log_path)
    server_log = open(log_path.with_suffix(".server.log"), "w")  # lengths only, never words
    server = subprocess.Popen(
        ["uv", "run", "uvicorn", "clinic_voice.app:app", "--port", str(PORT)],
        cwd=ROOT, env=env, stdout=server_log, stderr=subprocess.STDOUT)
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=0.5).status_code == 200:
                return server
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    server.terminate()
    sys.exit("server did not start")


BUSY = "service busy"   # the server's close reason after Groq refuses again and again (D-022)


def stops_the_run(ended: str | None) -> bool:
    """A call the server ended as busy: Groq's limit is reached, so later
    calls would only hear the busy goodbye (and still cost Deepgram)."""
    return ended == BUSY


def business_of(spec: dict) -> str:
    """D-046 step 4: the business file (its name) a scripted call is for."""
    return spec.get("business", "clinic")


async def main() -> None:
    script = json.loads(SCRIPT.read_text())
    if len(sys.argv) > 1:
        script["calls"] = [c for c in script["calls"] if c["name"] in sys.argv[1:]]
    missing = [c["name"] for c in script["calls"] for n, t in enumerate(c["turns"], 1)
               for text in lines_of(t) if not audio_path(c["name"], n, c["voice"], text).exists()]
    if missing:
        sys.exit("caller audio missing: run scripts/eval/make_audio.py first")
    own = pathlib.Path(business.BUSINESS_FILE).stem
    others: dict[str, list[str]] = {}
    for c in script["calls"]:
        if business_of(c) != own:
            others.setdefault(business_of(c), []).append(c["name"])
    script["calls"] = [c for c in script["calls"] if business_of(c) == own]
    if script["calls"]:
        print(f"#### business: {own}")
        if await run_business(script):
            if others:
                print(f"\n! not run (Groq's limit): {', '.join(c for calls in others.values() for c in calls)}")
            sys.exit(2)
    for name, calls in others.items():
        # D-046 step 4: a fresh process, so every module loads that business
        # (it prints its own "#### business" header).
        print(flush=True)
        env = {**os.environ, "BUSINESS_FILE": str(ROOT / "businesses" / f"{name}.toml")}
        subprocess.run(["uv", "run", "python", str(pathlib.Path(__file__).resolve()), *calls], cwd=ROOT, env=env)


async def run_business(script: dict) -> bool:
    """Every call in `script`, against one server for this business.
    True if the run stopped because the server was busy (Groq's limit)."""
    log_path = ROOT / "logs" / f"eval-{time.strftime('%Y%m%dT%H%M%S')}.jsonl"
    log_path.parent.mkdir(exist_ok=True)
    server = start_server(log_path)
    state_path = log_path.with_suffix(".state.jsonl")
    today = clinic_now().date()
    model = model_label(os.environ, Settings.model_fields["groq_model"].default)
    print(f"model: {model}")
    scores = []
    booking_rows = []   # D-026
    groq_rows = []      # D-033: every reply's times, ms only
    hedges, hedge_wins = 0, {"first": 0, "second": 0}   # D-053
    voice_hedges, voice_wins = 0, {"first": 0, "second": 0}   # D-056
    end_waits: dict[str, list[int]] = {}                  # D-054
    stt_behind = 0      # D-039
    stt_reconnects = 0  # D-039 step 2
    all_reads = []      # D-045: letters read-backs, every call
    all_numbers = []    # D-046 step 4: numbers said back, every call
    promises = 0
    # The run's own calendar (empty at the start, D-046 step 4): an earlier
    # call may already hold a scripted slot (D-026).
    calendar = Appointments(log_path.with_suffix(".bookings.db"))
    busy = False
    try:
        for i, spec in enumerate(script["calls"]):
            print(f"\n== {spec['name']} ({spec['voice']})")
            expect = spec.get("expect", {})
            excluded = bookable(expect, today, free_for(calendar, expect))   # before the call books anything
            replies, booked_at = [], None
            lines, reads, numbers, ended = await run_call(spec, script["gap_ms"] / 1000)
            if ended:
                print(f"   ! the server ended the call early: {ended}")
            all_reads += reads
            all_numbers += numbers
            for n, (said, heard, reply, by_code) in enumerate(lines, start=1):
                replies.append(reply)
                if by_code and reply.startswith("You're booked") and booked_at is None:
                    booked_at = n
                mark = "  " if words(said) == words(heard) else "~ "  # punctuation ignored
                print(f"   {mark}said: {said!r:52} heard: {heard!r}")
                # Only code may say "booked" (D-025): flag the model's replies only.
                flag = "!! " if flagged(reply, by_code) else ""
                promises += bool(flag)
                print(f"        {flag}{'code' if by_code else 'agent'}: {reply!r}")
            await asyncio.sleep(1.0)
            rows = state_path.read_text().splitlines() if state_path.exists() else []
            state = json.loads(rows[-1]) if len(rows) == len(scores) + 1 else None  # this call's row
            score = score_call(spec.get("expect", {}), state, today)
            groq_rows += (state or {}).get("groq_times") or []
            hedges += (state or {}).get("hedges") or 0
            for k, ms in ((state or {}).get("end_waits") or {}).items():
                end_waits.setdefault(k, []).extend(ms)
            for k, n in ((state or {}).get("hedge_wins") or {}).items():
                hedge_wins[k] = hedge_wins.get(k, 0) + n
            voice_hedges += (state or {}).get("voice_hedges") or 0
            for k, n in ((state or {}).get("voice_hedge_wins") or {}).items():
                voice_wins[k] = voice_wins.get(k, 0) + n
            stt_behind += (state or {}).get("stt_behind") or 0
            stt_reconnects += (state or {}).get("stt_reconnects") or 0
            scores.append(score)
            got = {k: state.get(k) for k in ("name", "date", "time", "check")} if state else None
            print(f"   details: expected {expect}  got {got}  facts {state and state['facts']}  "
                  f"{'OK' if all(score.values()) else 'WRONG: ' + ', '.join(k for k, v in score.items() if not v)}")
            if state and state.get("name"):
                print(f"   name: {name_line(expect, state)}")   # D-030
            for got, right in reads:   # D-045
                print(f"   letters said back: {got!r} ({'right' if right else 'WRONG'}), caller said "
                      f"{'yes' if right else 'no'}")
            for got, right in numbers:   # D-046 step 4: made-up numbers, printed to the terminal only
                print(f"   number said back: {got!r} ({'right' if right else 'WRONG'}), caller said "
                      f"{'yes' if right else 'no'}")
            row = {"said": said_ok(expect, replies), "turns": booked_at,
                   "callback": score_callback(expect, state)}   # D-043
            if "phone" in expect:   # D-046 step 4: from the run's own bookings file
                slot = (state or {}).get("booked_slot")
                saved = next((b.phone for b in calendar.bookings_on(date.fromisoformat(slot["date"]))
                              if b.start.strftime("%H:%M") == slot["time"]), None) if slot else None
                row["phone"] = phone_right(expect, saved) if slot else None
                print(f"   phone: {'right' if row['phone'] else 'WRONG' if slot else 'not booked'}"
                      + (f" (saved {saved!r}, expected {expect['phone']!r})" if slot and not row["phone"] else ""))
            if row["callback"]:
                print(f"   call-back: {callback_line(expect, state, row['callback'])}")
            if excluded:
                row["excluded"] = f"{spec['name']}: {excluded}"
                print(f"   booking: EXCLUDED, {excluded}")
            else:
                row["score"] = score_booking(expect, state, today)
                b = row["score"]
                if b is not None:
                    verdict = ("WRONG BOOKING" if b["wrong"] else "completed" if b["right_slot"]
                               else "not booked" + (" (as expected)" if not b["expected"] else ""))
                    print(f"   booking: {verdict}  slot {state and state.get('booked_slot')}"
                          + (f"  call-back line heard: {row['said']}" if row["said"] is not None else ""))
            booking_rows.append(row)
            if stops_the_run(ended):
                busy = True
                print("   ! Groq's limit is reached: the run stops here (later calls would hear only the busy line)")
                break
            # Groq's per-minute token allowance refills between calls (D-022 addendum).
            if pause := pause_after(i, len(script["calls"]), script.get("pause_between_calls_s", 0)):
                print(f"   (pausing {pause:g} s for Groq's per-minute limit)")
                await asyncio.sleep(pause)
    finally:
        server.terminate()
        server.wait(timeout=10)
    print(f"\nbooking details (D-021, shadow mode): {summarise(scores)}")
    print(f"model replies saying booked/confirmed (only code may, D-025): {promises}")
    print(f"bookings (D-026): {summarise_bookings(booking_rows)}")
    print(f"letters read-backs (D-045): {summarise_letters(all_reads)}")
    if all_numbers:   # D-046 step 4
        right = sum(ok for _, ok in all_numbers)
        print(f"numbers said back (D-046): {len(all_numbers)}, right {right}, caller said no {len(all_numbers) - right}")
    print(f"model: {model}")
    print(f"\nlatency log: {log_path.relative_to(ROOT)}")
    print(report(load(log_path)))
    print(groq_report(groq_rows))
    hedge_s = os.environ.get("LLM_HEDGE_S", Settings.model_fields["llm_hedge_s"].default)
    print(f"second requests (D-053, no text by {hedge_s} s; 0 = off): {hedges}; "
          f"answered by the first {hedge_wins.get('first', 0)}, the second {hedge_wins.get('second', 0)}")
    print(voice_hedge_report(voice_hedges, voice_wins,
                             os.environ.get("TTS_HEDGE_S", Settings.model_fields["tts_hedge_s"].default)))
    print(end_wait_report(end_waits))
    print(f"asked to repeat, Deepgram behind (D-039): {stt_behind}; reconnects: {stt_reconnects}")
    print("(simulated page: a real browser adds ~20 ms before sound; numbers are best case)")
    if warning := rate_limit_warning(log_path.with_suffix(".server.log").read_text()):
        print(f"\n{warning}")
    return busy


if __name__ == "__main__":
    asyncio.run(main())
