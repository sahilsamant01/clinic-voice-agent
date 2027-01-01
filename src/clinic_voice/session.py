"""One call: browser audio in; WAV, speech-to-text and turn detection;
transcripts and turns back out.

Two loops run at the same time for the whole call:

  _pump_audio        browser --frames--> WAV file + Deepgram + VAD/turn detector
  _pump_transcripts  Deepgram --text--> browser, and completes turns

They must be concurrent: if we only read transcripts after the caller
stops, nothing appears live; if we only send audio, Deepgram's replies
pile up unread.

Both loops touch the same turn state (collected text, the turn waiting
for its text). That is safe without locks because asyncio runs one task
at a time on one thread and only switches at an `await`; each update
below finishes before its next `await`.

A turn, start to finish:
  1. VAD + TurnDetector: SpeechStarted          -> page shows "speaking"
  2. VAD + TurnDetector: SilenceHeld (100 ms)   -> send Deepgram Finalize early
     (D-008): the text is worked on during the rest of our silence wait
  3. VAD + TurnDetector: TurnEnded              -> log speech_end, turn_end;
     if finals already cover speech_end: done   -> log stt_final, send text
     otherwise: Finalize again, start a timeout
  4. a final transcript covering speech_end     -> log stt_final;
     arrives (or the timeout fires)                send the turn's text to the page
  5. the turn has words                         -> stream an LLM reply to the page;
                                                   log llm_first_token (D-009)
  6. the reply's first sentence is complete     -> speak it (Aura), the rest at the
                                                   end; audio to the page; the page
                                                   says when sound starts (D-010)
  *. final text arrives during the pause, covering  -> if speculative_start, start
     the end of speech (Finalize at 100 ms, D-014)     the reply hidden; adopt it if
                                                       the turn's text matches (D-013/15)
  *. the caller starts talking while the agent  -> barge-in: stop the reply, the
     has the floor (stricter: 250 ms of speech)    speech and the page at once; keep
                                                   only what was heard (D-011)
"""

import asyncio
import bisect
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from dataclasses import replace as replaced
from datetime import datetime, timezone
from typing import Protocol

from fastapi import WebSocket
from starlette.websockets import WebSocketDisconnect

from clinic_voice import business
from clinic_voice.bargein import echo_score, for_model, heard_text, judge_interruption, words
from clinic_voice.chunker import first_sentence
from clinic_voice.config import Settings
from clinic_voice.latency import Event, LatencyLog
from clinic_voice.llm import LlmError, groq_summary, groq_times
from clinic_voice.pauses import PauseCapper
from clinic_voice.appointments import TZ, Appointments, Refused, day_reason, holiday_name
from clinic_voice.booking import (BookingState, callback_reason, clinic_now, day_from_words, is_no, is_yes, letters_from_words, name_confidence,
                                  time_asked, time_from_words,
                                  offered_days, sayable_name)
from clinic_voice.facts import Facts, plain_messages, read_reply
from clinic_voice.phone import phone_from_words
from clinic_voice.notes import clinic_note
from clinic_voice.prompts import (
    ASK_AGAIN, BUSY_GOODBYE, CALLBACK_NAME_LINE, SURNAME_LINE, CANT_BOOK, FALLBACK_REPLY, GO_AHEAD, GREETING, JUST_TAKEN, MISSED_AGAIN_LINE,
    MISSED_LINE, ONE_PER_CALL, PASSED_ON_LINE, PHONE_AGAIN_LINE, PHONE_LINE, phone_back_line,
    RATE_LIMITED_REPLY, SYSTEM_PROMPT, booked_line, closed_day_line, letters_line, readback_line, spell_line, system_prompt,
)
from clinic_voice.recorder import FrameStats, RecordingTooLong, WavRecorder
from clinic_voice.stt import SttError, Transcript
from clinic_voice.tts import Flushed, TtsError
from clinic_voice.vad import infer_summary
from clinic_voice.turn import SilenceHeld, SpeechResumed, SpeechStarted, TurnConfig, TurnDetector, TurnEnded, words_sound

log = logging.getLogger("clinic_voice")

EXPECTED_SAMPLE_RATE = 16000
STOP_REPORT_WAIT_S = 0.3  # longest a reply waits for the page's "stopped" report (D-019)
EXPECTED_ENCODING = "linear16"
BYTES_PER_SECOND = EXPECTED_SAMPLE_RATE * 2
# One second of 16 kHz 16-bit audio. Real frames are 640 bytes (20 ms);
# anything far bigger is a buggy or hostile client.
MAX_FRAME_BYTES = BYTES_PER_SECOND
# After CloseStream, how long to wait for Deepgram's last words.
FLUSH_TIMEOUT_S = 5.0
# A final "covers" speech_end if it reaches within this much of it.
COVER_TOLERANCE_S = 0.05
MAX_RECONNECTS = 2        # D-039: per call, so a bad network can't run up a bill
AUDIO_KEPT_S = 30.0       # D-039: recent audio kept for a new stream (~1 MB)


def end_summary(end_waits: dict[str, list[int]]) -> dict[str, str]:
    """D-054, for the call summary: per kind of turn end, how many turns
    and the middle wait (ms from speech end to turn end)."""
    return {k: f"{len(v)}@{sorted(v)[len(v) // 2]}ms" for k, v in end_waits.items() if v}

# WebSocket close codes (RFC 6455)
CLOSE_NORMAL = 1000
CLOSE_UNSUPPORTED_DATA = 1003
CLOSE_POLICY_VIOLATION = 1008
CLOSE_TOO_BIG = 1009
CLOSE_INTERNAL_ERROR = 1011

STT_UNAVAILABLE = {"type": "error", "message": "speech service unavailable"}


class SttClient(Protocol):
    """What a session needs from speech-to-text. DeepgramStream fits this;
    so does the fake in the tests, which is the point."""

    async def connect(self) -> None: ...
    async def send_audio(self, frame: bytes) -> None: ...
    async def finalize(self) -> None: ...
    async def finish(self) -> None: ...
    def results(self) -> AsyncIterator[Transcript]: ...
    async def close(self) -> None: ...
    def lag_summary(self) -> dict[str, float]: ...


class LlmClient(Protocol):
    """What a session needs from the LLM. GroqChat fits; so does the test fake."""

    model: str
    last_usage: dict | None
    remaining_tokens: str | None
    last_wait_s: float | None  # D-033
    hedges: int  # D-053: second requests sent after no text by the hedge time
    hedge_wins: dict  # D-053: which request answered, first or second

    def stream(self, messages: list[dict]) -> AsyncIterator[str]: ...


class TtsClient(Protocol):
    """What a session needs from text-to-speech. DeepgramSpeak fits; so does the fake."""

    async def connect(self) -> None: ...
    async def speak(self, text: str) -> None: ...
    async def clear(self) -> None: ...
    def events(self) -> AsyncIterator[bytes | Flushed]: ...
    async def close(self) -> None: ...
    def summary(self) -> dict: ...


class Vad(Protocol):
    """What a session needs from voice activity detection."""

    window_s: float
    infer_ms: list[float]

    def process(self, frame: bytes) -> list[tuple[float, float]]: ...


def parse_control(text: str) -> dict:
    """Parse a JSON control message. Anything malformed becomes {}."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def is_valid_start(message: dict) -> bool:
    text = message.get("text")
    if text is None:
        return False
    data = parse_control(text)
    return (
        data.get("type") == "start"
        and data.get("sample_rate") == EXPECTED_SAMPLE_RATE
        and data.get("encoding") == EXPECTED_ENCODING
    )


@dataclass
class Guess:
    """A hidden reply started on a guess of the caller's words (D-013)."""

    turn: int
    words: list[str]
    gate: asyncio.Event
    task: asyncio.Task


@dataclass
class Suspect:
    """Speech over the agent that may or may not be an interruption (D-019)."""

    caller_turn: int
    agent_turn: int | None
    speech_at_s: float


@dataclass
class WaitingTurn:
    """A turn that has ended but whose final text hasn't arrived yet."""

    number: int
    speech_end_s: float
    timeout: asyncio.Task | None = None
    finals_before: int = 0  # finals received when the turn ended (timeout diagnosis)



# D-022: a wait longer than this means a daily cap, not a per-minute one.
LONG_RATE_LIMIT_S = 60
RATE_LIMITS_IN_ROW_TO_HANG_UP = 3


def failure_line(error: LlmError, in_row: int) -> tuple[str, bool]:
    """What to say when the reply failed, and whether to end the call.
    in_row counts this failure if it is a rate limit."""
    if error.code != "rate_limited":
        return FALLBACK_REPLY, False
    if (error.retry_after_s or 0) > LONG_RATE_LIMIT_S or in_row >= RATE_LIMITS_IN_ROW_TO_HANG_UP:
        return BUSY_GOODBYE, True
    return RATE_LIMITED_REPLY, False


class CallSession:
    def __init__(
        self,
        ws: WebSocket,
        settings: Settings,
        stt: SttClient,
        vad: Vad,
        llm: LlmClient,
        latency: LatencyLog,
        tts: TtsClient | None = None,
        appointments: Appointments | None = None,
        stt_factory: Callable[[], SttClient] | None = None,
    ) -> None:
        self.ws = ws
        self.stt_factory = stt_factory  # D-039: makes a fresh stream for a reconnect
        self.appointments = appointments
        # Booking, shadow mode (D-021): filled from each JSON reply's details.
        self.booking = BookingState(spell_first=settings.spell_first_names)
        today = clinic_now().date()
        self.days = set(offered_days(today))
        self.system = system_prompt(today)
        self.settings = settings
        self.stt = stt
        self.vad = vad
        self.llm = llm
        self.tts = tts
        self.tts_summary: dict = {}
        self.latency = latency
        self.call_id = uuid.uuid4().hex[:8]
        self.client_gone = False
        self.close_code = CLOSE_NORMAL
        self.close_reason = "done"
        self.stats = FrameStats()
        self.recorder: WavRecorder | None = None

        self.detector = TurnDetector(TurnConfig(
            start_threshold=settings.turn_start_threshold,
            end_threshold=settings.turn_end_threshold,
            min_speech_s=settings.turn_min_speech_ms / 1000,
            silence_s=settings.turn_silence_ms / 1000,
            early_s=settings.early_finalize_ms / 1000,
            barge_in_min_speech_s=settings.barge_in_min_speech_ms / 1000,
        ))
        self.turn_number = 0
        self.pause_sound: tuple[float, str] | None = None  # D-054: (pause start, done/more/spell/base)
        self.end_waits: dict[str, list[int]] = {"done": [], "more": [], "spell": [], "base": []}  # D-054: ms
        self.final_texts: list[str] = []  # finals since the last turn was sent
        self.heard_words: list[tuple[str, float]] = []  # D-030: every final word and its confidence
        self.name_conf: float | None = None             # D-030: how sure Deepgram was of the name
        self.latest_interim = ""
        self.finals_cover_s = 0.0  # audio time the final text reaches so far
        self.interim_cover_s = 0.0  # D-039: audio time the latest live text reaches
        self.answered_until_s = 0.0  # D-039: text for audio before this belongs to a missed turn
        self.stt_behind = 0          # D-039: turns answered "missed that" (Deepgram behind)
        self.missed_in_row = 0
        self.late_dropped = 0        # D-039: late pieces of text dropped (belonged to a missed turn)
        self.recent_audio: deque[tuple[float, bytes]] = deque()  # D-039: (end_s, frame)
        self.reconnect: tuple[float, SttClient, asyncio.Task] | None = None  # resume_s, stream, connect
        self.stt_offset_s = 0.0      # D-039: call time where the current stream's audio starts
        self.stt_reconnects = 0
        self.closed_asked = None     # D-040: a closed day the caller named this turn
        self.callback_reason = None  # D-043: "cancel" or "move": the latest said up to the call-back line
        self.callback_saved = None   # D-043: the Callback written when the call ended
        self.callback_turn = None    # D-043: the turn the call-back line was said (its words stand)
        self.callback_name_asked = False  # D-043 step 2: asked once
        self.callback_passed_on = False   # D-043 step 2: "passed that on" said once
        self.reconnect_tries = 0     # D-039: failed ones count too, toward MAX_RECONNECTS
        self.resent_s = 0.0
        self.finals_n = 0          # finals received this call
        self.last_final_at = 0.0   # when the latest final arrived (monotonic)
        self.early_finalizes = 0
        self.waiting: WaitingTurn | None = None
        # Conversation for the LLM: alternating user / assistant messages.
        self.history: list[dict] = []
        self.reply_task: asyncio.Task | None = None
        self.replies_cancelled = 0
        # Speech (D-010). One entry per Flush still owed by Deepgram, in
        # order: the turn its audio belongs to.
        self.speech_queue: deque[int] = deque()
        self.speech_task: asyncio.Task | None = None
        self.audio_turns: set[int] = set()     # turns whose audio has started flowing
        self.played_turns: set[int] = set()    # turns the page said started playing
        self.agent_playing = False             # per the page's playback reports
        self.speech_during_playback = 0        # echo check: turns that began while the agent spoke
        # Barge-in (D-011)
        self.reply_turn: int | None = None     # turn of the agent's current reply (0 = greeting)
        self.reply_index: dict[int, int] = {}  # turn -> index of its reply in history
        self.spoken: dict[int, list[dict]] = {}  # turn -> chunks sent to speech, in order
        self.last_audio_turn: int | None = None
        self.reply_after_stop: tuple[int, str] | None = None  # caller turn, text: waits for the stop report
        self.stop_wait: asyncio.Task | None = None
        self.pending_stop: tuple[int, int] | None = None  # (agent turn, caller turn) awaiting page report
        self.barge_context: dict[int, str] = {}  # caller turn -> what the agent was saying
        self.barge_ins = 0
        self.empty_retries = 0
        self.groq_times: list[dict] = []  # D-033: per reply, ms only
        self.code_times = 0  # turns where code filled the time the model left blank (D-034)
        self.code_answers = 0  # D-052: turns answering code's own question, no Groq request
        self.code_dates = 0  # turns where code filled the day the model left blank (D-023)
        self.told_one_per_call = False  # D-025
        self.plain_fallbacks = 0  # JSON replies Groq rejected, asked again in plain text (D-021)
        self.rate_limits = 0           # replies Groq refused with a rate limit (D-022)
        self.rate_limits_in_row = 0
        self.ending: int | None = None  # the turn of the busy goodbye: no more replies
        self.goodbye_played = asyncio.Event()
        self.hang_up = asyncio.Event()  # set: end the call (D-022)
        self.hang_up_task: asyncio.Task | None = None
        self.pauses = PauseCapper(EXPECTED_SAMPLE_RATE, settings.tts_max_pause_ms, settings.tts_max_lead_ms)
        self.pause_turn: int | None = None  # the reply the pause filter is working on
        self.mic_live = asyncio.Event()  # enough caller audio has arrived to greet (D-016)
        self.greet_task: asyncio.Task | None = None
        # Speculative start (D-013): one hidden reply at most, for the turn in progress.
        self.guess: Guess | None = None
        self.guesses = {"started": 0, "adopted": 0, "mismatched": 0, "resumed": 0}
        self.suspect: Suspect | None = None   # echo guard: decision pending (D-019)
        self.ignored_turns: set[int] = set()  # echo or noise: no reply, not in history
        self.rejected = {"echo": 0, "noise": 0}
        self.untimed_turns: set[int] = set()   # fixed lines, not model replies: kept out of latency stats
        # Timeline: for each frame, (audio seconds received so far, server
        # clock when it arrived). Converts the detector's audio time into
        # the clock the latency log uses.
        self._audio_end_s: list[float] = []
        self._arrived_at: list[float] = []

    async def run(self) -> None:
        # Connect to Deepgram first: if it is down, fail before creating files.
        # Speech connects at the same time (both take ~1 s); it may fail on
        # its own, and then the call carries on as text.
        tts_connect = asyncio.create_task(self._connect_tts())
        try:
            await self.stt.connect()
        except SttError as e:
            log.error("stt connect failed: %s", e)  # real reason: server log only
            await self._send(STT_UNAVAILABLE)      # browser gets a generic message
            tts_connect.cancel()
            await asyncio.gather(tts_connect, return_exceptions=True)
            if self.tts:
                await self.tts.close()
            await self.ws.close(code=CLOSE_INTERNAL_ERROR)
            return
        await tts_connect

        # Server picks the filename: never build a path from client input.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self.settings.recordings_dir / f"{stamp}-{self.call_id}.wav"
        self.recorder = WavRecorder(path, EXPECTED_SAMPLE_RATE, self.settings.max_recording_seconds)

        audio = asyncio.create_task(self._pump_audio())
        transcripts = asyncio.create_task(self._pump_transcripts())
        if self.tts:
            self.speech_task = asyncio.create_task(self._pump_speech())
        self.greet_task = asyncio.create_task(self._greet_when_mic_live())
        try:
            # Wait for WHICHEVER loop ends first. Normally the audio loop
            # (caller pressed stop or hung up). If the transcript loop ends
            # first, Deepgram failed mid-call: stop now, don't keep taking
            # audio nobody is transcribing.
            hang = asyncio.create_task(self.hang_up.wait())
            done, _ = await asyncio.wait({audio, transcripts, hang}, return_when=asyncio.FIRST_COMPLETED)
            if hang in done:
                pass  # the agent ended the call (D-022): no last words to wait for
            elif transcripts in done:
                transcripts.result()  # re-raises SttError if Deepgram dropped
                raise SttError("deepgram closed the stream early")
            else:
                audio.result()            # re-raises anything unexpected (or SttError from send)
                await self.stt.finish()   # "no more audio": Deepgram flushes last words
                await asyncio.wait_for(transcripts, FLUSH_TIMEOUT_S)
        except SttError as e:
            log.error("stt failed mid-call: %s", e)
            self.close_code, self.close_reason = CLOSE_INTERNAL_ERROR, "speech service unavailable"
            await self._send(STT_UNAVAILABLE)
        except TimeoutError:
            log.warning("stt did not flush within %.0f s", FLUSH_TIMEOUT_S)
        finally:
            # Whatever happened: stop both loops and any turn timeout, close
            # Deepgram (stops billing), finish the WAV header, log the numbers.
            pending = [audio, transcripts, hang]
            if self.hang_up_task:
                pending.append(self.hang_up_task)
            if self.waiting and self.waiting.timeout:
                pending.append(self.waiting.timeout)
            if self.reply_task:
                pending.append(self.reply_task)
            if self.guess:
                pending.append(self.guess.task)
            pending.append(self.greet_task)
            if self.stop_wait:
                pending.append(self.stop_wait)
            if self.speech_task:
                pending.append(self.speech_task)
            if self.reconnect:  # D-039: a new stream still connecting
                pending.append(self.reconnect[2])
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if self.reconnect:
                await self.reconnect[1].close()
            await self.stt.close()
            if self.tts:
                self.tts_summary = self.tts.summary()
                await self.tts.close()  # stops billing
            self.recorder.close()
            log.info(
                "call ended id=%s path=%s audio_s=%.2f turns=%d early_finalizes=%d replies_cancelled=%d "
                "booking=%s barge_ins=%d rejected=%s empty_retries=%d plain_fallbacks=%d code_dates=%d code_times=%d code_answers=%d ends=%s rate_limits=%d hedges=%d hedge_wins=%s stt_behind=%d late_dropped=%d stt_reconnects=%d resent_s=%.1f groq=%s pauses=%s speech_during_playback=%d speculation=%s frames=%s stt=%s tts=%s vad_infer_ms=%s close=%s",
                self.call_id, path, self.recorder.seconds, self.turn_number,
                self.early_finalizes, self.replies_cancelled, self.booking.summary(), self.barge_ins, self.rejected, self.empty_retries, self.plain_fallbacks, self.code_dates, self.code_times, self.code_answers, end_summary(self.end_waits), self.rate_limits, self.llm.hedges, self.llm.hedge_wins, self.stt_behind, self.late_dropped, self.stt_reconnects, self.resent_s, groq_summary(self.groq_times), self.pauses.summary(), self.speech_during_playback, self.guesses,
                self.stats.summary(), self.stt.lag_summary(), self.tts_summary or "off",
                infer_summary(self.vad.infer_ms), self.close_reason,
            )
            self._save_callback()
            self._write_eval_state()

        if not self.client_gone:
            await self.ws.close(code=self.close_code, reason=self.close_reason)

    def _save_callback(self) -> None:
        """D-043: the agent promised a call-back: write it down for the clinic
        team, with whatever is known, even if the caller hung up early."""
        b = self.booking
        if not b.callback or self.appointments is None:
            return
        try:
            cb = self.appointments.add_callback(self.callback_reason or "other", b.name, b.date, b.time,
                                                b.spelling_codes()[0], clinic_now())
        except Exception as e:  # the call is over: never let this break the teardown
            log.error("callback save failed: %s", type(e).__name__)
            return
        self.callback_saved = cb
        log.info("callback saved id=%d reason=%s name=%s day=%s time=%s", cb.id, cb.reason,
                 cb.name is not None, cb.day is not None, cb.at is not None)   # codes only

    def _write_eval_state(self) -> None:
        """Scripted eval only (EVAL_STATE_PATH set, D-021): the final checklist,
        details included, so the runner can score it. Eval callers are made up;
        normal calls never write this."""
        path = self.settings.eval_state_path
        if not path:
            return
        b = self.booking
        voice = self.tts.summary() if self.tts else self.tts_summary
        row = {"call_id": self.call_id, "name": b.name,
               "date": b.date.isoformat() if b.date else None,
               "time": b.time.strftime("%H:%M") if b.time else None,
               "check": b.last_check, "facts": b.facts, "booked": b.booked is not None,
               "name_conf": self.name_conf,  # D-030
               "spelled": b.spelling_codes()[0],  # D-036
               "first_spelled": b.spelling_codes()[1],  # D-042
               "phone": b.phone_result,   # D-046 step 3: "given"/"missing"/None, never the digits
               "groq_times": self.groq_times,  # D-033: ms only
               "hedges": self.llm.hedges, "hedge_wins": self.llm.hedge_wins,  # D-053
               "voice_hedges": voice.get("hedges", 0),  # D-056
               "voice_hedge_wins": voice.get("hedge_wins", {"first": 0, "second": 0}),
               "end_waits": self.end_waits,  # D-054: ms from speech end to turn end, by kind
               "stt_behind": self.stt_behind,          # D-039
               "stt_reconnects": self.stt_reconnects,  # D-039
               # D-043: the call-back request written for the clinic team
               "callback_saved": {"reason": cb.reason, "name": cb.name,
                                  "date": cb.day.isoformat() if cb.day else None,
                                  "time": cb.at.strftime("%H:%M") if cb.at else None}
               if (cb := self.callback_saved) else None,
               # D-026: what code actually booked (the details may change after)
               "booked_slot": {"name": b.booked[0], "date": b.booked[1].isoformat(),
                               "time": b.booked[2].strftime("%H:%M"), "service": b.booked[3]} if b.booked else None}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    # --- audio in ---------------------------------------------------------

    async def _pump_audio(self) -> None:
        while True:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                self.client_gone = True
                return
            frame = message.get("bytes")
            if frame is not None:
                if len(frame) % 2 or len(frame) > MAX_FRAME_BYTES:
                    self.close_code, self.close_reason = CLOSE_UNSUPPORTED_DATA, "bad frame size"
                    return
                try:
                    self.recorder.write(frame)
                except RecordingTooLong:
                    self.close_code, self.close_reason = CLOSE_TOO_BIG, "recording too long"
                    return
                self.stats.on_frame()
                self._note_arrival(len(frame))
                if self._audio_end_s[-1] * 1000 >= self.settings.greet_after_audio_ms:
                    self.mic_live.set()
                if self.reconnect and self.reconnect[2].done():
                    await self._switch_stream()  # D-039: between frames, so nothing is lost
                await self.stt.send_audio(frame)  # Deepgram first: it's the slow path
                self._keep_audio(frame)
                for window_end_s, prob in self.vad.process(frame):
                    self.detector.agent_has_floor = self._agent_has_floor()
                    event = self.detector.feed(prob, window_end_s, self.vad.window_s)
                    if isinstance(event, SpeechStarted):
                        await self._on_speech_started(event)
                    elif isinstance(event, SilenceHeld):
                        self.early_finalizes += 1
                        await self.stt.finalize()  # get text DURING the wait (D-008)
                    elif isinstance(event, SpeechResumed):
                        if self.guess:  # it was a pause: the guess is stale
                            self.guesses["resumed"] += 1
                            self._drop_guess()
                    elif isinstance(event, TurnEnded):
                        await self._on_turn_ended(event)
            elif message.get("text") is not None:
                control = parse_control(message["text"])
                kind = control.get("type")
                if kind == "stop":
                    return
                if kind == "playback_started":
                    self._on_playback_started(control.get("turn"))
                elif kind == "playback_ended":
                    self._on_playback_ended(control.get("turn"))
                elif kind == "playback_stopped":
                    await self._on_playback_stopped(control.get("turn"), control.get("played_ms"))

    def _note_arrival(self, frame_bytes: int) -> None:
        received = self._audio_end_s[-1] if self._audio_end_s else 0.0
        self._audio_end_s.append(received + frame_bytes / BYTES_PER_SECOND)
        self._arrived_at.append(time.monotonic())

    def _clock_at(self, audio_s: float) -> float:
        """Server clock time when the audio at `audio_s` reached us."""
        i = bisect.bisect_left(self._audio_end_s, audio_s - 1e-6)
        return self._arrived_at[min(i, len(self._arrived_at) - 1)]

    # --- turns ------------------------------------------------------------

    async def _on_speech_started(self, event: SpeechStarted) -> None:
        if self.agent_playing:
            self.speech_during_playback += 1
        if self._agent_has_floor():
            if self.settings.echo_guard:
                await self._suspect(event.at_s)
            else:
                await self._barge_in(self.turn_number + 1, event.at_s)
        self.turn_number += 1
        await self._send({"type": "vad", "speaking": True, "turn": self.turn_number})

    async def _on_turn_ended(self, event: TurnEnded) -> None:
        n = self.turn_number
        # speech_end is in the past (we needed the silence to know), so it
        # is logged at the clock time that audio arrived, not now.
        self.latency.mark(self.call_id, n, Event.SPEECH_END, at=self._clock_at(event.speech_end_s))
        self.latency.mark(self.call_id, n, Event.TURN_END)
        sound = self.pause_sound
        kind = sound[1] if sound and abs(sound[0] - event.speech_end_s) < 1e-6 else "base"
        self.pause_sound = None
        self.end_waits[kind].append(round((event.decided_at_s - event.speech_end_s) * 1000))
        log.info("turn %d end=%s wait=%dms", n, kind, round(event.wait_s * 1000))  # D-054: codes only
        await self._send({"type": "vad", "speaking": False, "turn": n})

        if self.waiting:  # previous turn still has no text: stop waiting for it
            await self._complete_turn(reason="next turn ended")
        self.waiting = WaitingTurn(number=n, speech_end_s=event.speech_end_s, finals_before=self.finals_n)
        if self._covered(event.speech_end_s):
            # The early Finalize already brought the text back: no waiting.
            await self._complete_turn(reason="already final")
            return
        self.waiting.timeout = asyncio.create_task(self._finalize_timeout(n))
        await self.stt.finalize()  # "give me final text for everything so far"

    async def _finalize_timeout(self, number: int) -> None:
        await asyncio.sleep(self.settings.finalize_timeout_ms / 1000)
        if self.waiting and self.waiting.number == number:
            w = self.waiting
            sent_s = self._audio_end_s[-1] if self._audio_end_s else 0.0
            # Numbers only: where speech ended, how far final text reached,
            # how much audio Deepgram had, and whether any final came at all.
            log.warning(
                "turn %d: no final text within %d ms (speech_end=%.2fs finals_cover=%.2fs audio_sent=%.2fs "
                "finals_since_turn_end=%d last_final_ago=%dms)",
                number, self.settings.finalize_timeout_ms, w.speech_end_s, self.finals_cover_s, sent_s,
                self.finals_n - w.finals_before, (time.monotonic() - self.last_final_at) * 1000)
            await self._complete_turn(reason="timeout")

    async def _complete_turn(self, reason: str) -> None:
        turn, self.waiting = self.waiting, None
        if turn.timeout and turn.timeout is not asyncio.current_task():
            turn.timeout.cancel()
        reached_s = max(self.finals_cover_s, self.interim_cover_s if self.latest_interim else 0.0)
        behind_s = turn.speech_end_s - reached_s
        # A turn ended on a final already reaches the end: only a timeout can be behind.
        behind = self.settings.stt_behind_s > 0 and behind_s > self.settings.stt_behind_s
        parts = list(self.final_texts)
        if reason not in ("final", "already final") and self.latest_interim:
            parts.append(self.latest_interim)  # best guess when no final came
        self.final_texts.clear()
        self.latest_interim = ""
        text = " ".join(parts)

        self.latency.mark(self.call_id, turn.number, Event.STT_FINAL)
        # Log length only, never the words: callers to a clinic say names,
        # dates of birth and symptoms. Logs are not the place for that.
        log.info("turn %d complete via %s, %d chars", turn.number, reason, len(text))
        if self.suspect and self.suspect.caller_turn == turn.number:
            await self._decide(text, final=True)
        if turn.number in self.ignored_turns:
            # Echo or noise (D-019): no reply, and it never enters history.
            self.ignored_turns.discard(turn.number)
            self._drop_guess()
            await self._send({"type": "turn", "turn": turn.number, "text": text, "ignored": True})
            return
        interrupted = turn.number in self.barge_context
        if interrupted:
            # Only a number is logged: how much of what the caller "said" was
            # the agent's own words. High = the agent heard itself (echo).
            log.info("turn %d interrupted the agent; echo_score=%.2f",
                     turn.number, echo_score(text, self.barge_context.pop(turn.number)))
        await self._send({"type": "turn", "turn": turn.number, "text": text})
        if self.ending is not None:
            self._drop_guess()  # saying goodbye: nothing more goes to Groq (D-022)
            return
        if behind:
            # D-039: Deepgram's text stops short of where the caller stopped
            # (it fell behind, or stalled). Half a sentence, or text from
            # earlier, would get a confident wrong reply: ask instead.
            self._drop_guess()
            self.answered_until_s = turn.speech_end_s
            self.stt_behind += 1
            self.missed_in_row += 1
            log.info("turn %d stt behind by %d ms; asked to repeat (%d in a row)",
                     turn.number, behind_s * 1000, self.missed_in_row)
            self._start_reconnect(turn.speech_end_s)
            await self._code_line(turn.number, MISSED_LINE if self.missed_in_row == 1 else MISSED_AGAIN_LINE)
            return
        self.missed_in_row = 0
        guess, self.guess = self.guess, None
        if self.settings.echo_guard and self.pending_stop and self.pending_stop[1] == turn.number and text.strip():
            # The page hasn't said yet how much of the agent was heard. The
            # model must be told it was interrupted, so wait for that report
            # (D-019: with the echo guard, the stop can come this late).
            if guess:
                guess.task.cancel()
            self.reply_after_stop = (turn.number, text)
            self.stop_wait = asyncio.create_task(self._reply_without_stop_report())
            return
        if guess and guess.turn == turn.number and text.strip() and words(text) == guess.words:
            self.guesses["adopted"] += 1
            await self._start_reply(turn.number, text, task=guess.task, gate=guess.gate)
            return
        if guess:
            self.guesses["mismatched"] += 1
            guess.task.cancel()
        if text.strip():
            await self._start_reply(turn.number, text)
        elif interrupted:
            # The agent stopped for a sound with no words: hand the floor
            # back out loud rather than leave the caller in silence.
            await self._go_ahead(turn.number)

    # --- replies (D-009) --------------------------------------------------

    def _pick_pause_wait(self) -> None:
        """D-054: a final arrived. If the caller is mid-pause and the finals
        cover everything they said, the words choose this pause's silence
        wait: shorter if they sound finished, longer if they trail off, the
        usual wait otherwise. An answer to code's spelling or phone question
        has its own wait (D-055), whatever the words."""
        pause_s = self.detector.pause_started_s
        if pause_s is None or not self._covered(pause_s):
            return
        s = self.settings
        if self.booking.spelling_answered() or self.booking.phone_answered():
            kind, ms = "spell", s.turn_spell_ms
        else:
            sound = words_sound(" ".join(self.final_texts))
            kind, ms = {"done": ("done", s.turn_done_ms),
                        "more": ("more", s.turn_more_ms)}.get(sound, ("base", s.turn_silence_ms))
        self.detector.set_pause_wait(ms / 1000)
        self.pause_sound = (pause_s, kind)

    def _maybe_start_guess(self) -> None:
        """A final arrived. If the caller is mid-pause and the finals now
        cover everything they said, start a hidden reply on that exact text
        (D-015). Live (interim) text is never used: it arrives too late to
        be complete (D-013 follow-up)."""
        pause_s = self.detector.pause_started_s
        if (not self.settings.speculative_start or self.ending is not None or self.guess or self.waiting or self.suspect or self.ignored_turns or self.pending_stop
                or self.booking.owns_answer()   # D-052: code answers this turn; nothing goes to Groq
                or pause_s is None or not self._covered(pause_s)):
            return
        guess_text = " ".join(self.final_texts).strip()
        if not guess_text:
            return
        # Same window as a normal reply: the last 2N-1 entries ending with the
        # caller. (Slicing history by 2N-2 first broke at N=1: [-0:] is ALL.)
        with_caller = [*self.history, {"role": "user", "content": guess_text}]
        messages = self._with_note([{"role": "system", "content": self.system},
                                    *for_model(with_caller[-(2 * self.settings.llm_history_turns - 1):],
                                               style=self._history_style())])
        gate = asyncio.Event()
        n = self.turn_number
        self.guess = Guess(n, words(guess_text), gate,
                           asyncio.create_task(self._reply(n, messages=messages, gate=gate)))
        self.guesses["started"] += 1

    def _with_note(self, messages: list[dict]) -> list[dict]:
        """Add the clinic note (D-024) as the last message: what code knows,
        what is still needed, free times. Built fresh for each request and
        never kept in history."""
        if not self.settings.clinic_note:
            return messages
        caller_text = self._caller_text(messages)
        now = clinic_now()
        note = clinic_note(self.booking, caller_text, now.date(), self.days, self.appointments, now)
        if "closed today" in note:
            log.info("note closed_today")  # D-028: a code, never words
        return [*messages, {"role": "system", "content": note}]

    def _drop_guess(self) -> None:
        if self.guess:
            self.guess.task.cancel()
            self.guess = None

    async def _start_reply(self, number: int, text: str, task=None, gate=None) -> None:
        if self.reply_task and not self.reply_task.done():
            # One reply at a time: the caller has moved on, so the old
            # answer is stale. (Stopping it the moment the caller STARTS
            # talking is step 7; here it stops when their new turn ends.)
            self.reply_task.cancel()
            self.replies_cancelled += 1
            log.info("turn %d: previous reply cancelled by a new turn", number)
        await self._stop_speech()
        self.history.append({"role": "user", "content": text})  # the final text, even for a guess
        self.reply_turn = number
        if task:  # an adopted guess: let it out
            self.reply_task = task
            gate.set()
        elif self.booking.owns_answer() and self.appointments is not None:
            self.reply_task = asyncio.create_task(self._code_answer(number, text))
        else:
            self.reply_task = asyncio.create_task(self._reply(number))

    async def _code_answer(self, number: int, text: str) -> None:
        """D-052: the caller answered code's own question (surname, spelling,
        letters, phone number): code reads it and speaks its next line at
        once, with no Groq request. If code has nothing to say, the model
        answers as usual, but this turn's details stay code's."""
        self._take_facts(number, Facts(), "code", text)
        line = self._booking_step(number, Facts(), text)
        if line is None:
            log.info("turn %d code answer: nothing to say; model replies", number)
            await self._reply(number, code_took=True)
            return
        self.code_answers += 1
        log.info("turn %d code answer: no model", number)
        self._add_reply(number, line)
        await self._send({"type": "reply_done", "turn": number, "text": line, "by": "code"})
        self.latency.mark(self.call_id, number, Event.FIRST_SENTENCE)
        await self._say(number, line)

    async def _reply(self, number: int, messages=None, gate: asyncio.Event | None = None,
                     code_took: bool = False) -> None:
        """Stream one reply. With a gate (a guess, D-013) it runs hidden: it
        may read the model's first piece, then waits until adopted before
        doing anything anyone can see. If never adopted it is cancelled."""
        if messages is None:
            # Last N caller turns and the replies between them; always starts
            # with a caller message (2N-1 entries, since history ends on the caller).
            recent = self.history[-(2 * self.settings.llm_history_turns - 1):]
            messages = self._with_note([{"role": "system", "content": self.system},
                                        *for_model(recent, style=self._history_style())])
        parts: list[str] = []
        unspoken = ""          # reply text not yet sent to speech
        spoke_first = False
        facts, facts_status = Facts(), "missing"
        first_token_at = None   # when the model's first piece came (a JSON reply is read whole)
        facts_taken = False
        by_code = False         # D-025: code's own sentence was said instead of the model's
        caller_text = self._caller_text(messages)

        async def show(piece: str) -> None:
            """A piece of the spoken reply (the booking details never get here)."""
            nonlocal unspoken, spoke_first
            if not parts:
                first_at = first_token_at or time.monotonic()
                if gate:
                    await gate.wait()  # hidden until adopted
                # When the token really came: for an adopted guess, that
                # is before the turn ended. That gap is the gain.
                self.latency.mark(self.call_id, number, Event.LLM_FIRST_TOKEN, at=first_at)
            parts.append(piece)
            await self._send({"type": "reply_delta", "turn": number, "text": piece})
            unspoken += piece
            if not spoke_first and (split := first_sentence(unspoken)):
                # Speak sentence 1 now, while the LLM writes the rest.
                sentence, unspoken = split
                spoke_first = True
                self.latency.mark(self.call_id, number, Event.FIRST_SENTENCE)
                await self._say(number, sentence)

        try:
            plain = False  # the fallback request: no reply format (D-021)
            for attempt in (1, 2):
                # A JSON reply (D-021) comes from Groq in one piece: read it
                # whole, speak only "answer". Plain text still streams.
                raw, as_json = "", None
                try:
                    async for piece in self.llm.stream(messages, plain=plain):
                        raw += piece
                        if first_token_at is None and raw.strip():
                            first_token_at = time.monotonic()
                        if as_json is None and raw.strip():
                            as_json = raw.lstrip().startswith("{")
                            if not as_json:
                                await show(raw)
                        elif as_json is False:
                            await show(piece)
                except LlmError as e:
                    # Groq rejects 0-25% of JSON replies per run even in
                    # strict mode (D-021). Ask again as plain text: nothing
                    # for Groq to check, so the caller always gets an answer;
                    # this turn adds no details (earlier ones are kept).
                    if e.code != "json_validate_failed" or attempt == 2 or parts:
                        raise
                    self.plain_fallbacks += 1
                    self.booking.count("invalid")
                    log.warning("turn %d: Groq rejected the JSON; asking again in plain text", number)
                    messages, plain = plain_messages(messages, SYSTEM_PROMPT), True
                    continue
                if as_json:
                    answer, facts, facts_status = read_reply(raw, self.days)
                    if answer:
                        if gate:
                            await gate.wait()  # a hidden reply decides nothing: it can never book (D-025)
                        if not code_took:   # D-052: code already read this turn
                            self._take_facts(number, facts, facts_status, caller_text)
                            if said := self._booking_step(number, facts, caller_text, answer):
                                answer, by_code = said, True
                        facts_taken = True
                        await show(answer)
                else:
                    # A plain fallback was asked for plain text: not "missing".
                    facts, facts_status = Facts(), "fallback" if plain else "missing"
                if "".join(parts).strip() or attempt == 2:
                    break
                # Empty reply (seen live, cause unknown): ask once more before
                # the fallback, which would sound like we misheard (D-017).
                self.empty_retries += 1
                log.warning("turn %d: empty reply; asking again", number)
        except LlmError as e:
            if gate:
                await gate.wait()  # a failed guess speaks only if adopted
            log.error("turn %d: reply failed: %s", number, e)
            self._drop_unanswered_readback(number)
            if e.code == "rate_limited":
                self.rate_limits += 1
                self.rate_limits_in_row += 1
            text, end_call = failure_line(e, self.rate_limits_in_row)
            if end_call:
                self.ending = number  # from now on nothing goes to Groq
            self._add_reply(number, text)
            await self._send({"type": "reply_error", "turn": number, "text": text})
            await self._say(number, text)
            if end_call:
                self.hang_up_task = asyncio.create_task(self._hang_up_after_goodbye())
            return
        except asyncio.CancelledError:
            if gate and not gate.is_set():
                raise  # a discarded guess: nobody saw it, nothing to keep
            # Keep only whole sentences already sent to speech: a half-written
            # fragment in history makes the model write fragments (D-011).
            said = " ".join(c["text"] for c in self.spoken.get(number, []))
            if said:
                self._add_reply(number, said)
            raise

        if gate:
            await gate.wait()  # an empty guess: nothing seen yet either
        # Everything after sentence 1 goes in ONE more Flush (20 a minute max).
        if unspoken.strip():
            if not spoke_first:  # the whole reply was one sentence
                self.latency.mark(self.call_id, number, Event.FIRST_SENTENCE)
            await self._say(number, unspoken.strip())

        reply = "".join(parts).strip()
        if not reply:
            # Never leave the caller in silence (seen live, D-011).
            log.warning("turn %d: model returned an empty reply; using the fallback", number)
            reply = FALLBACK_REPLY
            self.latency.mark(self.call_id, number, Event.FIRST_SENTENCE)
            await self._say(number, reply)
        self.rate_limits_in_row = 0
        if not facts_taken and not code_took:
            self._drop_unanswered_readback(number)
            self._take_facts(number, facts, facts_status, caller_text)
        self._add_reply(number, reply)  # after: it records what code knows now
        usage = self.llm.last_usage or {}
        times = groq_times(usage, self.llm.last_wait_s)  # D-033
        self.groq_times.append(times)
        log.info(
            "turn %d reply %d chars, tokens in=%s out=%s, tpm_remaining=%s; groq_ms %s",
            number, len(reply), usage.get("prompt_tokens"), usage.get("completion_tokens"),
            self.llm.remaining_tokens, " ".join(f"{k}={'none' if v is None else v}" for k, v in times.items()),
        )
        done = {"type": "reply_done", "turn": number, "text": reply}
        if by_code:
            done["by"] = "code"  # the eval flags "booked" only in the model's replies
        await self._send(done)

    @staticmethod
    def _caller_text(messages: list[dict]) -> str:
        """The caller's own words for this turn: the last thing they said."""
        return next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

    def _booking_step(self, number: int, facts: Facts, caller_text: str, answer: str = "") -> str | None:
        """D-025: what code says instead of the model's answer, or None.
        The model proposes; code reads back, books and confirms. Logs say
        what happened, never the details."""
        b = self.booking
        if self.appointments is None:
            return None
        now_details = b.details()
        said_callback = "call you back" in answer.lower()
        # D-028: the caller wants an existing booking changed. Not while a
        # read-back waits: then they are answering OUR read-back (addendum).
        if said_callback and not b.callback and not b.pending:
            b.callback = True
            self.callback_turn = number
            if b.spell_word == -1:
                b.spell_first = False   # D-043: surname only; the team finds a booking by surname and day
            log.info("turn %d callback=1", number)
        if b.booked:
            if now_details and now_details[1:] != b.booked[1:] and not self.told_one_per_call:
                self.told_one_per_call = True
                return ONE_PER_CALL
            return None
        if b.callback:
            return self._callback_step(number)   # D-028: no read-back or booking after the call-back line
        if self.closed_asked and not b.pending:
            now = clinic_now()
            next_open = next((d for d in sorted(self.days)
                              if d > self.closed_asked and self.appointments.free_slots(d, now, b.chosen())), None)
            log.info("turn %d closed day: code offers the next open day", number)
            return closed_day_line(self.closed_asked, next_open, holiday_name(self.closed_asked))
        if b.pending:
            if said_callback and now_details == b.pending:
                # Same details plus a call-back line: book nothing this turn.
                b.declined, b.pending = b.pending, None
                log.info("turn %d readback dropped: callback line", number)
                return None
            if now_details == b.pending and facts.readback == "yes" and is_yes(caller_text):
                return self._book(number)
            changed = now_details != b.pending
            if changed or facts.readback == "no" or is_no(caller_text):
                log.info("turn %d readback declined; changed=%s", number, changed)
                if not changed:
                    b.declined = b.pending  # not read back again unless something changes
                b.pending = None
            elif not b.asked_again:
                b.asked_again = True
                log.info("turn %d readback unclear; asking again", number)
                return ASK_AGAIN
            else:
                log.info("turn %d readback unclear twice; dropped", number)
                b.declined, b.pending = b.pending, None
                return None
        if (now_details and now_details != b.declined and b.last_check == "free"
                and sayable_name(b.name)):
            if b.candidate and self.settings.spell_names:
                # D-038: the spelling changes the heard name: say it back first.
                log.info("turn %d letters said back", number)
                return letters_line(b.candidate.split()[b.spell_word])
            if b.spelled is None and self.settings.spell_names:
                # D-036: a name can sound right and be spelled wrong; the
                # read-back can't catch that, so ask for the letters first.
                b.spell_asked += 1
                first = b.spell_word == 0   # D-042: the surname is done; now the first name
                log.info("turn %d %sspelling asked (%d)", number, "first name " if first else "", b.spell_asked)
                return spell_line(b.name, again=b.spell_asked > 1, first=first)
            if business.BUSINESS.needs_phone and b.phone_result is None:
                # D-046 step 3: code asks for the number, says it back, and
                # gives up after two tries (the booking goes ahead without it).
                if b.phone_candidate:
                    log.info("turn %d phone said back", number)
                    return phone_back_line(b.phone_candidate)
                b.phone_asked += 1
                log.info("turn %d phone asked (%d)", number, b.phone_asked)
                return PHONE_AGAIN_LINE if b.phone_asked > 1 else PHONE_LINE
            b.pending, b.asked_again = now_details, False
            log.info("turn %d readback", number)
            return readback_line(*now_details)   # D-046 step 2: with the service
        return None

    def _callback_step(self, number: int) -> str | None:
        """D-043 step 2: after the call-back line (its own turn left to the
        model), get the name right for the team: ask for it once, spell the
        surname (D-036/D-038 rules), then say it was passed on, once."""
        b = self.booking
        if not self.settings.callback_name or number == self.callback_turn:
            return None
        spell = self.settings.spell_names
        if b.candidate and spell:
            log.info("turn %d letters said back", number)
            return letters_line(b.candidate.split()[b.spell_word])
        if b.name is None:
            if self.callback_name_asked:
                return None     # asked once: callers being sent elsewhere aren't pressed
            self.callback_name_asked = True
            log.info("turn %d callback name asked", number)
            return CALLBACK_NAME_LINE
        if b.needs_surname():
            # D-050: one word may be two run together; ask before spelling.
            b.surname_asked = True
            log.info("turn %d surname asked", number)
            return SURNAME_LINE
        if spell and b.spelled is None:
            b.spell_asked += 1
            log.info("turn %d spelling asked (%d)", number, b.spell_asked)
            # a first-name step already under way when the call-back came stays one
            return spell_line(b.name, again=b.spell_asked > 1, first=b.spell_word == 0)
        if not self.callback_passed_on:
            self.callback_passed_on = True
            log.info("turn %d callback passed on", number)
            return PASSED_ON_LINE
        return None

    def _drop_unanswered_readback(self, number: int) -> None:
        """D-025 addendum: code never saw this turn's answer to its read-back
        (plain fallback, failed or empty reply), so a later "yes" can't be to
        it. The details are read back again on a later checked turn."""
        if self.booking.pending:
            self.booking.pending = None
            log.info("turn %d readback dropped: no details", number)

    def _book(self, number: int) -> str:
        b = self.booking
        name, day, at, service = b.pending
        b.pending = None
        try:
            self.appointments.book(datetime.combine(day, at, tzinfo=TZ), name, clinic_now(),
                                   business.BUSINESS.service(service), b.phone)
        except Refused as e:
            b.last_check = e.reason
            log.info("turn %d booking refused: %s", number, e.reason)
            return JUST_TAKEN if e.reason == "taken" else CANT_BOOK
        b.booked = (name, day, at, service)
        log.info("turn %d booked", number)
        return booked_line(day, at, service)

    def _take_facts(self, number: int, facts: Facts, status: str, caller_text: str = "") -> None:
        """Shadow mode (D-021): fill the checklist from the reply's details and
        check the slot against the calendar. Changes nothing the caller hears."""
        if status not in ("fallback", "code"):  # rejection already counted; D-052: no model reply
            self.booking.count(status)
        date_by = "model" if facts.date else "none"
        # D-043: the latest reason said up to the call-back line ("cancel...
        # actually, change it" is a move); after it, words are details, so
        # the reason is only filled if none was said yet.
        if (said := callback_reason(caller_text)) and (not self.booking.callback or self.callback_reason is None):
            self.callback_reason = said
        self.closed_asked = None
        if self.appointments is not None:
            # D-040: the caller named a day the clinic is closed: code answers,
            # and the model's day is not taken (it picked Monday for "tomorrow").
            now = clinic_now()
            asked = day_from_words(caller_text, now.date(), self.days, True)
            why = day_reason(asked, now) if asked else None
            # D-051: after the call-back line the day is the caller's existing
            # booking, not a new one: kept (logged below), never answered "closed".
            if why in ("closed", "holiday") and not self.booking.callback:   # D-041: a public holiday too
                self.closed_asked = asked
                facts, date_by = replaced(facts, date=None), "none"
                log.info("turn %d day_unbookable=%s", number, why)
        # D-046 step 3: this turn answers code's phone question. Its digits
        # are not a day, a time or a name: nothing else is taken from it.
        phone_turn = self.booking.phone_confirming() or self.booking.phone_answered()
        if phone_turn:
            facts = Facts(readback=facts.readback)
            date_by = "none"
            if self.booking.phone_confirming():
                result = self.booking.take_phone_confirmation(caller_text)
            else:
                result = self.booking.take_phone(phone_from_words(caller_text))
            heard = phone_from_words(caller_text) or ""
            log.info("turn %d phone=%s digits=%d", number, result, len(heard))   # a count, never the digits
        if facts.date is None and self.closed_asked is None and not phone_turn:
            # D-023: the model left the day blank; take it from the caller's
            # own words when they are clear. Never overrides the model.
            now = clinic_now()
            today_free = self.appointments is None or bool(
                self.appointments.free_slots(now.date(), now, self.booking.chosen()))
            day = day_from_words(caller_text, now.date(), self.days, today_free)  # D-032
            if day:
                facts, date_by = replaced(facts, date=day), "code"
                self.code_dates += 1
        time_by = "model" if facts.time else "none"
        if facts.time is None and not phone_turn:
            # D-034: as for days, the caller's own clear time; never over the model's.
            # time_asked reads the state before this turn: what the agent just asked.
            if at := time_from_words(caller_text, time_asked(self.booking)):
                facts, time_by = replaced(facts, time=at), "code"
                self.code_times += 1
        if self.booking.surname_answered():
            # D-050: this turn answers our surname question; code owns the name.
            facts = replaced(facts, name=None)
            result = self.booking.take_surname(caller_text)
            log.info("turn %d surname=%s", number, result)
        elif self.booking.confirming():
            # D-038: the answer to the letters said back; code owns the name.
            facts = replaced(facts, name=None)
            part = "first name " if self.booking.spell_word == 0 else ""   # D-042
            result = self.booking.take_confirmation(caller_text)
            log.info("turn %d %sspelling confirmed=%s", number, part, result)
        elif self.booking.spelling_answered():
            # D-036: this turn answers our "spell it" question. Code owns the
            # name here: the model's version of spoken letters is not taken.
            letters = letters_from_words(caller_text)
            facts = replaced(facts, name=None)
            part = "first_" if self.booking.spell_word == 0 else ""   # D-042
            result = self.booking.take_spelling(letters)
            log.info("turn %d %sspelled=%s letters=%d", number, part, result, len(letters or ""))
        name_before = self.booking.name
        self.booking.merge(facts)
        if self.booking.name is not None and self.booking.name != name_before:
            # D-030: a number only, never the name
            self.name_conf = name_confidence(self.booking.name, self.heard_words)
            log.info("turn %d name_conf=%s", number, "none" if self.name_conf is None else f"{self.name_conf:.2f}")
        if self.booking.date and self.appointments and (why := day_reason(self.booking.date, clinic_now())):
            if self.booking.callback:
                # D-051: kept for the team; nothing is booked after the call-back line.
                log.info("turn %d callback_day=%s", number, why)
            else:
                # D-037: not kept as a known day, so later replies (and their
                # details in the history) don't carry it; the note asks again.
                self.booking.date = None
                log.info("turn %d day_unbookable=%s", number, why)
        slot = self.booking.slot()
        if slot and self.appointments:
            self.booking.last_check = self.appointments.check(slot, clinic_now(), self.booking.chosen()) or "free"
        b = self.booking.summary()  # booleans and codes only, never the details
        log.info("turn %d facts %s; date_by=%s; time_by=%s; known name=%s date=%s time=%s check=%s",
                 number, status, date_by, time_by, b["name"], b["date"], b["time"], b["check"])

    # --- speech out (D-010) ------------------------------------------------

    async def _connect_tts(self) -> None:
        if not self.tts:
            return
        try:
            await self.tts.connect()
        except TtsError as e:
            log.error("tts connect failed, replies will be text only: %s", e)
            self.tts = None

    def _history_style(self) -> str:
        """Plain replies always get plain history (D-021)."""
        return self.settings.llm_history_format if self.settings.llm_json_reply else "plain"

    def _add_reply(self, number: int, text: str) -> None:
        self.reply_index[number] = len(self.history)
        # details: what code knew when this reply was made, so the model sees
        # its earlier replies as the JSON it is asked to write (D-021).
        self.history.append({"role": "assistant", "content": text, "details": self.booking.fields()})

    def _keep_audio(self, frame: bytes) -> None:
        """D-039: the last AUDIO_KEPT_S of audio, for a new stream to catch up on."""
        end_s = self._audio_end_s[-1]
        self.recent_audio.append((end_s, frame))
        while self.recent_audio and self.recent_audio[0][0] < end_s - AUDIO_KEPT_S:
            self.recent_audio.popleft()

    def _start_reconnect(self, resume_s: float) -> None:
        """D-039: Deepgram fell behind on a turn: open a fresh stream in the
        background. The audio loop switches to it once it is connected."""
        if (not self.settings.stt_reconnect or self.stt_factory is None or self.reconnect
                or self.reconnect_tries >= MAX_RECONNECTS):
            return
        self.reconnect_tries += 1
        try:
            stream = self.stt_factory()
        except Exception as e:  # a reconnect must never end the call
            log.warning("stt reconnect failed: %s; keeping the old stream", type(e).__name__)
            return
        self.reconnect = (resume_s, stream, asyncio.create_task(stream.connect()))

    async def _switch_stream(self) -> None:
        resume_s, new, connecting = self.reconnect
        self.reconnect = None
        try:
            connecting.result()
        except SttError as e:
            log.warning("stt reconnect failed: %s; keeping the old stream", e)
            await new.close()
            return
        # The audio since the missed turn ended: the turn itself was already
        # answered "missed that", so it is not sent again.
        frames = [(end_s, f) for end_s, f in self.recent_audio if end_s > resume_s + COVER_TOLERANCE_S]
        offset = (frames[0][0] - len(frames[0][1]) / BYTES_PER_SECOND) if frames else self._audio_end_s[-1]
        try:
            for _, f in frames:
                await new.send_audio(f)
        except SttError as e:
            log.warning("stt reconnect failed while catching up: %s; keeping the old stream", e)
            await new.close()
            return
        old, self.stt, self.stt_offset_s = self.stt, new, offset
        self.stt_reconnects += 1
        sent_s = sum(len(f) for _, f in frames) / BYTES_PER_SECOND
        self.resent_s += sent_s
        log.info("stt reconnected (%d); resent %.1f s", self.stt_reconnects, sent_s)
        if self.waiting:
            await new.finalize()  # a turn is waiting: the new stream never got its Finalize
        await old.close()

    async def _code_line(self, number: int, line: str) -> None:
        """D-039: a fixed line for a turn code answers without the model. It
        counts in the latency numbers: it is how long the caller waited."""
        self.reply_turn = number
        self._add_reply(number, line)
        await self._send({"type": "reply_done", "turn": number, "text": line})
        await self._say(number, line)

    async def _go_ahead(self, number: int) -> None:
        self.untimed_turns.add(number)
        self.reply_turn = number
        self._add_reply(number, GO_AHEAD)
        await self._send({"type": "reply_done", "turn": number, "text": GO_AHEAD})
        await self._say(number, GO_AHEAD)

    async def _greet_when_mic_live(self) -> None:
        """Greet once the caller's audio is flowing, so a headset switching
        into mic mode doesn't swallow the first words (D-016)."""
        if self.settings.greet_after_audio_ms:
            try:
                await asyncio.wait_for(self.mic_live.wait(), self.settings.greet_max_wait_ms / 1000)
            except TimeoutError:
                log.info("no caller audio within %d ms; greeting anyway", self.settings.greet_max_wait_ms)
        if self.turn_number:
            log.info("caller spoke first; no greeting")
            return
        await self._greet()

    async def _greet(self) -> None:
        """Turn 0: the agent speaks first."""
        self.reply_turn = 0
        self._add_reply(0, GREETING)
        await self._send({"type": "reply_done", "turn": 0, "text": GREETING})
        await self._say(0, GREETING)

    async def _say(self, number: int, text: str) -> None:
        if not self.tts:
            return  # speech is off or failed: the text is already on the page
        try:
            self.speech_queue.append(number)
            self.spoken.setdefault(number, []).append({"text": text, "bytes": 0, "done": False})
            await self.tts.speak(text)
        except TtsError as e:
            self._speech_failed(e)

    async def _stop_speech(self) -> None:
        """A newer reply replaces whatever the agent is saying or about to say."""
        if self.tts and self.speech_queue:
            try:
                await self.tts.clear()  # Deepgram stops; the client drops leftovers
            except TtsError as e:
                self._speech_failed(e)
        self.speech_queue.clear()
        if self.audio_turns:
            await self._send({"type": "audio_stop"})  # page empties its playback queue

    async def _pump_speech(self) -> None:
        try:
            async for item in self.tts.events():
                if isinstance(item, Flushed):
                    if self.speech_queue:
                        number = self.speech_queue.popleft()
                        if number == self.pause_turn:
                            await self._send_audio(number, self.pauses.end())
                        chunk = self._open_chunk(number)
                        if chunk:
                            chunk["done"] = True
                    continue
                if not self.speech_queue:
                    continue  # nobody is waiting for this audio
                number = self.speech_queue[0]
                if number != self.pause_turn:
                    self.pause_turn = number
                    self.pauses.start_reply()
                    if self._timed(number):
                        self.latency.mark(self.call_id, number, Event.TTS_FIRST_BYTE)
                await self._send_audio(number, self.pauses.feed(item))
        except TtsError as e:
            self._speech_failed(e)

    async def _send_audio(self, number: int, data: bytes) -> None:
        """Send reply audio (after the pause filter) and count what was sent:
        the heard-text estimate needs the bytes the caller actually gets."""
        if not data:
            return
        chunk = self._open_chunk(number)
        if chunk:
            chunk["bytes"] += len(data)
        if number not in self.audio_turns:
            self.audio_turns.add(number)
            self.last_audio_turn = number
            self.agent_playing = True  # on its way to the speaker
            await self._send({"type": "audio_start", "turn": number})
            await self._send_bytes(data)
            if self._timed(number):
                self.latency.mark(self.call_id, number, Event.AUDIO_SENT)
        else:
            await self._send_bytes(data)

    def _speech_failed(self, error: TtsError) -> None:
        log.error("tts failed mid-call, replies will be text only: %s", error)
        if self.tts:
            self.tts_summary = self.tts.summary()
        self.tts = None
        self.speech_queue.clear()

    def _timed(self, number: int) -> bool:
        """Turns whose speech counts in the latency stats: model replies only."""
        return number > 0 and number not in self.untimed_turns

    def _open_chunk(self, number: int) -> dict | None:
        """The first chunk of `number` whose audio is still arriving."""
        return next((c for c in self.spoken.get(number, []) if not c["done"]), None)

    # --- barge-in (D-011) -------------------------------------------------

    def _agent_has_floor(self) -> bool:
        writing = self.reply_task is not None and not self.reply_task.done()
        return writing or bool(self.speech_queue) or self.agent_playing

    async def _suspect(self, speech_at_s: float) -> None:
        """Maybe an interruption, maybe the agent's own echo or a noise:
        back off now, decide on the words (D-019)."""
        self.suspect = Suspect(self.turn_number + 1, self.reply_turn, speech_at_s)
        self.latency.mark(self.call_id, self.suspect.caller_turn, Event.BARGE_IN_SPEECH, at=self._clock_at(speech_at_s))
        await self._send({"type": "duck"})
        self.latency.mark(self.call_id, self.suspect.caller_turn, Event.AGENT_DUCKED)
        log.info("turn %d: speech over agent turn %s; ducked", self.suspect.caller_turn, self.reply_turn)

    async def _decide(self, text: str, final: bool) -> None:
        s = self.suspect
        said = " ".join(c["text"] for c in self.spoken.get(s.agent_turn, [])) if s.agent_turn is not None else ""
        verdict = judge_interruption(text, said, final)
        if verdict is None:
            return  # not enough words yet
        self.suspect = None
        if verdict == "real":
            if self._agent_has_floor():
                await self._barge_in(s.caller_turn, s.speech_at_s, mark_speech=False)
            else:
                await self._send({"type": "unduck"})  # it finished on its own meanwhile
            return
        # Numbers only: the verdict, never the words.
        self.rejected[verdict] += 1
        self.ignored_turns.add(s.caller_turn)
        log.info("turn %d: %s, not an interruption; agent carries on", s.caller_turn, verdict)
        await self._send({"type": "unduck"})

    async def _barge_in(self, caller_turn: int, speech_at_s: float, mark_speech: bool = True) -> None:
        agent_turn = self.reply_turn
        self.barge_ins += 1
        if mark_speech:
            self.latency.mark(self.call_id, caller_turn, Event.BARGE_IN_SPEECH, at=self._clock_at(speech_at_s))
        if self.reply_task and not self.reply_task.done():
            self.reply_task.cancel()
            # Wait for it to finish cancelling: its partial text must be in
            # history before we trim it below.
            await asyncio.gather(self.reply_task, return_exceptions=True)
        if agent_turn is not None:
            self.barge_context[caller_turn] = " ".join(c["text"] for c in self.spoken.get(agent_turn, []))
        await self._stop_speech()
        log.info("turn %d: caller barged in on agent turn %s", caller_turn, agent_turn)
        if agent_turn is not None and agent_turn in self.audio_turns:
            # Sound may be playing: the page reports how much was heard.
            self.pending_stop = (agent_turn, caller_turn)
        else:
            # No audio ever reached the page: the agent was already silent.
            self.latency.mark(self.call_id, caller_turn, Event.AGENT_STOPPED)
            if agent_turn is not None:
                self._keep_heard(agent_turn, played_ms=0)

    def _keep_heard(self, agent_turn: int, played_ms: float) -> None:
        """Note in history how much of the agent's reply the caller heard."""
        index = self.reply_index.get(agent_turn)
        if index is None:
            return
        chunks = [(c["text"], c["bytes"] / 32 if c["done"] else None) for c in self.spoken.get(agent_turn, [])]
        full = " ".join(text for text, _ in chunks)
        heard = heard_text(chunks, played_ms)
        if chunks and heard == full and self.history[index]["content"] == full:
            return  # everything was heard
        self.history[index]["heard"] = heard  # for_model turns this into a note
        log.info("agent turn %d cut off: %d of %d chars heard", agent_turn, len(heard), len(full))

    async def _release_reply(self) -> None:
        number, text = self.reply_after_stop
        self.reply_after_stop = None
        if self.stop_wait and self.stop_wait is not asyncio.current_task():
            self.stop_wait.cancel()
        await self._start_reply(number, text)

    async def _reply_without_stop_report(self) -> None:
        await asyncio.sleep(STOP_REPORT_WAIT_S)
        if self.reply_after_stop:
            log.warning("turn %d: no playback_stopped from the page; replying anyway", self.reply_after_stop[0])
            await self._release_reply()

    async def _on_playback_stopped(self, number, played_ms) -> None:
        self.agent_playing = False
        if not self.pending_stop:
            return
        agent_turn, caller_turn = self.pending_stop
        self.pending_stop = None
        self.latency.mark(self.call_id, caller_turn, Event.AGENT_STOPPED)
        ok = isinstance(played_ms, (int, float)) and not isinstance(played_ms, bool) and played_ms >= 0
        same_turn = number == agent_turn
        self._keep_heard(agent_turn, played_ms if ok and same_turn else 0)
        if self.reply_after_stop:
            await self._release_reply()

    async def _hang_up_after_goodbye(self) -> None:
        """End the call once the busy goodbye has played (D-022)."""
        try:
            await asyncio.wait_for(self.goodbye_played.wait(), self.settings.hang_up_wait_ms / 1000)
        except TimeoutError:
            log.warning("turn %d: no playback report for the goodbye; ending anyway", self.ending)
        await self._send({"type": "call_ended", "reason": "busy"})
        self.close_reason = "service busy"
        self.hang_up.set()

    def _on_playback_ended(self, number) -> None:
        if self.ending is not None and number == self.ending:
            self.goodbye_played.set()
        # Ignore a late "finished" for an older turn while newer audio plays.
        if isinstance(number, int) and self.last_audio_turn is not None and number < self.last_audio_turn:
            return
        self.agent_playing = False

    def _on_playback_started(self, number) -> None:
        self.agent_playing = True
        if not isinstance(number, int) or isinstance(number, bool):
            return  # malformed report: ignore, never crash on page input
        if 0 < number <= self.turn_number and number not in self.played_turns and self._timed(number):
            self.played_turns.add(number)
            self.latency.mark(self.call_id, number, Event.PLAYBACK_STARTED)

    def _covered(self, speech_end_s: float) -> bool:
        return self.finals_cover_s >= speech_end_s - COVER_TOLERANCE_S

    # --- transcripts in ---------------------------------------------------

    async def _pump_transcripts(self) -> None:
        """Deepgram's results, from whichever stream is current. After a
        reconnect (D-039) the old stream is closed, its results end, and the
        loop goes on with the new one; anything the old one still sends is
        ignored."""
        while True:
            stream, offset = self.stt, self.stt_offset_s
            try:
                async for t in stream.results():
                    if stream is not self.stt:
                        break  # switched while this one still had results
                    if offset:
                        # The new stream counts from zero: move to the call's time.
                        t = replaced(t, start=t.start + offset)
                    await self._on_transcript(t)
            except SttError:
                if stream is self.stt:
                    raise
            if stream is self.stt:
                return  # the current stream ended: the call loop decides

    async def _on_transcript(self, t: Transcript) -> None:
        late = t.text and t.start + t.duration <= self.answered_until_s + COVER_TOLERANCE_S
        if late:
            # D-039: text for a turn already answered "missed that": it
            # must not become the start of the next turn.
            if t.is_final:
                self.late_dropped += 1
                log.info("late text dropped (%d so far)", self.late_dropped)
                self.finals_cover_s = max(self.finals_cover_s, t.start + t.duration)
            return
        if t.is_final:
            self.finals_n += 1
            self.last_final_at = time.monotonic()
            if t.text:
                self.final_texts.append(t.text)
            self.heard_words.extend(t.words)
            self.latest_interim = ""
            self.finals_cover_s = max(self.finals_cover_s, t.start + t.duration)
        else:
            self.latest_interim = t.text
            self.interim_cover_s = t.start + t.duration

        if t.text:  # Deepgram sends empty results during silence
            await self._send({
                "type": "transcript",
                "text": t.text,
                "is_final": t.is_final,
                "speech_final": t.speech_final,
            })

        if self.suspect and t.text:  # echo guard: judge the words so far (D-019)
            await self._decide(" ".join([*self.final_texts, self.latest_interim]).strip(), final=False)
        if t.is_final:
            self._pick_pause_wait()
            self._maybe_start_guess()
        # An empty final still counts: it can be the one that covers
        # speech_end (the words came in an earlier final).
        if t.is_final and self.waiting and self._covered(self.waiting.speech_end_s):
            await self._complete_turn(reason="final")

    async def _send_bytes(self, data: bytes) -> None:
        if self.client_gone:
            return
        try:
            await self.ws.send_bytes(data)
        except (WebSocketDisconnect, RuntimeError, OSError):
            self.client_gone = True

    async def _send(self, data: dict) -> None:
        if self.client_gone:
            return
        try:
            await self.ws.send_json(data)
        except (WebSocketDisconnect, RuntimeError, OSError):
            # Browser went away between our check and the send.
            self.client_gone = True
