"""The clinic note: what code knows, given to the model each turn (D-024).

A system message at the end of the request: known details, what is still
needed, and the day's free start times from the calendar, as ranges. It never contains caller words:
the name shows only as "given" (THREAT T-002), and a day is written by code
from a date. A time is called free or taken only after code checked it.
"""
from datetime import date, datetime, time, timedelta

from clinic_voice import business
from clinic_voice.business import cap
from clinic_voice.appointments import SLOT, Appointments, TZ, day_reason, holiday_name, is_open, slots_on
from clinic_voice.booking import BookingState, day_from_words, sayable_name, time_asked, time_from_words, today_named

NEXT_DAYS = 3        # with no day known: this many open days, first free run of morning and afternoon
LIST_UP_TO = 4       # a run this short is said time by time ("every half hour" hid 10 am)

# D-044: {hours}, {starts} and {called} come from the business file.
_WHY = {
    "outside_hours": "{t} is outside opening hours ({hours}).",
    "off_boundary": "Appointments start {starts}.",
    "past": "{t} on {d} has already passed.",
    "too_far": "{d} is too far ahead to book.",
    "holiday": "{d} is a public holiday; {called} is closed.",
    "taken": "{t} on {d} is taken.",
}


def spoken_time(t: time) -> str:
    h = t.hour % 12 or 12
    ampm = "am" if t.hour < 12 else "pm"
    return f"{h} {ampm}" if t.minute == 0 else f"{h}:{t.minute:02d} {ampm}"


def spoken_day(d: date) -> str:
    return f"{d:%A} {d.day} {d:%B}"


def _runs(slots: list[datetime]) -> list[list[datetime]]:
    """Free slots grouped into back-to-back runs."""
    runs: list[list[datetime]] = []
    for s in slots:
        if runs and s - runs[-1][-1] == SLOT:
            runs[-1].append(s)
        else:
            runs.append([s])
    return runs


def _say_run(run: list[datetime]) -> str:
    first, last = spoken_time(run[0].time()), spoken_time(run[-1].time())
    if len(run) <= LIST_UP_TO:
        return ", ".join(spoken_time(s.time()) for s in run)
    return f"{business.BUSINESS.calendar.every_words()} from {first} to {last}"   # D-044


def free_ranges(slots: list[datetime]) -> str:
    """Every free start time, short: the whole day fits, so nothing the
    caller asks for is cut off (the 8-time cap hid 2:30 pm in a run)."""
    return "; ".join(_say_run(r) for r in _runs(slots))


def clinic_note(state: BookingState, caller_text: str, today: date, days: set[date],
                appointments: Appointments | None, now: datetime) -> str:
    head = "Booking system note (from code and the calendar, not from the caller):"
    biz = business.BUSINESS   # D-044: the business's words
    if state.booked:
        d, t = state.booked[1], state.booked[2]
        return "\n".join([head, f"- Booked by the booking system: {spoken_day(d)} at {spoken_time(t)}.",
                           "- Ask next for: nothing; ask if they need anything else."])
    if state.callback:
        # D-028: they want an existing booking changed; nothing more to book.
        return "\n".join([head, f"- The caller wants to change an existing booking. {cap(biz.team)} will "
                                 "call them back. Don't offer times or ask for booking details.",
                           "- Ask next for: nothing; ask if they need anything else."])
    if state.pending:
        return "\n".join([head, "- The caller was just asked to confirm the booking details. If they say yes, "
                                 'set readback to "yes"; if they change something, give the new details.',
                           "- Ask next for: nothing; the booking system handles the answer."])
    # The model's details arrive with its reply, so a day the caller names
    # in this turn is used now rather than a turn late.
    service = state.chosen()   # D-046 step 2: free times fit its length
    today_free = appointments is None or bool(appointments.free_slots(today, now, service))
    day = day_from_words(caller_text, today, days, today_free) or state.date
    # D-037: a day the clinic can't book is not a known day, or the note
    # asks for the name while saying "closed" and the model repeats itself.
    unbookable = None
    if day and (why := day_reason(day, now)):
        unbookable = f"- The caller asked for {spoken_day(day)}: " + (
            f"{biz.called} is closed on {day:%A}s; open {biz.calendar.days_words()}, "
            f"{biz.calendar.hours_words(spaced=True)}." if why == "closed"
            else f"{biz.called} is closed for the {holiday_name(day)} public holiday." if why == "holiday"
            else "that is too far ahead to book.")
        day = None
    # D-034: a clear time in the caller's words is checked now, so the note
    # says "9 am ... is free" instead of the model offering a menu of times.
    when = time_from_words(caller_text, time_asked(state)) or state.time
    known = [f"service {state.service}"] if state.service else []   # D-046 step 2
    if day:
        known.append(f"day {spoken_day(day)}")
    if when:
        known.append(f"time {spoken_time(when)}")
    name_ok = sayable_name(state.name)  # an odd name is asked for again (D-025)
    needed = [n for n, ok in (("day", day), ("time", when), ("name", name_ok)) if not ok]
    if biz.asks_service and state.service is None:
        needed.insert(0, "service")   # D-046 step 2: first, as its length decides the free times
    name_said = "given" if name_ok else ("not clear, ask again" if state.name else "not yet given")
    lines = [
        head,
        f"- Known: {', '.join(known) or 'nothing yet'}. Name: {name_said}.",
        f"- Still needed: {', '.join(needed) or 'nothing'}.",
    ]
    if unbookable:
        lines.append(unbookable)
    if day is None and not is_open(today):
        # D-028, D-040: tomorrow named too; the model called Monday "tomorrow" on a Saturday.
        # D-041: a public holiday is closed too, today or tomorrow.
        tomorrow = today + timedelta(days=1)
        if is_open(tomorrow):
            lines.append(f"- {cap(biz.called)} is closed today ({_closed_label(today)}). "
                         f"Tomorrow, {spoken_day(tomorrow)}, it is open.")
        else:
            next_open = next(today + timedelta(days=n) for n in range(2, 15) if is_open(today + timedelta(days=n)))
            lines.append(f"- {cap(biz.called)} is closed today ({_closed_label(today)}) and tomorrow "
                         f"({_closed_label(tomorrow)}). The next day it is open is "
                         f"{spoken_day(next_open)}; that is not tomorrow.")
    if day is None and today_named(caller_text, today):
        # D-032: code writes both choices; the model asked "Which Monday?" vaguely.
        lines.append(f"- The caller named today's weekday. Ask whether they mean today, "
                     f"{spoken_day(today)}, or {spoken_day(today + timedelta(days=7))}.")
    if day is None and appointments is not None and (done := _today_done(today, days, appointments, now, service)):
        lines.append(done)
    if appointments is not None:
        lines += _calendar_lines(day, when, days, appointments, now, service)
    # Code picks the one question (day, then time, then name): left to the
    # model, it kept asking for the name while the caller gave days.
    if needed and needed[0] == "service":
        choices = " or ".join(s.name for s in biz.services)
        lines.append(f"- Ask next for: the service ({choices}).")
    else:
        lines.append(f"- Ask next for: the {needed[0]}." if needed
                     else "- Ask next for: nothing; don't ask for more details.")
    return "\n".join(lines)


def _today_done(today: date, days: set[date], appointments: Appointments, now: datetime,
                service=None) -> str | None:
    """D-048: an open day with no free times left says so. Left unsaid, the
    model took "today" as the day and asked for the name. A closed day or a
    holiday has its own line (D-028, D-041)."""
    if not is_open(today) or appointments.free_slots(today, now, service):
        return None
    biz = business.BUSINESS
    length = (service or biz.default_service).minutes
    close = datetime.combine(today, biz.calendar.closes, tzinfo=TZ)
    still = [s for s in slots_on(today) if s > now and s + timedelta(minutes=length) <= close]
    # Today has none free (above), so the first free day is a later one.
    first = next((d for d in sorted(days) if appointments.free_slots(d, now, service)), None)
    then = f" The first day with free times is {spoken_day(first)}." if first else ""
    if still:
        return f"- Today has no free times left.{then}"
    return f"- {cap(biz.called)} has closed for today; its last appointment time today has passed.{then}"


def _closed_label(d: date) -> str:
    """D-041: a weekend is its weekday; a holiday says which one."""
    name = holiday_name(d)
    return f"{spoken_day(d)}, {name} public holiday" if name else f"{d:%A}"


def _calendar_lines(day, when, days, appointments, now, service=None) -> list[str]:
    if day is None:
        found = []
        for d in sorted(days):
            free = appointments.free_slots(d, now, service)
            # D-029: the first run of the morning AND of the afternoon, so
            # "no afternoon times" is never read into a list of mornings.
            parts = [f"{label} {_say_run(_runs(half)[0])}"
                     for label, half in (("morning", [t for t in free if t.hour < 12]),
                                         ("afternoon", [t for t in free if t.hour >= 12])) if half]
            if parts:
                found.append(f"{spoken_day(d)}: {', '.join(parts)}")
            if len(found) == NEXT_DAYS:
                break
        return [f"- Next free times: {'; '.join(found)}.",
                "- These are the earliest free times. Later times and other days are free too. "
                "Never say a day or time is unavailable unless the note says so."] if found else []
    out = []
    if when is not None:
        why = appointments.check(datetime.combine(day, when, tzinfo=TZ), now, service)
        if why is None:
            return [f"- {spoken_time(when)} on {spoken_day(day)} is free."]
        cal = business.BUSINESS.calendar
        out.append("- " + _WHY.get(why, "{t} on {d} cannot be booked.").format(
            t=spoken_time(when), d=spoken_day(day), hours=cal.hours_words(spaced=True),
            starts=cal.starts_words(), called=business.BUSINESS.called))
    free = appointments.free_slots(day, now, service)
    if not free:
        return out + [f"- No free times on {spoken_day(day)}."]
    return out + [f"- Free start times on {spoken_day(day)}: {free_ranges(free)}."]
