"""What code knows about the booking so far (D-021, booking B2).

Filled from the booking details in each JSON reply; code, not the model,
owns it. In B2 it is only measured (shadow mode): the conversation does
not depend on it yet.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from datetime import date as Date, time as Time  # fields below are named date/time

from clinic_voice.appointments import TZ
from clinic_voice.facts import Facts

DAYS_OFFERED = 14   # the model may only name a day from today to today + 14


def clinic_now() -> datetime:
    return datetime.now(TZ)


def offered_days(today: date) -> list[date]:
    return [today + timedelta(days=d) for d in range(DAYS_OFFERED + 1)]


@dataclass
class BookingState:
    name: str | None = None
    date: Date | None = None
    time: Time | None = None
    last_check: str | None = None   # "free" or a calendar reason code ("taken", ...)
    facts: dict = field(default_factory=lambda: {"ok": 0, "missing": 0, "invalid": 0})

    def merge(self, f: Facts) -> None:
        """Latest wins; a field the line left out (null) keeps what we have."""
        if f.name is not None:
            self.name = f.name
        if f.date is not None:
            self.date = f.date
        if f.time is not None:
            self.time = f.time

    def count(self, status: str) -> None:
        self.facts[status] += 1

    def slot(self) -> datetime | None:
        if self.date is None or self.time is None:
            return None
        return datetime.combine(self.date, self.time, tzinfo=TZ)

    def fields(self) -> dict:
        """The known details as reply text, for showing the model its own
        earlier replies as JSON. Never logged."""
        return {"name": self.name,
                "date": self.date.isoformat() if self.date else None,
                "time": self.time.strftime("%H:%M") if self.time else None}

    def summary(self) -> dict:
        """For logs: which details are known, never what they are."""
        return {"name": self.name is not None, "date": self.date is not None,
                "time": self.time is not None, "check": self.last_check, "facts": dict(self.facts)}
