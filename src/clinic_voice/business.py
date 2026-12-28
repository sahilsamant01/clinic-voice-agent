"""The business this server answers for, read from a file (D-044).

One number does one job: one server runs one business, picked by the
BUSINESS_FILE setting. The file is read once, at import, and checked
then, so a wrong file stops the server at boot, never mid-call.

Why this shape:
- TOML: built into Python (tomllib) and allows comments, which the
  holiday list needs for its sources. JSON has no comments; YAML is a
  dependency.
- pydantic, already used for settings, does the checks. extra="forbid":
  a misspelt field is an error, not silently ignored.
- BUSINESS_FILE is read on its own, without the API keys, so the
  calendar and its tests don't need keys.
"""

import tomllib
from datetime import date, time, timedelta
from functools import cached_property
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_FILE = Path(__file__).resolve().parents[2] / "businesses" / "clinic.toml"
DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


class BusinessFileError(Exception):
    """The business file is missing, not TOML, or fails a check."""


class Calendar(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    timezone: str
    opens: time
    closes: time
    open_days: list[str] = Field(min_length=1)
    slot_minutes: StrictInt = Field(gt=0)
    book_ahead_days: StrictInt = Field(gt=0)
    holidays_until: date
    holidays: dict[date, str]

    @field_validator("timezone")
    @classmethod
    def _real_zone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(f"unknown time zone {v!r}") from None
        return v

    @field_validator("open_days")
    @classmethod
    def _day_names(cls, v: list[str]) -> list[str]:
        for name in v:
            if name not in DAY_NAMES:
                raise ValueError(f"{name!r} is not a day name (write it like 'Monday')")
        if len(set(v)) != len(v):
            raise ValueError("a day is listed twice")
        return v

    @field_validator("holidays")
    @classmethod
    def _named(cls, v: dict[date, str]) -> dict[date, str]:
        for day, name in v.items():
            if not name.strip():
                raise ValueError(f"the holiday on {day} has no name")
        return v

    @model_validator(mode="after")
    def _hours_fit(self) -> "Calendar":
        if self.opens >= self.closes:
            raise ValueError("opens must be before closes")
        minutes = (self.closes.hour * 60 + self.closes.minute) - (self.opens.hour * 60 + self.opens.minute)
        if self.opens.second or self.closes.second or minutes % self.slot_minutes:
            raise ValueError(f"{self.slot_minutes}-minute slots don't fit evenly between opens and closes")
        return self

    # What the calendar code uses.
    @cached_property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    @cached_property
    def workdays(self) -> frozenset[int]:
        return frozenset(DAY_NAMES.index(d) for d in self.open_days)

    @cached_property
    def slot(self) -> timedelta:
        return timedelta(minutes=self.slot_minutes)

    @cached_property
    def max_ahead(self) -> timedelta:
        return timedelta(days=self.book_ahead_days)

    # The same facts in words, so no sentence repeats them by hand.
    def hours_words(self) -> str:
        """'9am to 5pm'."""
        return f"{_clock(self.opens)} to {_clock(self.closes)}"

    def days_words(self) -> str:
        """'Monday to Friday' for a run of three or more days in a row,
        otherwise a list: 'Monday, Wednesday and Friday'."""
        idx = sorted(self.workdays)
        names = [DAY_NAMES[i] for i in idx]
        if len(idx) >= 3 and idx == list(range(idx[0], idx[-1] + 1)):
            return f"{names[0]} to {names[-1]}"
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


class Business(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    calendar: Calendar


def _clock(t: time) -> str:
    hour = t.hour % 12 or 12
    mins = f":{t.minute:02d}" if t.minute else ""
    return f"{hour}{mins}{'am' if t.hour < 12 else 'pm'}"


def load_business(path: Path) -> Business:
    """Read and check one business file. Any problem raises
    BusinessFileError naming the file and, for a bad value, the field."""
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        raise BusinessFileError(f"business file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise BusinessFileError(f"{path} is not valid TOML: {e}") from None
    try:
        return Business.model_validate(data)
    except ValidationError as e:
        raise BusinessFileError(f"{path} fails a check:\n{e}") from None


class _Choice(BaseSettings):
    """Only the file's path, from the environment or .env (no keys needed)."""
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    business_file: Path = DEFAULT_FILE


BUSINESS = load_business(_Choice().business_file)
