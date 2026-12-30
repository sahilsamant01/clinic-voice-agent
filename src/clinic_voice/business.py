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
    def hours_words(self, spaced: bool = False) -> str:
        """'9am to 5pm' (the prompt), or spaced '9 am to 5 pm' (the note,
        which says every time that way)."""
        return f"{_clock(self.opens, spaced)} to {_clock(self.closes, spaced)}"

    def days_words(self) -> str:
        """'Monday to Friday' for a run of three or more days in a row,
        otherwise a list: 'Monday, Wednesday and Friday'."""
        idx = sorted(self.workdays)
        names = [DAY_NAMES[i] for i in idx]
        if len(idx) >= 3 and idx == list(range(idx[0], idx[-1] + 1)):
            return f"{names[0]} to {names[-1]}"
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    def _quarters_line_up(self) -> bool:
        """The named words ('on the hour or half hour') are true only when
        the slots start at those points: 9:15 opening with 30-minute slots
        starts at 9:15, 9:45, ..."""
        return self.slot_minutes in (15, 30, 60) and self.opens.minute % self.slot_minutes == 0

    def every_words(self) -> str:
        """How often a run of free times repeats: 'every half hour'."""
        named = {60: "every hour", 30: "every half hour", 15: "every quarter hour"}
        return named.get(self.slot_minutes, f"every {self.slot_minutes} minutes")

    def starts_words(self) -> str:
        """When appointments may start: 'on the hour or half hour'."""
        if self._quarters_line_up():
            return {60: "on the hour", 30: "on the hour or half hour",
                    15: "on the hour, quarter past, half past or quarter to"}[self.slot_minutes]
        return f"every {self.slot_minutes} minutes from {_clock(self.opens, True)}"


MAX_NAME_CHARS = 40   # a name said aloud: longer is a sentence, not a name
MAX_RULES = 10
MAX_SERVICES = 6      # D-046: each one is a line in the prompt (step 2)
# D-046 step 3: the caller fields code knows how to collect and check.
# A field here needs its own code; a typed field nobody checks would be
# booked on the model's word.
FIELDS = ("name", "phone")


class Service(BaseModel):
    """D-046: one thing a caller can book, and how long it takes."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(max_length=MAX_NAME_CHARS)   # "haircut": what callers say and hear
    minutes: StrictInt = Field(gt=0)

    @field_validator("name")
    @classmethod
    def _one_line(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        if "\n" in v or v != v.strip():
            raise ValueError("must be one line with no spaces around it")
        return v

    @cached_property
    def length(self) -> timedelta:
        return timedelta(minutes=self.minutes)


class Business(BaseModel):
    """D-044 step 2: who the business is, in the words callers hear. The
    sentences around these words stay in code, where tests see them."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str = Field(max_length=MAX_NAME_CHARS)     # "a small medical clinic": the prompt's first line
    called: str = Field(max_length=MAX_NAME_CHARS)   # "the clinic": what callers hear
    team: str = Field(max_length=MAX_NAME_CHARS)     # "the clinic team": who calls back
    rules: list[str] = Field(max_length=MAX_RULES)   # this business's own rules for the prompt
    calendar: Calendar
    # D-046: what callers can book. The first is booked when none is named.
    # Left out: one service, "appointment", one slot long.
    services: list[Service] = Field(default=None, min_length=1, max_length=MAX_SERVICES,
                                    validate_default=False)
    # D-046 step 2: true, the call asks which service before the day;
    # false, the first is booked unless the caller names another.
    ask_service: bool = False
    # D-046 step 3: what the caller must give. "name" always.
    required: list[str] = Field(default_factory=lambda: ["name"])

    @field_validator("kind", "called", "team")
    @classmethod
    def _words(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        if "\n" in v or v != v.strip():
            raise ValueError("must be one line with no spaces around it")
        return v

    @field_validator("rules")
    @classmethod
    def _rules(cls, v: list[str]) -> list[str]:
        for rule in v:
            if not rule.strip():
                raise ValueError("a rule is blank")
            if "\n" in rule:
                raise ValueError("each rule must be one line")
        return v

    @field_validator("required")
    @classmethod
    def _known_fields(cls, v: list[str]) -> list[str]:
        for f in v:
            if f not in FIELDS:
                raise ValueError(f"{f!r} is not a field code can collect (only {', '.join(FIELDS)})")
        if len(set(v)) != len(v):
            raise ValueError("a field is listed twice")
        if "name" not in v:
            raise ValueError('"name" must be required: nothing is booked without one')
        return v

    @property
    def needs_phone(self) -> bool:
        return "phone" in self.required

    @model_validator(mode="after")
    def _services_fit(self) -> "Business":
        cal = self.calendar
        if self.services is None:
            object.__setattr__(self, "services", [Service(name="appointment", minutes=cal.slot_minutes)])
            return self
        names = [s.name.casefold() for s in self.services]
        if len(set(names)) != len(names):
            raise ValueError("services: two services have the same name")
        day = (cal.closes.hour * 60 + cal.closes.minute) - (cal.opens.hour * 60 + cal.opens.minute)
        for s in self.services:
            if s.minutes % cal.slot_minutes:
                raise ValueError(f"services: {s.name!r} takes {s.minutes} minutes, "
                                 f"not a whole number of {cal.slot_minutes}-minute slots")
            if s.minutes > day:
                raise ValueError(f"services: {s.name!r} takes {s.minutes} minutes, longer than the open day")
        return self

    @property
    def default_service(self) -> Service:
        return self.services[0]

    @property
    def asks_service(self) -> bool:
        """D-046 step 2: the call asks which service. Never with only one."""
        return self.ask_service and len(self.services) > 1

    @property
    def says_service(self) -> bool:
        """D-046 step 2: the read-back and booked lines name the service,
        so the caller hears it (the default too) and can change it."""
        return len(self.services) > 1

    def service(self, name: str | None) -> Service | None:
        """The service with this name (any case), the first one for None,
        or None for a name not on the list."""
        if name is None:
            return self.default_service
        return next((s for s in self.services if s.name.casefold() == name.casefold()), None)


def cap(words: str) -> str:
    """A capital letter where the words start a sentence: 'The clinic',
    'Harbour Medical' unchanged."""
    return words[:1].upper() + words[1:]


def _clock(t: time, spaced: bool = False) -> str:
    hour = t.hour % 12 or 12
    mins = f":{t.minute:02d}" if t.minute else ""
    return f"{hour}{mins}{' ' if spaced else ''}{'am' if t.hour < 12 else 'pm'}"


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


def bookings_file(business_file: Path) -> Path:
    """D-044 step 3: each business keeps its own bookings, so a salon's are
    never written into the clinic's calendar. The clinic's file keeps the
    name it always had; any other gets bookings-<file name>.db."""
    stem = Path(business_file).stem
    return Path("data/bookings.db") if stem == "clinic" else Path(f"data/bookings-{stem}.db")


BUSINESS_FILE = _Choice().business_file
BUSINESS = load_business(BUSINESS_FILE)
