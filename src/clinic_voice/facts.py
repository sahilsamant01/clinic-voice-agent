"""Booking details from the model's reply (D-021).

Each reply is JSON enforced by Groq (REPLY_SCHEMA):
    {"answer": what to say, "name", "date", "time", "readback", "service"}
read_reply splits what to say from the details; parse_facts checks every
detail. Nothing here is trusted as a whole: a bad field is dropped, the
good ones kept, and code (not the model) decides what happens next.
"""

import json
import re
from dataclasses import dataclass
from datetime import date, time
from datetime import date as Date, time as Time  # fields below are named date/time

from clinic_voice import business

MAX_NAME = 80
_TIME = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")

_NULLABLE = {"type": ["string", "null"]}
# D-046 step 2: Groq may only write one of the business's service names.
SERVICE_NAMES = [s.name for s in business.BUSINESS.services]
# "answer" sorts first: Groq writes the fields in alphabetical order.
REPLY_SCHEMA = {
    "name": "reply",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["answer", "name", "date", "time", "readback", "service"],
        "properties": {
            "answer": {"type": "string"},
            "name": _NULLABLE,
            "date": _NULLABLE,
            "time": _NULLABLE,
            "readback": {"type": ["string", "null"], "enum": ["yes", "no", None]},
            "service": {"type": ["string", "null"], "enum": [*SERVICE_NAMES, None]},
        },
    },
}


@dataclass(frozen=True)
class Facts:
    name: str | None = None
    date: Date | None = None
    time: Time | None = None
    readback: str | None = None   # "yes" / "no": an answer to the read-back (used in B4)
    service: str | None = None    # D-046 step 2: a name from the business file, as written there


def reply_json(answer: str, details: dict) -> str:
    """An earlier reply as the model wrote it (fields in Groq's order), for
    history: plain-text history made the model drop the format (D-021)."""
    d = {"answer": answer, "date": None, "name": None, "readback": None, "service": None, "time": None}
    d.update({k: v for k, v in details.items() if k in ("date", "name", "time", "service")})
    return json.dumps(d)


def plain_messages(messages: list[dict], rules: str) -> list[dict]:
    """A JSON-reply request turned plain, for the fallback when Groq rejects
    the JSON (D-021): the system prompt becomes the rules only, and the
    agent's earlier replies their spoken "answer". Notes and the caller's
    words are left as they are."""
    out = []
    for i, m in enumerate(messages):
        if i == 0 and m["role"] == "system":
            out.append({"role": "system", "content": rules})
        elif m["role"] == "assistant" and m["content"].startswith("{"):
            try:
                answer = json.loads(m["content"])["answer"]
            except (json.JSONDecodeError, KeyError, TypeError):
                answer = m["content"]
            out.append({"role": "assistant", "content": answer})
        else:
            out.append(dict(m))
    return out


def read_reply(raw: str, days: set[date]) -> tuple[str, Facts, str]:
    """(what to say, details, status). A reply that isn't JSON at all is
    spoken as it is, with status "missing"; broken JSON gives nothing to say
    (the empty-reply retry, D-017, takes over) and status "invalid"."""
    if not raw.lstrip().startswith(("{", "[")):
        return raw.strip(), Facts(), "missing"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return "", Facts(), "invalid"
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return "", Facts(), "invalid"
    facts, status = parse_facts(data, days)
    return data["answer"].strip(), facts, status


def parse_facts(raw: str | dict | None, days: set[date]) -> tuple[Facts, str]:
    """Check each field. Returns (facts, status): status is "ok", "invalid"
    (bad JSON, or at least one field dropped) or "missing" (nothing given)."""
    if raw is None:
        return Facts(), "missing"
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return Facts(), "invalid"
    if not isinstance(raw, dict):
        return Facts(), "invalid"
    data = raw
    bad = False

    name = data.get("name")
    if name is not None:
        name = " ".join(name.split()) if isinstance(name, str) else None
        if not name or len(name) > MAX_NAME:
            bad, name = True, None

    day = data.get("date")
    if day is not None:
        try:
            day = date.fromisoformat(day) if isinstance(day, str) else None
        except ValueError:
            day = None
        if day not in days:   # only days we offered in the list
            bad, day = True, None

    at = data.get("time")
    if at is not None:
        m = _TIME.fullmatch(at) if isinstance(at, str) else None
        if m:
            at = time(int(m[1]), int(m[2]))
        else:
            bad, at = True, None

    readback = data.get("readback")
    if readback not in (None, "yes", "no"):
        bad, readback = True, None

    # D-046 step 2: only a name on the business's list, kept as the file
    # writes it. Groq's enum should stop anything else; this is the check.
    service = data.get("service")
    if service is not None:
        found = business.BUSINESS.service(service) if isinstance(service, str) else None
        if found is None:
            bad = True
        service = found.name if found else None

    return Facts(name, day, at, readback, service), "invalid" if bad else "ok"
