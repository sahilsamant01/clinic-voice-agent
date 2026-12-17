"""Which history style keeps JSON replies valid AND fills the date? (D-021)

Sends the same short conversations to Groq with the agent's earlier replies
shown two ways (plain / json, see bargein.for_model) and counts:
- valid: Groq accepted the JSON (no json_validate_failed)
- date:  the date the caller asked for was filled in correctly

Free tier, but it uses the daily allowance: 5 cases x 2 styles x ROUNDS
requests (10 per round), spaced 8 s apart to stay under 8K tokens a minute.
Made-up conversations only; nothing is logged or saved.

    uv run python scripts/eval/history_probe.py [rounds]
"""

import json
import sys
import time
from datetime import date, timedelta

import httpx

from clinic_voice.bargein import for_model
from clinic_voice.booking import clinic_now
from clinic_voice.config import Settings
from clinic_voice.facts import REPLY_SCHEMA
from clinic_voice.prompts import GREETING, system_prompt

GAP_S = 8.0
STYLES = ("plain", "json")


def next_weekday(today: date, name: str) -> str:
    """The next such day after today. Avoid naming today's weekday in a case:
    "Wednesday" said on a Wednesday is ambiguous."""
    d = today + timedelta(days=1)
    while d.strftime("%A") != name:
        d += timedelta(days=1)
    return d.isoformat()


def cases(today: date) -> list[tuple[str, list[dict], str | None]]:
    """(label, history ending with the caller, expected date or None = don't score)."""
    def agent(text, **details):
        return {"role": "assistant", "content": text, "details": details}

    def caller(text):
        return {"role": "user", "content": text}

    greet = agent(GREETING)
    tue = next_weekday(today, "Tuesday")
    return [
        ("short: Booking.", [greet, caller("Booking.")], None),
        ("short: weather", [greet, caller("What's the weather like today?")], None),
        ("date: Monday", [greet, caller("Can I book a check up for Monday?")], next_weekday(today, "Monday")),
        ("date: changed", [greet, caller("Can I book a check up for Monday?"),
                           agent("Sure, Monday. What time suits you?", date=next_weekday(today, "Monday")),
                           caller("Actually, make it Tuesday instead.")], tue),
        ("date: after detour", [greet, caller("What's the weather like today?"),
                                agent("Sorry, I can only help with appointments. Would you like to book one?"),
                                caller("Okay, can I book something for Thursday?")], next_weekday(today, "Thursday")),
    ]


def ask(http: httpx.Client, s: Settings, messages: list[dict]) -> tuple[bool, str | None, str]:
    body = {"model": s.groq_model, "messages": messages, "max_completion_tokens": s.llm_max_tokens,
            "temperature": s.llm_temperature, "reasoning_effort": s.groq_reasoning_effort,
            "response_format": {"type": "json_schema", "json_schema": REPLY_SCHEMA}}
    r = http.post(s.groq_url, json=body, timeout=15,
                  headers={"Authorization": f"Bearer {s.groq_api_key.get_secret_value()}"})
    if r.status_code == 400 and "json_validate_failed" in r.text:
        return False, None, "rejected"
    if r.status_code != 200:
        return False, None, f"HTTP {r.status_code}"
    left = r.headers.get("x-ratelimit-remaining-requests")
    reply = json.loads(r.json()["choices"][0]["message"]["content"])
    return True, reply.get("date"), f"ok (requests left {left})"


def main() -> None:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    s = Settings()
    today = clinic_now().date()
    system = {"role": "system", "content": system_prompt(today)}
    tally = {st: {"valid": 0, "n": 0, "date": 0, "dated": 0, "http": 0} for st in STYLES}
    with httpx.Client() as http:
        for _ in range(rounds):
            for label, history, want in cases(today):
                for st in STYLES:
                    ok, got, note = ask(http, s, [system, *for_model(history, style=st)])
                    t = tally[st]
                    if note.startswith("HTTP"):
                        t["http"] += 1          # rate limit etc.: not the style's fault
                    else:
                        t["n"] += 1
                        t["valid"] += ok
                        if want and ok:
                            t["dated"] += 1
                            t["date"] += got == want
                    print(f"{label:20} {st:6} {note:28} date={got} want={want}")
                    time.sleep(GAP_S)
    print()
    for st, t in tally.items():
        print(f"{st:6} valid {t['valid']}/{t['n']}  date right {t['date']}/{t['dated']}"
              + (f"  ({t['http']} HTTP errors not counted)" if t["http"] else ""))


if __name__ == "__main__":
    main()
