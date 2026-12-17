"""Barge-in helpers (D-011). Pure functions: text and numbers in, text and
numbers out, so every rule is tested with exact made-up values.

heard_text: when the caller cuts the agent off, the conversation history
should hold only what they HEARD. The page reports how many ms played; we
map that onto the chunks we sent to speech. A finished chunk's audio
length is exact; an unfinished one is estimated from speaking speed.

for_model: how an interrupted reply is shown to the model. NOT as a cut-off
fragment ("Sure..."): in the live run and a Groq A/B the model copied that
style and answered with fragments or nothing (8 of 10 bad). The full reply
stays, followed by a note saying what was heard (0 of 10 bad).

echo_score: the agent's own voice can leak from the speakers into the mic
and "interrupt" it. If the interrupting turn's words are mostly words the
agent was saying, it was probably echo. Only the score is logged.
"""

import re

# Aura-2 spoke 177 characters in 9.7 s in the D-010 probe: ~18 per second.
CHARS_PER_S = 18.0

_WORD = re.compile(r"[a-z0-9']+")


def heard_text(chunks: list[tuple[str, float | None]], played_ms: float) -> str:
    """chunks: (text, audio_ms or None if not finished) in speaking order.
    Returns the words fully heard, cut at a word boundary."""
    heard: list[str] = []
    left = max(0.0, played_ms)
    for text, audio_ms in chunks:
        length_ms = audio_ms if audio_ms else len(text) / CHARS_PER_S * 1000
        if left >= length_ms:
            heard.append(text)
            left -= length_ms
            continue
        cut = int(len(text) * left / length_ms) if length_ms else 0
        # Back up to the end of the last whole word heard.
        partial = text[:cut]
        if cut < len(text) and not text[cut:cut + 1].isspace():
            partial = partial.rsplit(" ", 1)[0] if " " in partial else ""
        if partial.strip():
            heard.append(partial.rstrip(" ,;:"))
        break
    return " ".join(heard).strip()


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def echo_score(caller_text: str, agent_text: str) -> float:
    """Fraction of the caller's words that were in what the agent was saying.
    0.0 = nothing in common; 1.0 = every word could have been the agent."""
    said = words(caller_text)
    if not said:
        return 0.0
    agent = set(words(agent_text))
    return round(sum(w in agent for w in said) / len(said), 2)


ECHO_MIN = 0.6  # at least this share of the caller's words were the agent's: echo


def judge_interruption(caller_text: str, agent_text: str, final: bool) -> str | None:
    """Echo guard (D-019): is speech over the agent a real interruption?
    Returns "real", "echo", "noise", or None for "can't tell yet".
    `final` = the caller's speech is over, so no more words are coming."""
    said = words(caller_text)
    if not said:
        return "noise" if final else None
    if echo_score(caller_text, agent_text) < ECHO_MIN:
        return "real"
    if len(said) >= 2:
        return "echo"
    # One word the agent also said: too little to call it echo.
    return "real" if final else None


def interrupted_note(heard: str) -> dict:
    if heard:
        text = f'The caller interrupted your last reply. They only heard: "{heard}"'
    else:
        text = "The caller interrupted your last reply before hearing any of it."
    return {"role": "system", "content": text}


def for_model(history: list[dict], style: str = "plain") -> list[dict]:
    """History -> chat messages. An entry with a "heard" key was cut off:
    it becomes the full reply plus a note of what was heard. style is how
    the agent's own replies are shown (D-021): "plain" text or "json", the
    reply format."""
    from clinic_voice.facts import reply_json

    messages = []
    for entry in history:
        content = entry["content"]
        if style != "plain" and entry["role"] == "assistant":
            content = reply_json(content, entry.get("details", {}))
        messages.append({"role": entry["role"], "content": content})
        if "heard" in entry:
            messages.append(interrupted_note(entry["heard"]))
    return messages
