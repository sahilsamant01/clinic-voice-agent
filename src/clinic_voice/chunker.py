"""Find where the first sentence of a streaming reply ends (D-010).

The reply arrives a few words at a time. As soon as the first sentence is
complete we send it to text-to-speech, while the LLM is still writing the
rest. Sending too EARLY is worse than too late: a split in "Dr. | Smith"
makes the voice pause in the wrong place and costs a Flush (20 a minute).

A sentence ends at . ! or ? when ALL of these hold:
  - whitespace follows (so "10.30" and "e.g.," never end a sentence, and we
    wait for the next piece to see what follows the full stop)
  - the word before it is not a known abbreviation ("Dr.", "a.m.")
  - the sentence so far is at least MIN_CHARS long ("Hi." alone is too
    short to be worth its own Flush; it is joined to what follows)
"""

import re

MIN_CHARS = 8
ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "st", "a.m", "p.m", "e.g", "i.e", "etc", "no", "approx"}

_END = re.compile(r"[.!?]+(?=\s)")


def first_sentence(text: str) -> tuple[str, str] | None:
    """Split `text` into (first complete sentence, the rest), or None if no
    sentence has finished yet."""
    for match in _END.finditer(text):
        end = match.end()
        head = text[:end].strip()
        if len(head) < MIN_CHARS:
            continue
        if match.group().startswith("."):
            word = head[:-1].rsplit(None, 1)[-1].lower() if head[:-1].split() else ""
            if word.rstrip(".") in ABBREVIATIONS or word in ABBREVIATIONS:
                continue
        return head, text[end:].lstrip()
    return None
