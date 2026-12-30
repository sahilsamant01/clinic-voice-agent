"""A caller's phone number, from their own words (D-046 step 3).

Code reads the digits from the transcript, never from the model: models
drop and reorder digits. Deepgram's smart_format usually writes spoken
numbers as digits ("0412 345 678"); number words, "oh", "double" and
"triple" are read too, in case it doesn't. Only an Australian number
counts: 10 digits starting 02, 03, 04, 07 or 08 (+61 becomes 0).
"""

import re

_WORD_DIGITS = {"zero": "0", "oh": "0", "o": "0", "nought": "0", "one": "1", "two": "2", "three": "3",
                "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_REPEAT = {"double": 2, "triple": 3}
_VALID = re.compile(r"0[23478]\d{8}")


def phone_from_words(text: str) -> str | None:
    """The 10 digits the caller said, or None when they don't make an
    Australian number (too few, too many, or a wrong start)."""
    t = text.lower()
    digits, repeat = [], 1
    for token in re.findall(r"\d+|[a-z]+", t):
        if token in _REPEAT:
            repeat = _REPEAT[token]
            continue
        said = token if token.isdigit() else _WORD_DIGITS.get(token)
        if said is None:
            repeat = 1      # a word between: "double" applies to the next digit only
            continue
        digits.append(said[0] * repeat + said[1:])
        repeat = 1
    number = "".join(digits)
    if number.startswith("61") and len(number) == 11:
        number = "0" + number[2:]   # "+61 412 ...": the plus is not a digit
    return number if _VALID.fullmatch(number) else None


def grouped(number: str) -> list[str]:
    """How people say it: mobiles 4-3-3 (0412 345 678), others 2-4-4
    (02 9876 5432)."""
    if number.startswith("04"):
        return [number[:4], number[4:7], number[7:]]
    return [number[:2], number[2:6], number[6:]]


def spoken_number(number: str) -> str:
    """'0 4 1 2, 3 4 5, 6 7 8': each digit on its own, so it is read
    digit by digit, with a pause between groups."""
    return ", ".join(" ".join(g) for g in grouped(number))
