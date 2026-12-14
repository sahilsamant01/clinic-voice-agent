import pytest

from clinic_voice.chunker import first_sentence


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Sure, what time works? I can", ("Sure, what time works?", "I can")),
        ("Thank you. What time?", ("Thank you.", "What time?")),
        ("That's great! See you", ("That's great!", "See you")),
        ("Really?! Okay then", ("Really?!", "Okay then")),
        # Not finished yet: no whitespace after the full stop.
        ("What time on Thursday would you prefer?", None),
        ("Sure, what time", None),
        ("", None),
        # Numbers and times are not sentence ends.
        ("Is 10.30 okay for you? Or", ("Is 10.30 okay for you?", "Or")),
        ("How about 9 a.m. on Thursday? Or", ("How about 9 a.m. on Thursday?", "Or")),
        # Titles and abbreviations are not sentence ends.
        ("You will see Dr. Smith on Monday. Is", ("You will see Dr. Smith on Monday.", "Is")),
        ("Ms. Lee is free. Shall", ("Ms. Lee is free.", "Shall")),
        # Too short to be worth its own Flush: joined to the next sentence.
        ("Hi. How can I help? With", ("Hi. How can I help?", "With")),
        ("Okay. Sure.", None),
    ],
)
def test_first_sentence(text, expected):
    assert first_sentence(text) == expected


def test_streaming_pieces_find_the_end_only_once_it_is_certain():
    pieces = ["Sure", ", what", " time on", " Thursday?", " I can", " check."]
    buffer, found_at = "", None
    for i, piece in enumerate(pieces):
        buffer += piece
        if first_sentence(buffer):
            found_at = i
            break
    # "Thursday?" arrives at piece 3, but only piece 4's leading space
    # proves the sentence is over.
    assert found_at == 4
    assert first_sentence(buffer) == ("Sure, what time on Thursday?", "I can")
