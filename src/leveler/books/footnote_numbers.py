"""Footnote numbers left on words in a text without markup ("루서델1에 갔다"), found at import."""

from __future__ import annotations

import re

FEWEST_NUMBERS = 3  # a shorter run may be chance
_NUMBERED_WORD = re.compile(r"([가-힣]+)([0-9]{1,3})(?![0-9A-Za-z])")


def without_footnote_numbers(paragraphs: list[str]) -> tuple[list[str], int]:
    """A chapter's paragraphs without its footnote numbers, and how many were taken out: the
    numbers written directly after a word that run 1, 2, 3... in reading order, when there are at
    least `FEWEST_NUMBERS`, each on another word (제1조, 제2조, 제3조 is ordinary text), and only
    one such run can be read (고3 between the second and the fourth note could be the third).
    Every other number stays (코로나19)."""
    numbered = [
        (index, match)
        for index, paragraph in enumerate(paragraphs)
        for match in _NUMBERED_WORD.finditer(paragraph)
    ]
    run: list[tuple[int, re.Match]] = []  # each number at the first place it can have
    for place in numbered:
        if int(place[1].group(2)) == len(run) + 1:
            run.append(place)
    from_the_end: list[tuple[int, re.Match]] = []  # each at the last place it can have
    for place in reversed(numbered):
        if int(place[1].group(2)) == len(run) - len(from_the_end):
            from_the_end.append(place)
    words = {match.group(1) for _, match in run}
    if len(run) < FEWEST_NUMBERS or len(words) < len(run) or run != from_the_end[::-1]:
        return paragraphs, 0
    cleaned = list(paragraphs)
    for index, match in from_the_end:  # the places before a number stay as they are
        text = cleaned[index]
        cleaned[index] = text[: match.start(2)] + text[match.end(2) :]
    return cleaned, len(run)
