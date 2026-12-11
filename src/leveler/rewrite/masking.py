"""Names hidden from the closed-book quiz filter.

The closed-book filter answers the quiz without the text, to catch questions whose wording
gives the answer away. A model that has read the published novel answers from memory instead,
and the filter then drops good questions. So in that test only, every name and invented term
of the story is replaced by an invented placeholder, the same one wherever it occurs in the
quiz, and the model is told the story is unpublished. The open-book filter and the reader's
quiz see the questions as written.

Names come from the book's names list (Korean, as in the text) and from the quiz writer, which
lists the spellings it used (it often romanises names in English questions).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .questions import Question

# Invented, neutral names: no meaning in English or Korean, not names of the book.
PLACEHOLDERS = (
    "Orvel", "Semra", "Dukan", "Filo", "Marrek", "Tesh", "Ilvo", "Pavana", "Corran", "Unda",
    "Brask", "Yeven", "Lomi", "Kestrin", "Avit", "Nolle", "Garro", "Hesk", "Wenna", "Tirso",
)  # fmt: skip

# Capitalised words that start English questions and options (numbers among them, so an
# option that is a number stays readable); not names.
_COMMON_CAPITALISED = frozenset(
    "A An The I In On At By To For Of With As If After Before Because Why What How Which Who "
    "Whom Whose When Where According She He They It We You His Her Their Its Our Your Was Were "
    "Did Does Do Is Are Has Had Have Not No Yes None Both All Only Some Each Every Many Most "
    "One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Twenty Hundred First Second "
    "Third Last Once Twice".split()
)


def placeholder(number: int) -> str:
    if number < len(PLACEHOLDERS):
        return PLACEHOLDERS[number]
    return f"{PLACEHOLDERS[number % len(PLACEHOLDERS)]}{number // len(PLACEHOLDERS) + 1}"


def _pattern(name: str) -> re.Pattern:
    """A Latin-script name as a whole word, also with a plural or possessive ending; a Korean
    name anywhere (particles attach to it)."""
    if re.search(r"[A-Za-z]", name):
        return re.compile(rf"(?<!\w){re.escape(name)}(?=(?:e?s)?(?!\w))")
    return re.compile(re.escape(name))


def mask_names(
    questions: list[Question], names: Iterable[str]
) -> tuple[list[Question], dict[str, str]]:
    """The questions with every name replaced by a placeholder, and name -> placeholder for the
    names that occurred. Longer names are replaced first, so a full name is never split."""
    ordered = sorted({name.strip() for name in names if name.strip()}, key=lambda n: (-len(n), n))
    patterns = [(name, _pattern(name)) for name in ordered]
    masks: dict[str, str] = {}

    def masked(text: str) -> str:
        for name, pattern in patterns:
            if pattern.search(text):
                masks.setdefault(name, placeholder(len(masks)))
                text = pattern.sub(masks[name], text)
        return text

    result = [
        replace(q, question=masked(q.question), options=tuple(masked(o) for o in q.options))
        for q in questions
    ]
    return result, masks


def capitalised_names(questions: list[Question]) -> list[str]:
    """Names guessed from English questions written before the quiz writer listed its names:
    runs of capitalised words, leaving out common words that start a sentence. Over-inclusive
    by design (a place such as Earth is masked too)."""
    found: dict[str, None] = {}
    for question in questions:
        for text in (question.question, *question.options):
            for match in re.finditer(r"[A-Z][\w\-]*(?:\s+[A-Z][\w\-]*)*", text):
                words = match.group().split()
                while words and words[0] in _COMMON_CAPITALISED:
                    words = words[1:]
                if words:
                    found[" ".join(words)] = None
    names = list(found)
    return [n for n in names if not (n.endswith("s") and n[:-1] in found)]
