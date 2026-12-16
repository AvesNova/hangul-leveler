"""A quiz question whose correct option stands out by its length, and the merge of its repair.

Quiz writers tend to make the correct option the longest (it carries the true detail, the
wrong ones are trimmed), so a reader can answer by picking the longest option without reading.
Code only finds such questions and merges the writer's repaired options back
(`questions.repair_option_lengths` makes the one repair call); it never edits an option.

Lengths are characters of the stripped option text.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .questions import Question

# The correct option stands out when it is strictly the longest and is both at least
# ANSWER_LENGTH_RATIO times as long as the longest wrong option and at least
# ANSWER_LENGTH_MARGIN characters longer than it. The margin keeps short answers (6 against 5
# characters) from being flagged; the ratio keeps long options a few words apart from being.
ANSWER_LENGTH_RATIO = 1.25
ANSWER_LENGTH_MARGIN = 8

LETTERS = "ABCDE"


def answer_stands_out(question: Question) -> bool:
    """Whether the correct option can be picked by its length (the rule above). False for a
    question without options or whose answer is not one of its options."""
    lengths = [len(option.strip()) for option in question.options]
    right = LETTERS.find(question.answer)
    if right < 0 or right >= len(lengths) or len(lengths) < 2:
        return False
    longest_wrong = max(length for index, length in enumerate(lengths) if index != right)
    return (
        lengths[right] > longest_wrong
        and lengths[right] >= ANSWER_LENGTH_RATIO * longest_wrong
        and lengths[right] - longest_wrong >= ANSWER_LENGTH_MARGIN
    )


def standing_out(questions: list[Question]) -> list[int]:
    """The numbers (from 1, as the questions are listed) of the questions whose correct
    option stands out by length."""
    return [number for number, q in enumerate(questions, 1) if answer_stands_out(q)]


def repair_listing(questions: list[Question], numbers: list[int]) -> str:
    """The questions to repair as the writer is shown them: each under its number in the
    written quiz, with its options, the correct letter and its source paragraphs."""
    lines = []
    for number in numbers:
        question = questions[number - 1]
        lines.append(f"{number}. {question.question}")
        for letter, option in zip(LETTERS, question.options, strict=False):
            lines.append(f"   {letter}. {option}")
        lines.append(f"   Correct: {question.answer}")
        lines.append(f"   Source paragraphs: {', '.join(str(p) for p in question.paragraphs)}")
    return "\n".join(lines)


def _usable(original: Question, repaired: object) -> bool:
    """A repair that can replace the original: the same answer letter and as many options,
    each non-empty text."""
    if not isinstance(repaired, dict):
        return False
    options = repaired.get("options")
    return (
        repaired.get("answer") == original.answer
        and isinstance(options, list)
        and len(options) == len(original.options)
        and all(isinstance(option, str) and option.strip() for option in options)
    )


def merge_repairs(
    questions: list[Question], numbers: list[int], repaired: list
) -> tuple[list[Question], list[int]]:
    """The questions with the repaired options put in, and the numbers of those replaced.
    `numbers`: the questions that were sent for repair; `repaired`: the reply's items
    ({number, options, answer}). A question keeps its wording, answer and paragraphs. The
    original stays when its repair is missing, malformed, given twice, or changes the answer
    letter; an item for a question that was not sent is ignored."""
    by_number: dict[int, list] = {}
    for item in repaired:
        if isinstance(item, dict) and item.get("number") in numbers:
            by_number.setdefault(item["number"], []).append(item)
    merged = list(questions)
    replaced = []
    for number in numbers:
        items = by_number.get(number, [])
        original = questions[number - 1]
        if len(items) == 1 and _usable(original, items[0]):
            merged[number - 1] = replace(original, options=tuple(items[0]["options"]))
            replaced.append(number)
    return merged, replaced
