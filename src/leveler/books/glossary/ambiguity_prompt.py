"""The ambiguity pass's request (docs/glossary.md section 3.3): system prompt, answer schema and
user message. The system prompt is the same for every call of a run, so hosts can cache it;
change it only together with `AMBIGUITY_PROMPT_VERSION`."""

from __future__ import annotations

from collections.abc import Sequence

from leveler.books.glossary.ambiguity import AmbiguityItem
from leveler.rewrite.providers import json_schema_format

AMBIGUITY_PROMPT_VERSION = "glossary-v0-ambiguity"

CHOICES = ("A", "B", "neither")
CHOICE_A, CHOICE_B, CHOICE_NEITHER = CHOICES
ANSWER_FIELDS = ("item", "choice", "lemma")

SYSTEM_PROMPT = """\
You resolve ambiguous words in Korean text for a learner's reader.
Each item gives a target sentence (the line starting TARGET:) with one written word marked 「…」,
and sometimes nearby sentences of the same text marked (context). Decide which reading of the
marked word the target sentence uses: choice A, choice B, or "neither" (then give the correct
dictionary form in "lemma"; otherwise leave "lemma" empty).
Judge only the marked word, from its meaning in the sentence. Context sentences are there to
help; do not analyse them. Items are independent of each other.
Reply with JSON only: {"answers": [{"item": "I1", "choice": "A", "lemma": ""}, ...]}, one answer
per item, in order.
"""

AMBIGUITY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answers"],
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": list(ANSWER_FIELDS),
                "properties": {
                    "item": {"type": "string"},
                    "choice": {"type": "string", "enum": list(CHOICES)},
                    "lemma": {"type": "string"},
                },
            },
        }
    },
}

AMBIGUITY_RESPONSE_FORMAT = json_schema_format("ambiguity", AMBIGUITY_SCHEMA)


def item_label(number: int) -> str:
    """The id an item has in a request: I1, I2 ... in the order of the batch."""
    return f"I{number}"


def item_text(number: int, item: AmbiguityItem) -> str:
    choices = "; ".join(
        f"{letter} = {text}" for letter, text in zip("AB", item.choices, strict=True)
    )
    lines = [f"Item {item_label(number)}. Choices: {choices}"]
    lines += [f"(context) {sentence}" for sentence in item.context_before]
    lines.append(f"TARGET: {item.target}")
    lines += [f"(context) {sentence}" for sentence in item.context_after]
    return "\n".join(lines)


def user_message(items: Sequence[AmbiguityItem]) -> str:
    """The items of a batch, numbered from I1, separated by blank lines."""
    return "\n\n".join(item_text(number, item) for number, item in enumerate(items, start=1))
