"""Reading and checking an ambiguity-pass reply (docs/glossary.md section 3.3).

`parse_ambiguity_reply` rejects a reply that is not the schema's JSON (the batch is then
retried). `check_ambiguity_reply` turns each answer into a decision or drops it with a reason;
the rest of the batch is kept.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from leveler.books.glossary.ambiguity import KIND_HOMOGRAPH, AmbiguityItem
from leveler.books.glossary.ambiguity_prompt import (
    ANSWER_FIELDS,
    CHOICE_A,
    CHOICE_B,
    CHOICES,
    item_label,
)
from leveler.books.glossary.decisions import (
    USE_TERM,
    USE_WORD,
    ReadingCorrection,
    TermDecision,
)
from leveler.books.glossary.reply import ReplyError


@dataclass
class CheckedAnswers:
    accepted: list[dict] = field(default_factory=list)  # `to_json` of the decisions
    problems: list[str] = field(default_factory=list)  # one per dropped answer
    choices: Counter = field(default_factory=Counter)  # A, B, neither: valid answers counted
    unanswered: int = 0  # items with no valid answer


def parse_ambiguity_reply(text: str) -> list[dict]:
    """The reply's answers, each with all its string fields and a known choice."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ReplyError(f"invalid JSON ({error})") from None
    if not isinstance(data, dict) or set(data) != {"answers"}:
        raise ReplyError("not an object with answers")
    answers = data["answers"]
    if not isinstance(answers, list):
        raise ReplyError("answers is not a list")
    for answer in answers:
        if not isinstance(answer, dict) or not all(
            isinstance(answer.get(name), str) for name in ANSWER_FIELDS
        ):
            raise ReplyError(f"bad answer: {answer!r}")
        if answer["choice"] not in CHOICES:
            raise ReplyError(f"unknown choice: {answer['choice']!r}")
    return answers


def _decision(
    item: AmbiguityItem, choice: str, lemma: str, is_word: Callable[[str], bool]
) -> tuple[dict | None, str | None]:
    """(the decision's JSON or None, the reason it is dropped or None)."""
    homograph = item.kind == KIND_HOMOGRAPH
    if choice == CHOICE_A:
        return (
            (TermDecision(item.key, item.shown, item.word, USE_TERM).to_json(), None)
            if homograph
            else (
                None,
                None,
            )
        )
    if choice == CHOICE_B:
        if homograph:
            return TermDecision(item.key, item.shown, item.word, USE_WORD).to_json(), None
        return ReadingCorrection(item.key, item.word, item.other).to_json(), None
    if homograph:
        return None, "neither for a term"
    if not lemma:
        return None, "no lemma"
    if lemma == item.shown:
        return None, "lemma as shown"
    if not is_word(lemma):
        return None, "not a dictionary word"
    return ReadingCorrection(item.key, item.word, lemma).to_json(), None


def check_ambiguity_reply(
    answers: list[dict], items: Sequence[AmbiguityItem], is_word: Callable[[str], bool]
) -> CheckedAnswers:
    """Each answer to a decision, or dropped with a reason:
    - the item id is one of the batch's, and the first answer to an item counts;
    - A keeps the reading shown: no decision for a ㄹ item; the story's term for a homograph;
    - B is the other reading: a reading correction to the ㄹ item's other lemma; the ordinary
      word for a homograph;
    - "neither" on a ㄹ item is a reading correction to the lemma given, when it is not empty,
      not the one shown and a word (`Lexicon.is_word`); for a homograph it is dropped.
    Items with no valid answer are counted in `unanswered`."""
    by_label = {item_label(number): item for number, item in enumerate(items, start=1)}
    result = CheckedAnswers()
    answered: set[str] = set()
    for answer in answers:
        label, choice, lemma = answer["item"].strip(), answer["choice"], answer["lemma"].strip()
        item = by_label.get(label)
        if item is None:
            result.problems.append(f"item {label}: unknown item")
            continue
        if label in answered:
            result.problems.append(f"{item.kind} {item.word}: duplicate answer")
            continue
        answered.add(label)
        decision, reason = _decision(item, choice, lemma, is_word)
        result.choices[choice] += 1
        if reason:
            result.problems.append(f"{item.kind} {item.word}: {reason}")
        elif decision:
            result.accepted.append(decision)
    result.unanswered = len(items) - len(answered)
    return result
