"""Reading and checking a words-pass reply (docs/glossary.md section 3.4).

The schema fixes the form, so `parse_words_reply` only rejects a reply that is not that JSON (the
piece is then retried). `check_words_reply` checks the content against the piece's sentences; a
rejected item is dropped and logged, the rest is kept.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from leveler.books.annotation.steps import written_words
from leveler.books.glossary.decisions import TermDecision, WordFix, sentence_key
from leveler.books.glossary.reader import ReaderUnit
from leveler.books.glossary.reply import ReplyError
from leveler.books.glossary.words_prompt import (
    MAX_GLOSS_WORDS,
    PROBLEMS,
    TERM_FIELDS,
    USES,
    WORD_FIELDS,
)

_LABEL = re.compile(r"S(\d+)")
_CORRECTING = ("wrong_reading", "slang", "dialect")


@dataclass(frozen=True)
class SentenceView:
    """A sentence of the piece with the reader units of its words (offsets into `text`)."""

    text: str
    units: tuple[ReaderUnit, ...]


@dataclass
class CheckedWords:
    accepted: list[dict] = field(default_factory=list)  # `to_json` of the decisions
    problems: list[str] = field(default_factory=list)  # one per dropped item
    warnings: dict[str, int] = field(default_factory=dict)  # counted, items kept
    flagged: int = 0  # homograph occurrences in the piece
    unanswered: int = 0  # of those, with no accepted decision: they stay names


def parse_words_reply(text: str) -> tuple[list[dict], list[dict]]:
    """The reply's `words` and `terms` items, each with all its string fields."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ReplyError(f"invalid JSON ({error})") from None
    if not isinstance(data, dict) or set(data) != {"words", "terms"}:
        raise ReplyError("not an object with words and terms")
    parsed = []
    for key, names in (("words", WORD_FIELDS), ("terms", TERM_FIELDS)):
        entries = data[key]
        if not isinstance(entries, list):
            raise ReplyError(f"{key} is not a list")
        for entry in entries:
            if not isinstance(entry, dict) or not all(
                isinstance(entry.get(name), str) for name in names
            ):
                raise ReplyError(f"bad entry in {key}: {entry!r}")
        parsed.append(entries)
    return parsed[0], parsed[1]


def _sentence_index(label: str, sentences: list[SentenceView]) -> int | None:
    match = _LABEL.fullmatch(label.strip())
    number = int(match.group(1)) if match else 0
    return number - 1 if 1 <= number <= len(sentences) else None


def _stripped(word: str) -> str:
    found = written_words(word.strip())
    return found[0][2] if len(found) == 1 else word.strip()


def _units_of_word(sentence: SentenceView, word: str) -> list[list[ReaderUnit]]:
    """The reader units of each occurrence of the written word in the sentence."""
    return [
        [unit for unit in sentence.units if start <= unit.start and unit.end <= end]
        for start, end, found in written_words(sentence.text)
        if found == word
    ]


def _word_problem(
    item: dict, sentence: SentenceView, word: str, is_word: Callable[[str], bool]
) -> str | None:
    """Why a word item is dropped, or None."""
    problem, lemma, spelling = item["problem"], item["lemma"].strip(), item["spelling"].strip()
    occurrences = _units_of_word(sentence, word)
    if not occurrences:
        return "word not in sentence"
    if problem not in PROBLEMS:
        return "unknown problem"
    if any(unit.kind != "content" for units in occurrences for unit in units):
        return "already a name"
    if problem in _CORRECTING and not lemma:
        return "no lemma"
    if problem == "wrong_reading" and any(
        lemma in {unit.lemma for unit in units} for units in occurrences
    ):
        return "lemma as shown"
    # a form outside the dictionary is only useful to the learner with a meaning; without one it
    # is usually a compound the reader's split already covers (먹어치우다 for 먹다)
    if problem in _CORRECTING and not is_word(lemma) and not item["gloss"].strip():
        return "non-dictionary lemma without a gloss"
    if problem == "typo" and (not spelling or spelling == word):
        return "no spelling"
    if problem == "missed_name" and (not lemma or lemma not in word):
        return "name not in word"
    return None


def check_words_reply(
    words: list[dict],
    terms: list[dict],
    sentences: list[SentenceView],
    is_word: Callable[[str], bool],
) -> CheckedWords:
    """Drop what is not allowed; the accepted items are the decisions to store.
    - a sentence number exists and the word is a whole written word of it (surrounding
      punctuation ignored);
    - a correction has what it needs (a lemma; a spelling for a typo; a name inside its word),
      a wrong_reading's lemma differs from the one shown, a name is not marked already, a
      lemma that is not a dictionary word (`Lexicon.is_word`) comes with a gloss;
    - a term answer matches a flagged occurrence of the sentence; the first answer counts.
    Flagged occurrences with no accepted answer stay names (counted in `unanswered`)."""
    result = CheckedWords()
    seen: set[tuple] = set()
    for item in words:
        index = _sentence_index(item["sentence"], sentences)
        sentence = sentences[index] if index is not None else None
        word = _stripped(item["word"])
        reason = "no such sentence" if sentence is None else None
        if sentence is not None:
            reason = _word_problem(item, sentence, word, is_word)
        key = (item["sentence"], word, item["problem"])
        if reason is None and key in seen:
            reason = "duplicate"
        if reason:
            result.problems.append(f"word {item['problem']} {word}: {reason}")
            continue
        seen.add(key)
        fix = WordFix(
            sentence_key(sentence.text),
            word,
            item["problem"],
            item["lemma"].strip(),
            item["spelling"].strip(),
            item["gloss"].strip(),
        )
        result.accepted.append(fix.to_json())
        if len(fix.gloss.split()) > MAX_GLOSS_WORDS:
            result.warnings["gloss_too_long"] = result.warnings.get("gloss_too_long", 0) + 1
    answered: set[tuple[int, str]] = set()
    for item in terms:
        index = _sentence_index(item["sentence"], sentences)
        sentence = sentences[index] if index is not None else None
        term = item["term"].strip().removeprefix("「").removesuffix("」").removesuffix("?")
        reason = None
        if sentence is None:
            reason = "no such sentence"
        elif not any(unit.homograph and unit.lemma == term for unit in sentence.units):
            reason = "not a flagged term of the sentence"
        elif item["use"] not in USES:
            reason = "unknown use"
        elif (index, term) in answered:
            reason = "duplicate"
        if reason:
            result.problems.append(f"term {term}: {reason}")
            continue
        answered.add((index, term))
        result.accepted.append(
            TermDecision(sentence_key(sentence.text), term, item["use"]).to_json()
        )
    for index, sentence in enumerate(sentences):
        for unit in sentence.units:
            if unit.homograph:
                result.flagged += 1
                result.unanswered += (index, unit.lemma) not in answered
    return result
