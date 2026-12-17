"""What the ambiguity and words passes decided (docs/glossary.md sections 3.3 and 3.4): word
corrections and homograph decisions, each tied to one sentence by its text, so they apply to any
text holding that sentence (a step, a block, a stored page context) and to nothing else."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from leveler.text.names import normalise

KIND_WORD, KIND_TERM = "word", "term"
USE_TERM, USE_WORD = "term", "word"  # a TermDecision's `use`


def sentence_key(sentence: str) -> str:
    """How a sentence is identified: its normalised text without surrounding whitespace."""
    return normalise(sentence).strip()


@dataclass(frozen=True)
class WordFix:
    """One written word of a sentence the model found wrong (`problem` as in the prompt)."""

    sentence: str  # the sentence's key
    word: str  # as written, without surrounding punctuation
    problem: str
    lemma: str = ""
    spelling: str = ""
    gloss: str = ""

    def to_json(self) -> dict:
        return {"kind": KIND_WORD, **self.__dict__}


@dataclass(frozen=True)
class TermDecision:
    """For one written word of a sentence, whether a term that is also a word is the story's
    term or the word (a sentence can use it both ways: 바다는 바다를 좋아한다)."""

    sentence: str
    term: str
    word: str  # as written, without surrounding punctuation (as WordFix.word)
    use: str  # USE_TERM | USE_WORD

    def to_json(self) -> dict:
        return {"kind": KIND_TERM, **self.__dict__}


@dataclass
class Decisions:
    """The decisions of a run, by sentence key."""

    words: dict[str, list[WordFix]] = field(default_factory=dict)
    terms: dict[str, list[TermDecision]] = field(default_factory=dict)

    @classmethod
    def from_records(cls, *record_lists: Iterable[dict]) -> Decisions:
        """From the `accepted` items of the records of each list, in the order given (within a
        sentence, earlier lists apply first)."""
        return cls.from_json(
            item for records in record_lists for record in records for item in record["accepted"]
        )

    @classmethod
    def from_json(cls, items: Iterable[dict]) -> Decisions:
        """From `accepted` items (`to_json` of the decisions)."""
        decisions = cls()
        for item in items:
            fields = {name: value for name, value in item.items() if name != "kind"}
            if item["kind"] == KIND_WORD:
                decisions.words.setdefault(item["sentence"], []).append(WordFix(**fields))
            else:
                decisions.terms.setdefault(item["sentence"], []).append(TermDecision(**fields))
        return decisions

    def then(self, later: Decisions) -> Decisions:
        """These decisions and then `later`'s: within a sentence, these apply first."""
        merged = Decisions()
        for name in ("words", "terms"):
            table = getattr(merged, name)
            for source in (getattr(self, name), getattr(later, name)):
                for sentence, items in source.items():
                    table.setdefault(sentence, []).extend(items)
        return merged

    @property
    def count(self) -> int:
        return sum(len(items) for table in (self.words, self.terms) for items in table.values())

    @property
    def decided_words(self) -> frozenset[tuple[str, str]]:
        """(sentence key, written word) of every decision."""
        return frozenset(
            (sentence, item.word)
            for table in (self.words, self.terms)
            for sentence, items in table.items()
            for item in items
        )

    def __bool__(self) -> bool:
        return bool(self.words or self.terms)

    def __contains__(self, sentence: str) -> bool:
        return sentence in self.words or sentence in self.terms
