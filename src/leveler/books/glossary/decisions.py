"""What the ambiguity pass decided (docs/glossary.md section 3.3): reading corrections of verb
forms with a dropped ㄹ and homograph decisions, each tied to one sentence by its text, so they
apply to any text holding that sentence (a step, a block, a stored page context) and to nothing
else."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from leveler.text.names import normalise

KIND_WORD, KIND_TERM = "word", "term"  # the `kind` of a stored decision
USE_TERM, USE_WORD = "term", "word"  # a TermDecision's `use`
WRONG_READING = "wrong_reading"  # the `problem` of every stored reading correction


def sentence_key(sentence: str) -> str:
    """How a sentence is identified: its normalised text without surrounding whitespace."""
    return normalise(sentence).strip()


@dataclass(frozen=True)
class ReadingCorrection:
    """For one written word of a sentence, the dictionary form the reader shows in place of the
    analyser's (사는 read as 사다 where it is 살다)."""

    sentence: str  # the sentence's key
    word: str  # as written, without surrounding punctuation
    lemma: str  # the dictionary form to show

    def to_json(self) -> dict:
        return {
            "kind": KIND_WORD,
            "sentence": self.sentence,
            "word": self.word,
            "problem": WRONG_READING,
            "lemma": self.lemma,
            "spelling": "",
            "gloss": "",
        }

    @classmethod
    def from_json(cls, item: dict) -> ReadingCorrection:
        """From `to_json`'s form; raises ValueError for anything else."""
        correction = cls(item["sentence"], item["word"], item["lemma"])
        if item != correction.to_json():
            raise ValueError(f"not a reading correction: {item!r}")
        return correction


@dataclass(frozen=True)
class TermDecision:
    """For one written word of a sentence, whether a term that is also a word is the story's
    term or the word (a sentence can use it both ways: 바다는 바다를 좋아한다)."""

    sentence: str
    term: str
    word: str  # as written, without surrounding punctuation (as ReadingCorrection.word)
    use: str  # USE_TERM | USE_WORD

    def to_json(self) -> dict:
        return {"kind": KIND_TERM, **self.__dict__}


@dataclass
class Decisions:
    """The decisions of a run, by sentence key."""

    readings: dict[str, list[ReadingCorrection]] = field(default_factory=dict)
    terms: dict[str, list[TermDecision]] = field(default_factory=dict)

    @classmethod
    def from_records(cls, records: Iterable[dict]) -> Decisions:
        """From the `accepted` items of ambiguity records, in the order given."""
        return cls.from_json(item for record in records for item in record["accepted"])

    @classmethod
    def from_json(cls, items: Iterable[dict]) -> Decisions:
        """From `accepted` items (`to_json` of the decisions)."""
        decisions = cls()
        for item in items:
            if item["kind"] == KIND_WORD:
                correction = ReadingCorrection.from_json(item)
                decisions.readings.setdefault(correction.sentence, []).append(correction)
            else:
                fields = {name: value for name, value in item.items() if name != "kind"}
                decisions.terms.setdefault(item["sentence"], []).append(TermDecision(**fields))
        return decisions

    def then(self, later: Decisions) -> Decisions:
        """These decisions and then `later`'s: within a sentence, these apply first."""
        merged = Decisions()
        for name in ("readings", "terms"):
            table = getattr(merged, name)
            for source in (getattr(self, name), getattr(later, name)):
                for sentence, items in source.items():
                    table.setdefault(sentence, []).extend(items)
        return merged

    @property
    def count(self) -> int:
        return sum(len(items) for table in (self.readings, self.terms) for items in table.values())

    def __bool__(self) -> bool:
        return bool(self.readings or self.terms)

    def __contains__(self, sentence: str) -> bool:
        return sentence in self.readings or sentence in self.terms
