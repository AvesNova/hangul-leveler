"""What the words pass decided (docs/glossary.md section 3.4): word corrections and homograph
decisions, each tied to one sentence by its text, so they apply to any text holding that
sentence (a step, a block, a stored page context) and to nothing else."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from leveler.text.names import normalise

KIND_WORD, KIND_TERM = "word", "term"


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
    """For one sentence, whether a term that is also a word is the story's term or the word."""

    sentence: str
    term: str
    use: str  # term | word

    def to_json(self) -> dict:
        return {"kind": KIND_TERM, **self.__dict__}


@dataclass
class Decisions:
    """The decisions of a run, by sentence key."""

    words: dict[str, list[WordFix]] = field(default_factory=dict)
    terms: dict[str, list[TermDecision]] = field(default_factory=dict)

    @classmethod
    def from_json(cls, items: Iterable[dict]) -> Decisions:
        """From the `accepted` items of the words records."""
        decisions = cls()
        for item in items:
            fields = {name: value for name, value in item.items() if name != "kind"}
            if item["kind"] == KIND_WORD:
                decisions.words.setdefault(item["sentence"], []).append(WordFix(**fields))
            else:
                decisions.terms.setdefault(item["sentence"], []).append(TermDecision(**fields))
        return decisions

    def __bool__(self) -> bool:
        return bool(self.words or self.terms)

    def __contains__(self, sentence: str) -> bool:
        return sentence in self.words or sentence in self.terms
