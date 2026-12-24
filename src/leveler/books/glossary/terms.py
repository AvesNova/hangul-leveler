"""The running list of terms (docs/glossary.md section 3.1): what a step's answer adds to it.

A term is a name, an invented word, a title (a name made of ordinary words, such as a dream's
or a book's title), or an alias of a listed term. Titles are kept for the rewriter and the
descriptions; the reader and scorer read their dictionary words as ordinary text, and treat
their other words as names (룰러 of 로드 룰러, a transliteration: read by sounding it out).
It keeps the step (and chapter) it was first listed in, and every description update with the
step that made it. The list is rebuilt by folding the accepted items of each step's record in
order, so it never depends on a stored copy.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

KIND_NAME = "name"
KIND_INVENTED = "invented"
KIND_ALIAS = "alias"
KIND_TITLE = "title"
KIND_UPDATE = "update"  # a proposal's kind only: it changes a listed term


@dataclass(frozen=True)
class Proposal:
    """One item of a step's answer: a new term, or an update of a listed one."""

    kind: str
    term: str
    description: str = ""  # an alias has none
    gloss: str | None = None  # invented terms only
    alias_of: str | None = None  # aliases only

    def to_json(self) -> dict:
        return {
            "kind": self.kind,
            "term": self.term,
            "description": self.description,
            "gloss": self.gloss,
            "alias_of": self.alias_of,
        }

    @classmethod
    def from_json(cls, data: dict) -> Proposal:
        return cls(data["kind"], data["term"], data["description"], data["gloss"], data["alias_of"])


@dataclass
class Term:
    term: str
    kind: str  # name, invented, title or alias
    description: str  # the latest one
    step: int  # first listed in this step
    chapter: int  # ... of this chapter (0-based index, as in the reader's URL)
    gloss: str | None = None
    alias_of: str | None = None
    updates: list[tuple[int, str]] = field(default_factory=list)  # (step, new description)

    def to_json(self) -> dict:
        return {
            "term": self.term,
            "kind": self.kind,
            "gloss": self.gloss,
            "description": self.description,
            "alias_of": self.alias_of,
            "step": self.step,
            "chapter": self.chapter,
            "updates": [{"step": step, "description": text} for step, text in self.updates],
        }

    @classmethod
    def from_json(cls, data: dict) -> Term:
        return cls(
            data["term"],
            data["kind"],
            data["description"],
            data["step"],
            data["chapter"],
            data.get("gloss"),
            data.get("alias_of"),
            [(update["step"], update["description"]) for update in data.get("updates", [])],
        )


def listed_step(entry: Term) -> int:
    return entry.step


class TermList:
    """The terms listed so far, in the order they were listed."""

    def __init__(self, terms: list[Term] | None = None):
        self.by_term = {term.term: term for term in terms or []}

    def __iter__(self) -> Iterator[Term]:
        return iter(self.by_term.values())

    def __len__(self) -> int:
        return len(self.by_term)

    def __contains__(self, term: object) -> bool:
        return term in self.by_term

    def __getitem__(self, term: str) -> Term:
        return self.by_term[term]

    def term_set(
        self,
        unmatched: Callable[[str], Iterable[str]],
        through_step: int | None = None,
        applies_from: Callable[[Term], int] = listed_step,
    ) -> frozenset[str]:
        """The terms the reader treats as names, those that apply up to `through_step` (all when
        None; a term applies from `applies_from(term)`, by default the step it was listed in).
        Of a title, or an alias of one, only the words `unmatched` finds in it (words that match
        no dictionary entry, `occurrences.unmatched_words`) are names: its other words are read
        as text."""
        names = set()
        for entry in self:
            if through_step is not None and applies_from(entry) > through_step:
                continue
            if self.is_title(entry):
                names.update(unmatched(entry.term))
            else:
                names.add(entry.term)
        return frozenset(names)

    def invented_set(
        self, through_step: int | None = None, applies_from: Callable[[Term], int] = listed_step
    ) -> frozenset[str]:
        """The invented terms that apply up to `through_step` (all when None; see `term_set`):
        the terms that may follow a digit in their eojeol, as a unit does (50박싱)."""
        return frozenset(
            entry.term
            for entry in self
            if entry.kind == KIND_INVENTED
            and (through_step is None or applies_from(entry) <= through_step)
        )

    def is_title(self, entry: Term) -> bool:
        """A title, or an alias of one."""
        if entry.kind == KIND_ALIAS and entry.alias_of in self.by_term:
            entry = self.by_term[entry.alias_of]
        return entry.kind == KIND_TITLE

    def fold(self, proposals: list[Proposal], step: int, chapter: int) -> None:
        """Add a step's accepted proposals: new terms, and updates of listed ones."""
        for proposal in proposals:
            if proposal.kind == KIND_UPDATE:
                entry = self.by_term[proposal.term]
                entry.description = proposal.description
                entry.updates.append((step, proposal.description))
            else:
                self.by_term[proposal.term] = Term(
                    proposal.term,
                    proposal.kind,
                    proposal.description,
                    step,
                    chapter,
                    proposal.gloss,
                    proposal.alias_of,
                )

    def to_json(self) -> dict:
        return {"terms": [entry.to_json() for entry in self]}

    @classmethod
    def from_json(cls, data: dict) -> TermList:
        return cls([Term.from_json(entry) for entry in data["terms"]])
