"""Where the terms occur in a step (docs/glossary.md section 3.2). Free: no model call.

The names mechanism (`leveler.text.names`, the analyser) does the work: a Resolver whose
`names` are the terms forces each term to one unit at the start of a word (not after a letter
or digit), only when nothing but particles, the copula or endings follow it in the word, and
longest first, so 서점 does not match inside 푸른달 서점 nor 비 inside 신비. An occurrence is a
unit of that Resolver that is one of the terms.

Homograph flag: a term that is also a dictionary word (`Lexicon.is_word`: in KRDict or
frequent: 하늘, 별) may be the ordinary word at an occurrence. Its occurrences are flagged.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache

from leveler.books.annotation.steps import Step
from leveler.text import names, tags
from leveler.text.lexicon.table import Resolved
from leveler.text.resolver import Resolver


@dataclass(frozen=True)
class StepUnit:
    """A resolved unit with its span in the step text (`Step.text`)."""

    start: int
    end: int
    resolved: Resolved

    @property
    def term_form(self) -> str:
        """For a term unit, the term: its first morpheme, the forced name as written (spaces
        of a multi-word name included), without a suffix the unit carries."""
        return names.normalise(self.resolved.unit.morphs[0].form)


@dataclass(frozen=True)
class Occurrence:
    term: str
    start: int  # step-text offsets
    end: int
    homograph: bool  # the term is also a dictionary word: the name or the word here?


def resolver_with_terms(
    base: Resolver, terms: Iterable[str], after_digits: Iterable[str] = ()
) -> Resolver:
    """A Resolver with `terms` as its names (`after_digits` those that may follow a digit),
    sharing the base's correction index (building it takes a moment)."""
    resolver = Resolver(base.analyser, base.lexicon, frozenset(terms), frozenset(after_digits))
    resolver.corrections = base.corrections
    return resolver


_HANGUL_WORD = re.compile(r"[\uac00-\ud7a3]+")


def unexplained_span(text: str, resolved: Resolved) -> tuple[int, int] | None:
    """The span in `text` of a unit that is a content word matching no dictionary entry (match
    "none") and is Hangul only; else None."""
    if resolved.match != "none" or resolved.unit.category != tags.CONTENT:
        return None
    morphs = resolved.unit.morphs
    start, end = min(morph.start for morph in morphs), max(morph.end for morph in morphs)
    return (start, end) if _HANGUL_WORD.fullmatch(text[start:end]) else None


def unexplained_word(text: str, resolved: Resolved) -> str | None:
    """The written form of a unit of `text` when `unexplained_span` finds one; else None."""
    span = unexplained_span(text, resolved)
    return text[span[0] : span[1]] if span else None


def unmatched_words(resolver: Resolver) -> Callable[[str], frozenset[str]]:
    """A cached function: the Hangul content words of a text that `resolver` matches to no
    dictionary entry (match "none"), as written: 룰러 in 로드 룰러, nothing in 로드 룰러의 금고's
    금고 or in 믿는 (믿다)."""

    @cache
    def unmatched(text: str) -> frozenset[str]:
        text = names.normalise(text)
        words = (
            unexplained_word(text, resolved)
            for resolved in resolver.resolve(text, prefer_longest=True)
        )
        return frozenset(word for word in words if word is not None)

    return unmatched


def step_units(step: Step, resolver: Resolver) -> list[StepUnit]:
    """Every unit of the step, each piece resolved separately (offsets map back to blocks)."""
    units = []
    for piece, offset in zip(step.pieces, step.piece_offsets(), strict=True):
        for resolved in resolver.resolve(piece.text, prefer_longest=True):
            morphs = resolved.unit.morphs
            start = offset + min(morph.start for morph in morphs)
            end = offset + max(morph.end for morph in morphs)
            units.append(StepUnit(start, end, resolved))
    return units


def term_units(units: list[StepUnit], terms: frozenset[str]) -> list[StepUnit]:
    """The units that are a term, narrowed to the term itself: a proper-noun unit whose first
    morpheme (the forced name, spaces of a multi-word name included) is listed. A suffix the
    analyser keeps in the unit (루미나크들: plural 들) is not part of the occurrence."""
    found = []
    for unit in units:
        if unit.resolved.unit.category != tags.PROPER:
            continue
        if unit.term_form in terms:
            name = unit.resolved.unit.morphs[0]
            offset = unit.start - min(morph.start for morph in unit.resolved.unit.morphs)
            found.append(StepUnit(offset + name.start, offset + name.end, unit.resolved))
    return found


def occurrences(step: Step, base: Resolver, terms: frozenset[str]) -> list[Occurrence]:
    """The occurrences of `terms` in the step, in text order."""
    units = step_units(step, resolver_with_terms(base, terms))
    lexicon = base.lexicon
    return [
        Occurrence(unit.term_form, unit.start, unit.end, lexicon.is_word(unit.term_form))
        for unit in term_units(units, terms)
    ]


def terms_in_step(step: Step, base: Resolver, candidates: frozenset[str]) -> frozenset[str]:
    """The `candidates` that occur in the step as words, each checked on its own: a name
    proposed together with a longer term that contains it (a person and their workshop) is
    still found where it stands alone. One analysis of the step per candidate."""
    return frozenset(
        candidate for candidate in candidates if occurrences(step, base, frozenset([candidate]))
    )


def homograph_terms(terms: Iterable[str], base: Resolver) -> frozenset[str]:
    """The terms that are also dictionary words."""
    return frozenset(term for term in terms if base.lexicon.is_word(term))
