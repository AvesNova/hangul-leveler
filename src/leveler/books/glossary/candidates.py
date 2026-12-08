"""The step's units, known terms and new candidates (docs/glossary.md section 5). Free: no
model call.

Every step is resolved with the term set so far (the names and invented terms folded before
it), so a name Kiwi would split stays one unit. A glossary term is **known** in a step if a
unit's term form equals it, or one of its written forms occurs at the start of a word with both
ends on morpheme boundaries (in case segmentation still splits it; 하늘색 is one morpheme, so
it never counts as 하늘). Entries of added real words are keyed by their lemma (킹받다) and are
found only by their written forms (킹받네).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from leveler.books.annotation.steps import Step
from leveler.text import names, tags
from leveler.text.lexicon.table import Lexicon, Resolved
from leveler.text.resolver import Resolver

DEFAULT_RANK_THRESHOLD = 20_000
_TRAILING_PLURAL = "들"
_NOUN_LIKE = {"NNG", "NNP", "SL"}
_HAS_LETTER = re.compile(r"[가-힣A-Za-z]")
_WORD = re.compile(r"\S+")
_PUNCTUATION = "\"'“”‘’「」『』()[]{}<>.,!?…~·:;-—"
TERM_CATEGORIES = (tags.CONTENT, tags.PROPER)


@dataclass(frozen=True)
class StepUnit:
    """A resolved unit with its span in the step text (`Step.text`)."""

    resolved: Resolved
    start: int
    end: int
    term: str  # `term_of`: the morphemes without a trailing 들, normalised
    term_end: int  # where the term's morphemes end (before a trailing 들)

    @property
    def category(self) -> str:
        return self.resolved.unit.category


@dataclass
class StepAnalysis:
    """The units of one step, resolved with a given term set."""

    step: Step
    units: list[StepUnit]
    boundaries: set[int]  # morpheme starts and ends, in step-text offsets

    def units_between(self, start: int, end: int) -> list[StepUnit]:
        return [unit for unit in self.units if start <= unit.start and unit.end <= end]


@dataclass(frozen=True)
class Occurrence:
    start: int  # step-text offsets
    end: int
    written: str


@dataclass
class TermInStep:
    """A known term or new candidate of one step."""

    term: str
    occurrences: list[Occurrence] = field(default_factory=list)
    reasons: set[str] = field(default_factory=set)
    not_in_dictionary: bool = False

    @property
    def written(self) -> list[str]:
        return sorted({occurrence.written for occurrence in self.occurrences})

    @property
    def first(self) -> int:
        return min(occurrence.start for occurrence in self.occurrences)


@dataclass(frozen=True)
class KnownForms:
    """How a glossary term is found in text."""

    written: frozenset[str]
    by_unit: bool  # False for entries keyed by a lemma (added real words)


def term_of(unit) -> str:
    """The normalised term of a unit: its morphemes without a trailing 들."""
    morphs = list(unit.morphs)
    while len(morphs) > 1 and morphs[-1].form == _TRAILING_PLURAL:
        morphs.pop()
    return names.normalise("".join(morph.form for morph in morphs))


def resolver_with_terms(base: Resolver, terms: frozenset[str]) -> Resolver:
    """A Resolver with `terms` as its names, sharing the base's correction index (building
    it takes a moment)."""
    resolver = Resolver(base.analyser, base.lexicon, frozenset(terms))
    resolver.corrections = base.corrections
    return resolver


def analyse_step(step: Step, resolver: Resolver) -> StepAnalysis:
    """Resolve every piece of the step separately (so offsets map back to blocks)."""
    units: list[StepUnit] = []
    boundaries: set[int] = set()
    for piece, offset in zip(step.pieces, step.piece_offsets(), strict=True):
        for resolved in resolver.resolve(piece.text, prefer_longest=True):
            morphs = resolved.unit.morphs
            kept = list(morphs)
            while len(kept) > 1 and kept[-1].form == _TRAILING_PLURAL:
                kept.pop()
            for morph in morphs:
                boundaries.update((offset + morph.start, offset + morph.end))
            units.append(
                StepUnit(
                    resolved,
                    offset + morphs[0].start,
                    offset + morphs[-1].end,
                    term_of(resolved.unit),
                    offset + kept[-1].end,
                )
            )
    return StepAnalysis(step, units, boundaries)


def candidate_reasons(resolved: Resolved, rank_threshold: int) -> set[str]:
    """Why a unit may be a name, invented term or rare word (section 5.3); empty: it is not."""
    unit = resolved.unit
    if unit.category not in TERM_CATEGORIES:
        return set()
    base_tags = {tags.base_tag(morph.tag) for morph in unit.morphs}
    reasons = set()
    if base_tags & _NOUN_LIKE:
        if "NNP" in base_tags:
            reasons.add("nnp")
        if "SL" in base_tags:
            reasons.add("foreign")
        if resolved.rank is not None and resolved.rank > rank_threshold:
            reasons.add("rare")
    if unit.category == tags.CONTENT and resolved.match == "none":
        reasons.add("unmatched")
    return reasons


def not_in_dictionary(resolved: Resolved, lexicon: Lexicon) -> bool:
    """No lemma of the unit is in the lexicon or KRDict (compounds and corrections included)."""
    lemmas = [c.lemma for c in resolved.unit.candidates if not c.partial] or [resolved.lemma]
    return not any(lexicon.has_lemma(lemma) for lemma in lemmas)


def _word_start(text: str, position: int) -> bool:
    return position == 0 or not text[position - 1].isalnum()


def find_known(analysis: StepAnalysis, glossary: dict[str, KnownForms]) -> dict[str, TermInStep]:
    """Known terms of the step with their occurrences, by unit term or by written form. Where
    matches overlap, the longer one wins (킹받네 over 킹)."""
    text = analysis.step.text
    matches: list[tuple[int, int, str, str]] = []  # start, end, term, written
    for unit in analysis.units:
        forms = glossary.get(unit.term)
        if unit.category in TERM_CATEGORIES and forms is not None and forms.by_unit:
            matches.append((unit.start, unit.term_end, unit.term, text[unit.start : unit.term_end]))
    for term, forms in glossary.items():
        for form in filter(None, forms.written):
            for match in re.finditer(re.escape(form), text):
                start, end = match.span()
                if _word_start(text, start) and {start, end} <= analysis.boundaries:
                    matches.append((start, end, term, form))
    found: dict[str, TermInStep] = {}
    taken: list[tuple[int, int]] = []
    for start, end, term, written in sorted(set(matches), key=lambda m: (m[0] - m[1], m[0])):
        if any(start < taken_end and taken_start < end for taken_start, taken_end in taken):
            continue
        found.setdefault(term, TermInStep(term)).occurrences.append(Occurrence(start, end, written))
        taken.append((start, end))
    for term_in_step in found.values():
        term_in_step.occurrences.sort(key=lambda occurrence: occurrence.start)
    return dict(sorted(found.items(), key=lambda item: item[1].first))


def find_candidates(
    analysis: StepAnalysis,
    known: dict[str, TermInStep],
    glossary_terms: set[str],
    lexicon: Lexicon,
    rank_threshold: int = DEFAULT_RANK_THRESHOLD,
) -> dict[str, TermInStep]:
    """New candidates of the step, by term, in order of first occurrence. Known terms and
    glossary terms are never new; every occurrence of a candidate's term is listed."""
    known_spans = [(o.start, o.end) for term in known.values() for o in term.occurrences]
    text = analysis.step.text
    found: dict[str, TermInStep] = {}
    by_term: dict[str, list[StepUnit]] = {}
    for unit in analysis.units:
        if unit.category in TERM_CATEGORIES:
            by_term.setdefault(unit.term, []).append(unit)
    for unit in analysis.units:
        reasons = candidate_reasons(unit.resolved, rank_threshold)
        if not reasons or unit.term in known or unit.term in glossary_terms:
            continue
        if unit.resolved.unit.is_title or not _HAS_LETTER.search(unit.term):
            continue
        if any(unit.start < end and start < unit.term_end for start, end in known_spans):
            continue
        candidate = found.get(unit.term)
        if candidate is None:
            candidate = found[unit.term] = TermInStep(unit.term)
            for same in by_term[unit.term]:
                overlaps = any(
                    same.start < end and start < same.term_end for start, end in known_spans
                )
                if not overlaps:
                    candidate.occurrences.append(
                        Occurrence(same.start, same.term_end, text[same.start : same.term_end])
                    )
        candidate.reasons |= reasons
        candidate.not_in_dictionary |= not_in_dictionary(unit.resolved, lexicon)
    return found


def word_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, word) of every space-separated word, surrounding punctuation and quotes
    removed (empty words dropped)."""
    spans = []
    for match in _WORD.finditer(text):
        raw = match.group()
        stripped = raw.strip(_PUNCTUATION)
        if not stripped:
            continue
        start = match.start() + raw.index(stripped)
        spans.append((start, start + len(stripped), stripped))
    return spans
