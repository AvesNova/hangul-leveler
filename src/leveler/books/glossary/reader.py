"""What the reader shows for a step once the glossary is applied (docs/glossary.md section 9.2):
the content units with their lemmas and glossary fields. This is the one function consumers
share (reader, evidence re-resolution, intake report, stress-test scoring).

Applied in this order, each later layer overriding earlier ones on its span:
1. Kiwi's content units, resolved with the step's term set (names and invented terms whole).
2. Real-word entries at their occurrences in the step (found as known terms are found), as of
   the step: each applies its reading target (lemma, else the lemmas of its spelling).
3. Word readings of the words pass, weakest source first (stem, word, exception).
4. Name and invented-term entries at their occurrences: one unit with the term as lemma,
   replacing every unit it overlaps, so on the same span a name beats a word reading.
5. Occurrence annotations (exceptions, added names and terms): a name or invented term is one
   unit; a real word or unsure goes back to Kiwi's units, then applies its own target.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from leveler.books.annotation.steps import Step
from leveler.books.glossary.candidates import (
    TERM_CATEGORIES,
    StepAnalysis,
    analyse_step,
    find_known,
    resolver_with_terms,
)
from leveler.books.glossary.entries import TERM_SET_TYPES, Glossary
from leveler.books.glossary.readings import READING_PRIORITY, reading_kind, reading_target
from leveler.text.resolver import Resolver

SHOWN_FIELDS = ("type", "gloss", "lemma", "spelling", "register", "origin")


@dataclass(frozen=True)
class ReaderUnit:
    start: int  # step-text offsets
    end: int
    lemma: str
    source: str  # kiwi, entry, reading or annotation: the layer that decided it
    fields: dict = field(default_factory=dict)  # glossary fields shown with it


@dataclass
class ReaderStep:
    step: Step
    analysis: StepAnalysis
    units: list[ReaderUnit]

    def units_between(self, start: int, end: int) -> list[ReaderUnit]:
        return [unit for unit in self.units if start <= unit.start and unit.end <= end]


def reader_step(step: Step, glossary: Glossary, base: Resolver) -> ReaderStep:
    """The step's content units as the reader shows them at this step (causal view)."""
    resolver = resolver_with_terms(base, glossary.term_set(step.number))
    analysis = analyse_step(step, resolver)
    kiwi = [
        ReaderUnit(unit.start, unit.end, unit.resolved.lemma, "kiwi")
        for unit in analysis.units
        if unit.category in TERM_CATEGORIES
    ]
    units = list(kiwi)

    def apply(start: int, end: int, fields: dict, source: str, term: str) -> None:
        nonlocal units
        shown = {name: fields[name] for name in SHOWN_FIELDS if fields.get(name) is not None}
        is_term = fields.get("type") in TERM_SET_TYPES
        if is_term:  # a name or invented term takes every unit it overlaps
            inside = [unit for unit in units if unit.start < end and start < unit.end]
        else:
            inside = [unit for unit in units if start <= unit.start and unit.end <= end]
        outside = [unit for unit in units if unit not in inside]
        if is_term:
            target = [term]
        elif fields.get("type") == "unsure":
            target = None
        else:
            target = reading_target(fields, resolver)
        if source == "annotation" and fields.get("type") not in TERM_SET_TYPES:
            inside = [unit for unit in kiwi if start <= unit.start and unit.end <= end]
        kind = reading_kind([unit.lemma for unit in inside], target)
        if kind in ("relemma", "merge", "no_units"):
            spans_units = inside and not is_term  # a name's unit is exactly its span
            first, last = (inside[0].start, inside[-1].end) if spans_units else (start, end)
            inside = [ReaderUnit(first, last, target[0], source, shown)]
        elif shown:
            inside = [ReaderUnit(u.start, u.end, u.lemma, source, shown) for u in inside]
        units = sorted(outside + inside, key=lambda unit: unit.start)

    known = find_known(analysis, glossary.known_forms(step.number))
    entries = {term: glossary.entries[term].fields(step.number) for term in known}
    for term, found in known.items():
        if entries[term].get("type") not in TERM_SET_TYPES:
            for occurrence in found.occurrences:
                apply(occurrence.start, occurrence.end, entries[term], "entry", term)
    view = glossary.as_of(step.number)
    readings = sorted(view.readings, key=lambda r: READING_PRIORITY.get(r.get("source"), 1))
    for reading in readings:
        span = _step_span(step, reading)
        if span:
            apply(*span, {"type": "real_word", **reading}, "reading", reading.get("word", ""))
    for term, found in known.items():
        if entries[term].get("type") in TERM_SET_TYPES:
            for occurrence in found.occurrences:
                apply(occurrence.start, occurrence.end, entries[term], "entry", term)
    for annotation in view.annotations:
        span = _step_span(step, annotation)
        if span:
            apply(*span, annotation, "annotation", annotation["term"])
    return ReaderStep(step, analysis, units)


def _step_span(step: Step, mark: dict) -> tuple[int, int] | None:
    if mark.get("chapter") != step.chapter:
        return None
    start = step.offset_of(mark["block"], mark["start"])
    end = step.offset_of(mark["block"], mark["end"])
    return (start, end) if start is not None and end is not None else None
