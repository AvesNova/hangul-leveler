"""Locating added items and comparing word readings with Kiwi (docs/glossary.md section 8.4).

An added name or invented term is located by the Resolver units of the step, re-resolved with
the term in the term set: units whose term equals it, or a contiguous run of units for a
multi-word term. Substring search is never used. An added real word must be a whole
space-separated word of the step; its reading applies to every word whose stem (the word with
trailing particles and endings stripped, as for added terms) is the same. For each such word,
code (not the model) compares the model's lemma with Kiwi's: `agrees` (one content unit has
it), `relemma` (a single unit gets the model's lemma), `merge` (several content units become
one), or `no_lemma` / `no_units`.
"""

from __future__ import annotations

from leveler.books.glossary.candidates import (
    TERM_CATEGORIES,
    Occurrence,
    StepAnalysis,
    analyse_step,
    resolver_with_terms,
    word_spans,
)
from leveler.text.resolver import Resolver


def bare_term(term: str, resolver: Resolver) -> str:
    """The term without trailing particles or endings (철수는 -> 철수): the text up to the end
    of its last unit that is not grammar or punctuation."""
    units = [u for u in resolver.resolve(term) if u.unit.category in TERM_CATEGORIES]
    if not units:
        return term.strip()
    return term[: units[-1].unit.morphs[-1].end].strip()


def locate_term(term: str, analysis: StepAnalysis) -> list[Occurrence]:
    """Occurrences of a term as one unit, or as a contiguous run of units spelling it out."""
    text = analysis.step.text
    found: list[Occurrence] = []
    units = analysis.units
    for index, unit in enumerate(units):
        if found and unit.start < found[-1].end:
            continue
        if unit.category in TERM_CATEGORIES and unit.term == term:
            found.append(Occurrence(unit.start, unit.term_end, text[unit.start : unit.term_end]))
            continue
        if not term.startswith(text[unit.start : unit.end]):
            continue
        for last in units[index:]:
            spelled = text[unit.start : last.end]
            if spelled == term:
                found.append(Occurrence(unit.start, last.end, spelled))
                break
            if not term.startswith(spelled):
                break
    return found


def locate_added_term(term: str, analysis: StepAnalysis, base: Resolver) -> list[Occurrence]:
    """Occurrences of an added name or invented term, re-resolving the step with it added to
    the step's term set."""
    resolver = resolver_with_terms(base, base.names | {term})
    return locate_term(term, analyse_step(analysis.step, resolver))


def locate_word(word: str, analysis: StepAnalysis) -> list[Occurrence]:
    """Every whole space-separated word equal to `word` (surrounding punctuation ignored)."""
    return [
        Occurrence(start, end, found)
        for start, end, found in word_spans(analysis.step.text)
        if found == word
    ]


def compare_reading(occurrence: Occurrence, lemma: str | None, analysis: StepAnalysis) -> dict:
    """How the model's reading of one word compares with Kiwi's units of it."""
    content = [
        unit
        for unit in analysis.units_between(occurrence.start, occurrence.end)
        if unit.category in TERM_CATEGORIES
    ]
    kiwi_lemmas = [unit.resolved.lemma for unit in content]
    reading = {"kiwi_lemmas": kiwi_lemmas}
    if not lemma:
        reading["kind"] = "no_lemma"
    elif not content:
        reading["kind"] = "no_units"
    elif lemma in kiwi_lemmas:
        reading["kind"] = "agrees"
    elif len(content) == 1:
        reading |= {"kind": "relemma", "unit_start": content[0].start, "unit_end": content[0].end}
    else:
        reading |= {"kind": "merge", "unit_start": content[0].start, "unit_end": content[-1].end}
    return reading
