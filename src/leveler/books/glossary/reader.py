"""What the reader shows for a step once the glossary is applied (docs/glossary.md 3.2).

The content units of the step, resolved with the terms listed up to the step as the names, so
a name is one unit from its first step on. A unit that is a term is a name, or an invented
term with its gloss; a name that is also a dictionary word is flagged for the homograph check.
"""

from __future__ import annotations

from dataclasses import dataclass

from leveler.books.annotation.steps import Step
from leveler.books.glossary.occurrences import resolver_with_terms, step_units, term_units
from leveler.books.glossary.terms import KIND_INVENTED, KIND_NAME, TermList
from leveler.text import tags
from leveler.text.resolver import Resolver

KIND_CONTENT = "content"


@dataclass(frozen=True)
class ReaderUnit:
    start: int  # step-text offsets
    end: int
    lemma: str  # the dictionary form; the term itself for a name or invented term
    kind: str  # content, name or invented
    gloss: str | None = None  # invented terms only
    homograph: bool = False  # a term that is also a dictionary word


def reader_step(step: Step, terms: TermList, base: Resolver) -> list[ReaderUnit]:
    """The step's content units and terms as the reader shows them at this step (terms listed
    up to and including this step)."""
    resolver = resolver_with_terms(base, terms.term_set(step.number))
    units = step_units(step, resolver)
    # a term unit narrowed to the term (no suffix), keyed by the resolved unit it came from
    narrowed = {id(hit.resolved): hit for hit in term_units(units, resolver.names)}
    shown = []
    for unit in units:
        if hit := narrowed.get(id(unit.resolved)):
            form = hit.term_form
            entry = terms[form]
            invented = entry.kind == KIND_INVENTED
            shown.append(
                ReaderUnit(
                    hit.start,
                    hit.end,
                    form,
                    KIND_INVENTED if invented else KIND_NAME,
                    entry.gloss if invented else None,
                    base.lexicon.has_lemma(form),
                )
            )
        elif unit.resolved.unit.category == tags.CONTENT:
            shown.append(ReaderUnit(unit.start, unit.end, unit.resolved.lemma, KIND_CONTENT))
    return shown
