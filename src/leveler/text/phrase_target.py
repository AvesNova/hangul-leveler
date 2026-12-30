"""Where a dictionary phrase holds its headword, and which other words it is made of.

The phrase is analysed (`resolver.py`) and the headword is looked for among its units, never as a
string: it may be inflected ("맑다" in "맑은 물"), and its letters may be part of another word. A
phrase whose analysis does not hold the headword exactly once is not read.
"""

from __future__ import annotations

from dataclasses import dataclass

from leveler.text import names, tags
from leveler.text.lexicon.table import Resolved
from leveler.text.resolver import Resolver


@dataclass(frozen=True)
class PhraseWithTarget:
    text: str
    # The characters of the headword as the phrase writes it: an action verb or a descriptive verb
    # with its endings, a noun without its particles.
    start: int
    end: int
    other_words: tuple[str, ...]  # the distinct words of the other content units, each once


def find_target(resolver: Resolver, phrase: str, headword: str) -> PhraseWithTarget | None:
    """`phrase` with `headword` found in it; None when it is not there exactly once."""
    text = names.normalise(phrase)
    units = resolver.resolve(text, prefer_longest=True)
    found = [number for number, unit in enumerate(units) if _is_headword(unit, headword)]
    if len(found) != 1:
        return None
    (target,) = found
    morphs = units[target].unit.morphs
    start, end = min(m.start for m in morphs), max(m.end for m in morphs)
    if units[target].unit.pos == tags.PRED:
        for unit in units[target + 1 :]:
            first = unit.unit.morphs[0]
            if not first.tag.startswith("E") or first.start > end:
                break
            end = max(end, *(m.end for m in unit.unit.morphs))
    others = [
        unit.word
        for number, unit in enumerate(units)
        if number != target and unit.unit.category == tags.CONTENT
    ]
    return PhraseWithTarget(text, start, end, tuple(dict.fromkeys(others)))


def _is_headword(resolved: Resolved, headword: str) -> bool:
    """Whether a unit is the headword: by the whole unit's own lemma, or by the lemma it was
    looked up under when that is the same kind of word ("사람들" is "사람", but "공부하다" is not
    "공부")."""
    unit = resolved.unit
    if tags.coarse_pos(unit.morphs[0].tag) is None and not unit.candidates:
        return False  # a particle, an ending, a number: never a word with a card
    if unit.lemma == headword:
        return True
    return resolved.lemma == headword and resolved.pos == unit.pos and resolved.match != "partial"
