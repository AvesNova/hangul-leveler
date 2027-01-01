"""A name of a text as the analyser and the lexicon give it: no word of the dictionary."""

from __future__ import annotations

from leveler.text.analyser import Candidate, Morph, Unit
from leveler.text.lexicon.table import Lexicon, Resolved


def resolved_name(form: str, start: int = 0) -> Resolved:
    """The name written `form` at `start` of its paragraph, resolved."""
    morph = Morph(form, "NNP", start, start + len(form))
    return Lexicon([]).resolve(Unit((morph,), "proper", (Candidate(form, "PROPER"),), 0))
