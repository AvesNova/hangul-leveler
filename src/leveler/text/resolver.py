"""Text -> resolved units: the one place that analyses text and looks its words up.

    text -> Kiwi units -> lexicon match (`Lexicon.resolve`)
                          -> otherwise: repaired Kiwi lemma, then the fallbacks of `fallbacks.py`

For a content unit the lexicon does not match ("none"):

1. Kiwi lemma repair. If the chosen lemma is in neither the lexicon nor KRDict (or only in
   the lexicon's rare tail, then an alternative must be more frequent), it is probably
   Kiwi's mistake (떠느라 -> 떠다 instead of 떨다). Kiwi's other best analyses of the line are
   tried; the first that reads the same characters as one verb or adverb unit of the same
   POS whose lemma exists replaces the unit (a different segmentation is never adopted: it
   turns names into pieces).
2. derived (-게/-히/-이 adverb -> its adjective or verb), then compound (parts all in the
   lexicon), then corrected (one jamo from a frequent word, never for a KRDict word).

Every fallback keeps the text's own lemma in `Resolved.matched_from` so it can be audited.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import cached_property

from leveler.text import fallbacks, tags
from leveler.text import names as names_mod
from leveler.text.analyser import Analyser, Morph, Unit
from leveler.text.lexicon.table import Lexicon, Resolved

ALTERNATIVE_ANALYSES = 5  # Kiwi's n best analyses tried when the best one has no real lemma
# A lemma that only the long tail of the frequency lists has (and KRDict does not) is as
# suspect as a missing one: the frequency lists are scraped from text and contain Kiwi's own
# non-words (떠다 at rank 62911 from 떨다). An alternative must then be strictly more frequent.
SUSPECT_RANK = 30000
_NAME_POS = {tags.PROPN: tags.NOUN}


@dataclass
class Resolver:
    analyser: Analyser
    lexicon: Lexicon
    names: frozenset[str] = frozenset()

    @cached_property
    def corrections(self) -> fallbacks.CorrectionIndex:
        return fallbacks.CorrectionIndex(self.lexicon)

    def resolve(self, text: str, *, prefer_longest: bool = False) -> list[Resolved]:
        """Resolve every unit of `text`. Units are in text order; a repaired unit may become
        several units, and their morphemes' offsets are into the normalised text."""
        text = names_mod.normalise(text)
        units = self.analyser.analyse(text, self.names, self.lexicon.has_noun)
        resolved = [self.lexicon.resolve(u, prefer_longest=prefer_longest) for u in units]
        out: list[Resolved] = []
        alternatives: dict[int, list[list[Unit]]] = {}
        for r in resolved:
            if r.unit.category != tags.CONTENT or not r.unit.candidates:
                out.append(r)
                continue
            if self._suspect(r):
                repaired = self._repair(text, r, alternatives, prefer_longest)
                if repaired:
                    out.extend(repaired)
                    continue
            out.append(self.fall_back(r) if r.match == "none" else r)
        return out

    def _suspect(self, r: Resolved) -> bool:
        """The chosen lemma is in neither the lexicon nor KRDict (or only in the lexicon's
        rare tail, see SUSPECT_RANK): probably a Kiwi mistake."""
        if r.match == "partial" or any(
            self.lexicon.krdict.has_lemma(c.lemma) for c in r.unit.candidates
        ):
            return False
        return r.entry is None or r.rank is None or r.rank > SUSPECT_RANK

    # --- 1. Kiwi lemma repair ----------------------------------------------------

    def _repair(
        self, text: str, r: Resolved, cache: dict[int, list[list[Unit]]], prefer_longest: bool
    ) -> list[Resolved] | None:
        first, last = r.unit.morphs[0], r.unit.morphs[-1]
        start = text.rfind("\n", 0, first.start) + 1
        if start not in cache:
            end = text.find("\n", start)
            line = text[start : end if end >= 0 else len(text)]
            cache[start] = self.analyser.analyse_top_n(line, ALTERNATIVE_ANALYSES)[1:]
        span = (first.start - start, last.end - start)
        for alternative in cache[start]:
            overlapping = [
                u
                for u in alternative
                if u.category == tags.CONTENT
                and u.candidates
                and (u.morphs[0].start, u.morphs[-1].end) == span
            ]
            if len(overlapping) != 1 or not self._exists(overlapping[0]):
                continue
            if overlapping[0].pos != r.pos or r.pos not in (tags.PRED, tags.ADV):
                continue
            moved = [_moved(u, start, r.unit.word) for u in overlapping]
            if any(re.search(r"\s", text[u.morphs[0].start : u.morphs[-1].end]) for u in moved):
                continue
            result = [self.lexicon.resolve(u, prefer_longest=prefer_longest) for u in moved]
            if r.entry is not None and not all(
                x.rank is not None and x.rank < (r.rank or 0) for x in result
            ):
                continue
            return [replace(x, matched_from=r.lemma) for x in result]
        return None

    def _exists(self, unit: Unit) -> bool:
        return any(self.lexicon.has_lemma(c.lemma) for c in unit.candidates)

    # --- 2. fallbacks ------------------------------------------------------------

    def fall_back(self, r: Resolved) -> Resolved:
        """Derived, compound or corrected resolution of an unmatched content unit, if any."""
        lemma, pos = r.lemma, _NAME_POS.get(r.pos, r.pos)
        derived = fallbacks.derive_adverb(self.lexicon, lemma, pos)
        if derived is not None:
            return replace(
                r, lemma=derived.lemma, pos=derived.pos, entry=derived.entry,
                match="derived", matched_from=lemma,
            )  # fmt: skip
        # Kiwi's proper nouns are mostly names and loanwords; split into common pieces
        # (정유리 -> 정 + 유리) they would look known. They wait for the book glossary instead.
        if pos == tags.NOUN and r.pos != tags.PROPN:
            parts = fallbacks.split_compound(self.lexicon, lemma)
            if parts is not None:
                return replace(r, pos=pos, match="compound", parts=parts)
        if pos in (tags.NOUN, tags.PRED, tags.ADV) and not self.lexicon.krdict.has_lemma(lemma):
            entry = self.corrections.correct(lemma, pos)
            if entry is not None:
                return replace(
                    r, lemma=entry.lemma, pos=pos, entry=entry,
                    match="corrected", matched_from=lemma,
                )  # fmt: skip
        return r


def _moved(unit: Unit, offset: int, word: int) -> Unit:
    """An alternative analysis' unit with its offsets moved from line to text coordinates."""
    morphs = tuple(Morph(m.form, m.tag, m.start + offset, m.end + offset) for m in unit.morphs)
    return replace(unit, morphs=morphs, word=word)
