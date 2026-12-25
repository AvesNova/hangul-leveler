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

3. Join rule (every consumer gets it, see `_join_words`): within one written word, a run that
   starts at a content unit, goes on through content units, auxiliary verbs (VX) and connective
   endings (EC) and ends at a content unit or auxiliary is ONE unit when its joined lemma is a
   word (`Lexicon.is_word`): 오색 + 찬란하다 -> 오색찬란하다, 사나워 + 지다 -> 사나워지다. The
   longest run wins; names never join; a lemma only the rare tail of the frequency lists has
   does not count as a word.

Every fallback keeps the text's own lemma in `Resolved.matched_from` so it can be audited.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import cached_property

from leveler.text import fallbacks, tags
from leveler.text import names as names_mod
from leveler.text.analyser import Analyser, Candidate, Morph, Unit
from leveler.text.lexicon.table import DICTIONARY, NO_EVIDENCE, Lexicon, Resolved

ALTERNATIVE_ANALYSES = 5  # Kiwi's n best analyses tried when the best one has no real lemma
_NAME_POS = {tags.PROPN: tags.NOUN}
_JOINING_GRAMMAR = {"VX", "EC"}  # auxiliaries, and the connective endings before them
# Only the short connectives of auxiliary and compound verbs (먹어 보다, 내려 놓다, 입고 되다);
# longer endings such as the quotative 다고 (한다고 하다) never join.
_JOINING_ENDINGS = {"아", "어", "여", "고", "게", "지"}


@dataclass
class Resolver:
    analyser: Analyser
    lexicon: Lexicon
    names: frozenset[str] = frozenset()
    # the names that may also follow a digit in their eojeol: invented terms (50박싱)
    after_digits: frozenset[str] = frozenset()

    @cached_property
    def corrections(self) -> fallbacks.CorrectionIndex:
        return fallbacks.CorrectionIndex(self.lexicon)

    def resolve(self, text: str, *, prefer_longest: bool = False) -> list[Resolved]:
        """Resolve every unit of `text`. Units are in text order; a repaired unit may become
        several units, and their morphemes' offsets are into the normalised text."""
        text = names_mod.normalise(text)
        units = self.analyser.analyse(text, self.names, self.lexicon.has_noun, self.after_digits)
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
        return self._join_words(text, out, prefer_longest)

    def _suspect(self, r: Resolved) -> bool:
        """The chosen lemma is no word (`Lexicon.word_evidence`: nowhere, or only in the rare
        tail of the frequency lists, which hold Kiwi's own non-words: 떠다 at rank 62911 from
        떨다): probably a Kiwi mistake. An alternative must then be strictly more frequent."""
        if r.match == "partial" or any(
            self.lexicon.word_evidence(c.lemma) == DICTIONARY for c in r.unit.candidates
        ):
            return False
        return not self.lexicon.is_word(r.lemma)

    # --- 3. join rule ------------------------------------------------------------

    def _join_words(
        self, text: str, resolved: list[Resolved], prefer_longest: bool
    ) -> list[Resolved]:
        """`resolved` with every run of units that is a word on its own shown as one unit."""
        out: list[Resolved] = []
        index = 0
        while index < len(resolved):
            joined = (
                self._joined_run(text, resolved, index, prefer_longest)
                if resolved[index].unit.category == tags.CONTENT and _is_part(resolved[index])
                else None
            )
            if joined is None:
                out.append(resolved[index])
                index += 1
            else:
                out.append(joined[0])
                index = joined[1]
        return out

    def _joined_run(
        self, text: str, resolved: list[Resolved], first: int, prefer_longest: bool
    ) -> tuple[Resolved, int] | None:
        """The longest run from `first` whose joined lemma is a word, with the index after it;
        None when no run of two or more parts is. The joined lemma is the text from the run's
        start to its last unit, then that unit's own lemma (stem + 다 for a predicate)."""
        start = _span(resolved[first])[0]
        stop = first + 1
        while (
            stop < len(resolved)
            and _joins(resolved[stop])
            and not any(char.isspace() for char in text[start : _span(resolved[stop])[1]])
        ):
            stop += 1
        for end in range(stop, first + 1, -1):
            run = resolved[first:end]
            last = run[-1]
            if not _is_part(last) or sum(map(_is_part, run)) < 2:
                continue
            lemma = text[start : _span(last)[0]] + last.unit.lemma
            if self.lexicon.is_word(lemma):
                morphs = tuple(morph for r in run for morph in r.unit.morphs)
                unit = Unit(
                    morphs, tags.CONTENT, (Candidate(lemma, last.unit.pos),), run[0].unit.word
                )
                return self.lexicon.resolve(unit, prefer_longest=prefer_longest), end
        return None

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
        return any(self.lexicon.word_evidence(c.lemma) != NO_EVIDENCE for c in unit.candidates)

    # --- 2. fallbacks ------------------------------------------------------------

    def fall_back(self, r: Resolved) -> Resolved:
        """Derived, compound or corrected resolution of an unmatched content unit, if any,
        with the distinct word of what it became."""
        return self.lexicon.identified(self._fall_back(r))

    def _fall_back(self, r: Resolved) -> Resolved:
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
        if (
            pos in (tags.NOUN, tags.PRED, tags.ADV)
            and self.lexicon.word_evidence(lemma) != DICTIONARY
        ):
            entry = self.corrections.correct(lemma, pos)
            if entry is not None:
                return replace(
                    r, lemma=entry.lemma, pos=pos, entry=entry,
                    match="corrected", matched_from=lemma,
                )  # fmt: skip
        return r


def _span(r: Resolved) -> tuple[int, int]:
    return min(m.start for m in r.unit.morphs), max(m.end for m in r.unit.morphs)


def _is_part(r: Resolved) -> bool:
    """A unit that carries a lemma of its own into a joined word: a content unit or an
    auxiliary verb."""
    unit = r.unit
    if unit.category == tags.CONTENT:
        return bool(unit.candidates)
    return len(unit.morphs) == 1 and tags.base_tag(unit.morphs[0].tag) == "VX"


def _joins(r: Resolved) -> bool:
    """Parts can be joined; connective endings only between them."""
    unit = r.unit
    if _is_part(r):
        return True
    if len(unit.morphs) != 1:
        return False
    morph = unit.morphs[0]
    tag = tags.base_tag(morph.tag)
    return tag == "VX" or (tag == "EC" and morph.form in _JOINING_ENDINGS)


def _moved(unit: Unit, offset: int, word: int) -> Unit:
    """An alternative analysis' unit with its offsets moved from line to text coordinates."""
    morphs = tuple(Morph(m.form, m.tag, m.start + offset, m.end + offset) for m in unit.morphs)
    return replace(unit, morphs=morphs, word=word)
