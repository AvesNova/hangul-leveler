"""Run grammar patterns over a morpheme stream.

`GrammarMatcher.match(morphs)` finds every place any pattern matches and then
keeps a non-overlapping subset: candidates are ranked by number of morphemes
covered, then by number of fixed-form morphemes, then by the pattern's
`priority`, and taken greedily. So -(으)ㄹ 수밖에 없다 (4 morphemes) beats
-(으)ㄹ 수 없다 and the particle 밖에, and a particle or ending is reported as
its own pattern only where no longer pattern claimed it.

The matcher is pure: it takes `analyser.Morph` objects (anything with `form`,
`tag`, `start`, `end`) and never calls Kiwi.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from leveler.text.analyser import Morph
from leveler.text.grammar.patterns import (
    CONSUME,
    FORBID,
    Element,
    Pattern,
    load_patterns,
    normalise_form,
)


@dataclass(frozen=True)
class Match:
    pattern: Pattern
    indices: tuple[int, ...]  # positions in the morpheme list given to match()
    morphs: tuple[Morph, ...]
    start: int  # character span in the analysed text
    end: int

    @property
    def morph_str(self) -> str:
        return " + ".join(f"{normalise_form(m.form)}/{m.tag}" for m in self.morphs)

    def surface(self, text: str) -> str:
        return text[self.start : self.end]


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int  # character offset of `text` in the analysed text
    morphs: tuple[Morph, ...]
    matches: tuple[Match, ...]  # indices are relative to `morphs`


def _match_sequence(
    elems: Sequence[Element],
    forms: Sequence[str],
    tags: Sequence[str],
    start: int,
    morphs: Sequence[Morph] = (),
) -> tuple[int, ...] | None:
    """Indices consumed by `elems` starting at `start`, or None. Optional
    elements are taken when possible (longest match), with backtracking."""
    n = len(forms)
    k0 = 0
    while elems[k0].mode != CONSUME:  # leading context looks at the previous morpheme
        ok = start > 0 and elems[k0].accepts(forms[start - 1], tags[start - 1])
        if ok == (elems[k0].mode == FORBID):
            return None
        k0 += 1

    def rec(k: int, j: int) -> tuple[int, ...] | None:
        if k == len(elems):
            return ()
        e = elems[k]
        hit = j < n and e.accepts(forms[j], tags[j])
        if hit and e.attached:
            # Kiwi gives contracted morphemes overlapping spans, so "attached"
            # is start <= previous end (as in analyser._adjacent).
            hit = j > 0 and morphs[j].start <= morphs[j - 1].end
        if e.mode != CONSUME:
            return None if hit == (e.mode == FORBID) else rec(k + 1, j)
        if hit:
            rest = rec(k + 1, j + 1)
            if rest is not None:
                return (j, *rest)
        return rec(k + 1, j) if e.optional else None

    return rec(k0, start)


class GrammarMatcher:
    def __init__(self, patterns: Iterable[Pattern]):
        self.patterns = list(patterns)
        # sequences indexed by the forms of their first consumed element
        self._by_form: dict[str, list[tuple[Pattern, tuple[Element, ...], int]]] = {}
        self._any_form: list[tuple[Pattern, tuple[Element, ...], int]] = []
        for p in self.patterns:
            for seq in p.sequences:
                first = next(e for e in seq if e.mode == CONSUME)
                item = (p, seq, sum(e.literal for e in seq))
                if first.forms is None:
                    self._any_form.append(item)
                else:
                    for f in first.forms:
                        self._by_form.setdefault(f, []).append(item)

    @classmethod
    def load(cls, path: Path | None = None) -> GrammarMatcher:
        return cls(load_patterns(path))

    def candidates(self, morphs: Sequence[Morph]) -> list[tuple[Pattern, tuple[int, ...], int]]:
        """Every (pattern, indices, literal count) before overlap resolution."""
        forms = [normalise_form(m.form) for m in morphs]
        tags = [m.tag for m in morphs]
        out = []
        for i, form in enumerate(forms):
            for p, seq, literals in (*self._by_form.get(form, ()), *self._any_form):
                idx = _match_sequence(seq, forms, tags, i, morphs)
                if idx is not None:
                    out.append((p, idx, literals))
        return out

    def match(self, morphs: Sequence[Morph]) -> list[Match]:
        """Non-overlapping matches in text order."""
        cands = self.candidates(morphs)
        cands.sort(key=lambda c: (-len(c[1]), -c[2], -c[0].priority, c[1][0], c[0].order))
        taken: set[int] = set()
        chosen: list[Match] = []
        for p, idx, _ in cands:
            if taken.isdisjoint(idx):
                taken.update(idx)
                ms = tuple(morphs[i] for i in idx)
                chosen.append(Match(p, idx, ms, min(m.start for m in ms), max(m.end for m in ms)))
        chosen.sort(key=lambda m: (m.indices[0], m.start))
        return chosen


# Closing quotes and brackets stay with the sentence they end.
_CLOSERS = {"SSC", "SW", "SO"}


def split_sentences(morphs: Sequence[Morph], text: str) -> list[tuple[Morph, ...]]:
    """Cut the morpheme stream after sentence-final punctuation (SF) and at
    line breaks. Kiwi's own sentence splitter is not used so that the result
    depends only on the morphemes the analyser already produced."""
    out: list[tuple[Morph, ...]] = []
    cur: list[Morph] = []
    ended = False
    for m in morphs:
        if cur:
            newline = "\n" in text[cur[-1].end : m.start]
            closer = m.tag in _CLOSERS and m.form in "\"'”’」』)]"
            if newline or (ended and not closer and m.tag != "SF"):
                out.append(tuple(cur))
                cur, ended = [], False
        cur.append(m)
        if m.tag == "SF":
            ended = True
    if cur:
        out.append(tuple(cur))
    return out


def match_text(text: str, analyser, matcher: GrammarMatcher) -> list[Sentence]:
    """Analyse `text` and match each sentence separately (a pattern never
    crosses a sentence boundary)."""
    sentences = []
    for morphs in split_sentences(analyser.morphs(text), text):
        start, end = morphs[0].start, max(m.end for m in morphs)
        sentences.append(Sentence(text[start:end], start, morphs, tuple(matcher.match(morphs))))
    return sentences
