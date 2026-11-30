"""Kiwi morphemes -> lexical units.

A *lexical unit* is the canonical form shared by the text side and the
lexicon side. Kiwi emits morphemes (공부/NNG 하/XSV 다/EF); word lists hold
dictionary forms (공부하다). The rules that bridge the two:

1. Predicates (VV VA VX VCP VCN): stem + 다.   먹/VV -> 먹다, 듣/VV-I -> 듣다
   (Kiwi already restores irregular stems: 들어 -> 듣, 도와 -> 돕.)
2. Derivation groups: an optional prefix (XPN), a root (NNG NNP NNB NR NP XR MAG)
   and any directly attached derivational suffixes (XSN XSV XSA XSM) form ONE
   unit with several *candidate* lemmas, longest first:
       공부/NNG 하/XSV            -> [공부하다 PRED, 공부 NOUN]
       깨끗/XR 하/XSA             -> [깨끗하다 PRED, 깨끗 NOUN]
       사람/NNG 들/XSN            -> [사람들 NOUN, 사람 NOUN]
       맨/XPN 손/NNG              -> [맨손 NOUN, 손 NOUN]
       분명/MAG 하/XSA            -> [분명하다 PRED, 분명 ADV]
   The lexicon later picks the first candidate it knows, so 공부하다 is looked
   up as itself and, if absent, as 공부. XSV/XSA candidates get 다 appended.
3. Everything else is one morpheme = one unit, lemma = surface form.

The unit's category (content/grammar/proper/other) comes from the root or
the single morpheme's tag; see `tags.py`.

This module knows nothing about the lexicon: candidates are resolved in
`lexicon.table.Lexicon.resolve`.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from . import tags

# MAG is a root too: Kiwi splits 잘하다, 분명하다, 가득하다, 오래되다 as MAG + XSV/XSA.
_ROOTS = {"NNG", "NNP", "NNB", "NR", "NP", "XR", "MAG"}
_SUFFIX_POS = {"XSN": tags.NOUN, "XSV": tags.PRED, "XSA": tags.PRED, "XSM": tags.ADV}


@dataclass(frozen=True)
class Morph:
    form: str
    tag: str  # Kiwi tag as emitted, including -I/-R markers
    start: int  # character offset in the analysed text
    end: int

    def __str__(self) -> str:
        return f"{self.form}/{self.tag}"


@dataclass(frozen=True)
class Unit:
    morphs: tuple[Morph, ...]
    category: str
    # (lemma, coarse POS) in order of preference. Empty for units that are
    # never looked up (endings, particles, punctuation...).
    candidates: tuple[tuple[str, str], ...]
    word: int  # index of the whitespace-separated word (eojeol) it starts in

    @property
    def lemma(self) -> str:
        """The preferred lemma, before any lexicon lookup."""
        if self.candidates:
            return self.candidates[0][0]
        return "".join(m.form for m in self.morphs)

    @property
    def pos(self) -> str:
        if self.candidates:
            return self.candidates[0][1]
        return tags.base_tag(self.morphs[0].tag)

    @property
    def morph_str(self) -> str:
        return " + ".join(str(m) for m in self.morphs)


def _adjacent(prev: Morph, nxt: Morph) -> bool:
    # Kiwi can give contracted morphemes overlapping or zero-width spans
    # (했 = 하 + 었), so "touching" is start <= previous end.
    return nxt.start <= prev.end


def _group_candidates(prefix: Morph | None, root: Morph, suffixes: list[Morph]):
    """Candidate (lemma, pos) pairs for a derivation group, longest first."""
    root_pos = tags.coarse_pos(root.tag)
    out: list[tuple[str, str]] = []
    for j in range(len(suffixes), -1, -1):
        used = suffixes[:j]
        if used:
            last = tags.base_tag(used[-1].tag)
            pos = _SUFFIX_POS[last]
            tail = "".join(s.form for s in used) + ("다" if pos == tags.PRED else "")
        else:
            pos, tail = root_pos, ""
        for p in [prefix, None] if prefix else [None]:
            lemma = (p.form if p else "") + root.form + tail
            if (lemma, pos) not in out:
                out.append((lemma, pos))
    return tuple(out)


def units_from_morphs(morphs: list[Morph], word_starts: list[int] | None = None) -> list[Unit]:
    """Group morphemes into lexical units. Pure function: no Kiwi, no lexicon."""
    word_starts = word_starts or [0]

    def word_of(m: Morph) -> int:
        return max(bisect.bisect_right(word_starts, m.start) - 1, 0)

    units: list[Unit] = []
    i, n = 0, len(morphs)
    while i < n:
        m = morphs[i]
        t = tags.base_tag(m.tag)

        # --- derivation group: [XPN] root [XS*]* ---------------------------
        prefix = None
        if t == "XPN" and i + 1 < n:
            nxt = morphs[i + 1]
            if tags.base_tag(nxt.tag) in _ROOTS and _adjacent(m, nxt):
                prefix, i, m, t = m, i + 1, nxt, tags.base_tag(nxt.tag)
        if t in _ROOTS:
            root, j = m, i + 1
            suffixes: list[Morph] = []
            while (
                j < n
                and tags.base_tag(morphs[j].tag) in _SUFFIX_POS
                and _adjacent(morphs[j - 1], morphs[j])
            ):
                suffixes.append(morphs[j])
                j += 1
            group = tuple(([prefix] if prefix else []) + [root] + suffixes)
            units.append(
                Unit(
                    morphs=group,
                    category=tags.category(root.tag),
                    candidates=_group_candidates(prefix, root, suffixes),
                    word=word_of(group[0]),
                )
            )
            i = j
            continue

        # --- single-morpheme units -----------------------------------------
        cat = tags.category(m.tag)
        if tags.is_predicate(m.tag):
            cands = ((m.form + "다", tags.PRED),)
        elif cat == tags.CONTENT:
            cands = ((m.form, tags.coarse_pos(m.tag)),)
        else:
            cands = ()  # particles, endings, stray affixes, symbols
        units.append(Unit(morphs=(m,), category=cat, candidates=cands, word=word_of(m)))
        i += 1
    return units


_WORD = re.compile(r"\S+")


class Analyser:
    """Thin wrapper around a Kiwi instance (loading Kiwi takes ~1 s)."""

    def __init__(self, kiwi=None):
        if kiwi is None:
            from kiwipiepy import Kiwi

            kiwi = Kiwi()
        self.kiwi = kiwi

    def morphs(self, text: str) -> list[Morph]:
        """Tokenise line by line (keeps memory flat on whole novels)."""
        out: list[Morph] = []
        offset = 0
        for line in text.splitlines(keepends=True):
            if line.strip():
                for t in self.kiwi.tokenize(line):
                    s = offset + t.start
                    out.append(Morph(t.form, t.tag, s, s + t.len))
            offset += len(line)
        return out

    def analyse(self, text: str) -> list[Unit]:
        word_starts = [w.start() for w in _WORD.finditer(text)]
        return units_from_morphs(self.morphs(text), word_starts)

    def analyse_top_n(self, text: str, n: int = 3) -> list[list[Unit]]:
        """Units for each of Kiwi's n best analyses (used by the match report)."""
        word_starts = [w.start() for w in _WORD.finditer(text)]
        result = []
        for tokens, _score in self.kiwi.analyze(text, top_n=n):
            morphs = [Morph(t.form, t.tag, t.start, t.start + t.len) for t in tokens]
            result.append(units_from_morphs(morphs, word_starts))
        return result

    @staticmethod
    def words(text: str) -> list[str]:
        """The whitespace-separated words, indexed like `Unit.word`."""
        return _WORD.findall(text)
