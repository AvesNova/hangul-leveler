"""Kiwi morphemes -> lexical units.

A *lexical unit* is the canonical form shared by the text side and the
lexicon side. Kiwi emits morphemes (공부/NNG 하/XSV 다/EF); word lists hold
dictionary forms (공부하다). The steps:

0. Clean-up (`names.normalise`): NFC, zero-width characters removed. Names
   on the names list are forced to single NNP tokens before Kiwi runs (see
   `names.py`).
1. Compound join: adjacent noun morphemes in one eojeol (NNG NNP NNB) are
   joined when the joined form is a lexicon noun, longest run first. Kiwi
   splits words it does not know into known pieces (구조조정 -> 구조 + 조정);
   the joined word has its own, usually much rarer, rank. Needs a
   `known_noun` predicate from the lexicon; without one nothing is joined.
2. Predicates (VV VA VX VCP VCN): stem + 다.   먹/VV -> 먹다, 듣/VV-I -> 듣다
   (Kiwi already restores irregular stems: 들어 -> 듣, 도와 -> 돕.)
3. Derivation groups: an optional prefix (XPN), a root (NNG NNP NNB NR NP XR MAG)
   and any directly attached derivational suffixes (XSN XSV XSA XSM) form ONE
   unit with several *candidate* lemmas, longest first:
       공부/NNG 하/XSV            -> [공부하다 PRED, 공부 NOUN]
       깨끗/XR 하/XSA             -> [깨끗하다 PRED, 깨끗 NOUN]
       사람/NNG 들/XSN            -> [사람들 NOUN, 사람 NOUN]   (same group)
       맨/XPN 손/NNG              -> [맨손 NOUN, 손 NOUN partial]
   The lexicon picks the first candidate it knows (`Lexicon.resolve`).
   Dropping a *transparent* suffix keeps a full match: 들 and 님 (and the
   lexicon takes the better rank of 사람들 and 사람), 하다/되다/시키다/당하다.
   Dropping a prefix or any other suffix (불확정성 -> 확정) gives a `partial`
   candidate: it is reported but never counted as known. Non-partial
   candidates are tried first.
4. Everything else is one morpheme = one unit, lemma = surface form.

A placeholder name (a single Latin capital: A양, X한테; or a single consonant jamo
directly before a title or particle: ㄱ군) is a `proper` unit. A title (`tags.TITLES`) right
after a name or placeholder is a grammar unit flagged `is_title` (never part of the name).

The unit's category (content/grammar/proper/other) comes from the root or
the single morpheme's tag (`tags.py`), except that a root tagged NNP is
`proper` only if it is on the names list and carries no 하다-type suffix;
otherwise it is content and looked up like any noun.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from threading import Lock
from typing import NamedTuple

from leveler.text import names as names_mod
from leveler.text import tags

# MAG is a root too: Kiwi splits 잘하다, 분명하다, 가득하다, 오래되다 as MAG + XSV/XSA.
_ROOTS = {"NNG", "NNP", "NNB", "NR", "NP", "XR", "MAG"}
_SUFFIX_POS = {"XSN": tags.NOUN, "XSV": tags.PRED, "XSA": tags.PRED, "XSM": tags.ADV}
_GROUPED = {"들", "님"}  # plural / honorific: same word, better rank of the two wins
# Suffixes that add grammar, not a new word: dropping them keeps a full match.
# Plural/honorific; approximation, distribution, order, grouping, time and
# place (시간쯤, 하나씩, 두 번째, 친구끼리, 3시경, 만 원짜리, 1인당, 지역별, 이틀간,
# 인터넷상, 매일마다); 하다/되다-type verbalisers. Not here, so partial: 성 화 적
# 자 가 감 스럽 롭 답 and prefixes, which make words of their own (불확정성).
_TRANSPARENT = {("XSN", s) for s in "들 님 쯤 씩 째 끼리 경 짜리 당 별 간 상 마다".split()} | {
    ("XSV", "하"),
    ("XSV", "되"),
    ("XSV", "시키"),
    ("XSV", "당하"),
    ("XSV", "받"),
    ("XSA", "하"),
}
_JOINABLE = {"NNG", "NNP", "NNB"}
_TITLE_TAGS = _JOINABLE | {"XSN"}
_SINGLE_JAMO = re.compile(r"^[ㄱ-ㅎ]$")
_SINGLE_CAPITAL = re.compile(r"^[A-Z]$")


@dataclass(frozen=True)
class Morph:
    form: str
    tag: str  # Kiwi tag as emitted, including -I/-R markers
    start: int  # character offset in the analysed text
    end: int

    def __str__(self) -> str:
        return f"{self.form}/{self.tag}"


class Candidate(NamedTuple):
    lemma: str
    pos: str
    group: int = 0  # candidates in one group differ only by 들/님: best rank wins
    partial: bool = False  # a prefix or non-transparent suffix was dropped


@dataclass(frozen=True)
class Unit:
    morphs: tuple[Morph, ...]
    category: str
    # In order of preference. Empty for units that are never looked up
    # (endings, particles, punctuation, foreign script...).
    candidates: tuple[Candidate, ...]
    word: int  # index of the whitespace-separated word (eojeol) it starts in
    is_title: bool = False  # a title right after a name (see `tags.TITLES`); category grammar

    @property
    def lemma(self) -> str:
        """The preferred lemma, before any lexicon lookup."""
        if self.candidates:
            return self.candidates[0].lemma
        return "".join(m.form for m in self.morphs)

    @property
    def pos(self) -> str:
        if self.candidates:
            return self.candidates[0].pos
        return tags.base_tag(self.morphs[0].tag)

    @property
    def lemmas(self) -> tuple[tuple[str, str], ...]:
        """The candidates as plain (lemma, pos) pairs."""
        return tuple((c.lemma, c.pos) for c in self.candidates)

    @property
    def kind(self) -> str | None:
        """See `tags.kind`."""
        return tags.kind(self.morphs[0].tag, self.morphs[0].form)

    @property
    def tappable_kind(self) -> str | None:
        """See `tags.tappable_kind`."""
        return tags.tappable_kind(self.category, self.is_title)

    @property
    def morph_str(self) -> str:
        return " + ".join(str(m) for m in self.morphs)


def _adjacent(prev: Morph, nxt: Morph) -> bool:
    # Kiwi can give contracted morphemes overlapping or zero-width spans
    # (했 = 하 + 었), so "touching" is start <= previous end.
    return nxt.start <= prev.end


def _group_candidates(prefix: Morph | None, root: Morph, suffixes: list[Morph]):
    """Candidates for a derivation group: non-partial first, longest first."""
    root_pos = tags.coarse_pos(root.tag)
    out: list[Candidate] = []
    groups: dict[tuple, int] = {}
    for j in range(len(suffixes), -1, -1):
        used, dropped = suffixes[:j], suffixes[j:]
        drop_ok = all((tags.base_tag(s.tag), s.form) in _TRANSPARENT for s in dropped)
        if used:
            pos = _SUFFIX_POS[tags.base_tag(used[-1].tag)]
            tail = "".join(s.form for s in used) + ("다" if pos == tags.PRED else "")
        else:
            pos, tail = root_pos, ""
        core = [s.form for s in used]
        while core and core[-1] in _GROUPED:
            core.pop()
        for p in [prefix, None] if prefix else [None]:
            lemma = (p.form if p else "") + root.form + tail
            key = (p is None, tuple(core))
            group = groups.setdefault(key, len(groups))
            partial = (prefix is not None and p is None) or not drop_ok
            if all(c.lemma != lemma or c.pos != pos for c in out):
                out.append(Candidate(lemma, pos, group, partial))
    return tuple(sorted(out, key=lambda c: c.partial))  # stable: keeps longest first


def join_compounds(
    morphs: list[Morph], known_noun: Callable[[str], bool] | None, names: Iterable[str] = ()
) -> list[Morph]:
    """Join adjacent noun morphemes of one eojeol when the joined form is a
    lexicon noun (longest run first). Listed names are never joined."""
    if known_noun is None:
        return morphs
    names = set(names)

    def joinable(m: Morph) -> bool:
        return tags.base_tag(m.tag) in _JOINABLE and m.form not in names

    out: list[Morph] = []
    i, n = 0, len(morphs)
    while i < n:
        k = i + 1  # morphs[i:k] is the run of adjacent joinable nouns
        while k < n and joinable(morphs[k - 1]) and joinable(morphs[k]):
            if not _adjacent(morphs[k - 1], morphs[k]):
                break
            k += 1
        for j in range(k, i + 1, -1):
            form = "".join(m.form for m in morphs[i:j])
            if known_noun(form):
                out.append(Morph(form, "NNG", morphs[i].start, morphs[j - 1].end))
                i = j
                break
        else:
            out.append(morphs[i])
            i += 1
    return out


def _is_placeholder(m: Morph, following: Morph | None) -> bool:
    """A stand-in name: a single Latin capital, or a single jamo directly followed by a
    title or particle (a lone ㅋ is laughter, not a name)."""
    if _SINGLE_CAPITAL.match(m.form):
        return tags.base_tag(m.tag) == "SL"
    if not _SINGLE_JAMO.match(m.form) or following is None or not _adjacent(m, following):
        return False
    return following.form in tags.TITLES or tags.base_tag(following.tag).startswith("J")


def _root_category(root: Morph, suffixes: list[Morph], names: frozenset[str]) -> str:
    cat = tags.category(root.tag, root.form)
    if cat == tags.PROPER:
        verbal = any(tags.base_tag(s.tag) in ("XSV", "XSA") for s in suffixes)
        if root.form not in names or verbal:
            return tags.CONTENT
    return cat


def units_from_morphs(
    morphs: list[Morph], word_starts: list[int] | None = None, names: Iterable[str] = ()
) -> list[Unit]:
    """Group morphemes into lexical units. Pure function: no Kiwi, no lexicon."""
    word_starts = word_starts or [0]
    names = frozenset(names)

    def word_of(m: Morph) -> int:
        return max(bisect.bisect_right(word_starts, m.start) - 1, 0)

    units: list[Unit] = []
    after_name = False  # the previous unit is a name or placeholder (a title may follow)
    i, n = 0, len(morphs)
    while i < n:
        m = morphs[i]
        t = tags.base_tag(m.tag)

        # --- placeholder names and their titles --------------------------------
        if _is_placeholder(m, morphs[i + 1] if i + 1 < n else None):
            cands = (Candidate(m.form, tags.PROPN),)
            units.append(Unit((m,), tags.PROPER, cands, word_of(m)))
            after_name, i = True, i + 1
            continue
        if after_name and m.form in tags.TITLES and t in _TITLE_TAGS:
            units.append(Unit((m,), tags.GRAMMAR, (), word_of(m), is_title=True))
            i += 1  # after_name stays set: 선생 + 님
            continue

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
                and not (t == "NNP" and morphs[j].form in tags.TITLES)  # 도윤 + 님
            ):
                suffixes.append(morphs[j])
                j += 1
            group = tuple(([prefix] if prefix else []) + [root] + suffixes)
            cat = _root_category(root, suffixes, names)
            if cat == tags.PROPER:
                cands = (Candidate(root.form, tags.PROPN),)
            elif cat == tags.OTHER:
                cands = ()
            else:
                cands = _group_candidates(prefix, root, suffixes)
            units.append(Unit(group, cat, cands, word_of(group[0])))
            after_name, i = t == "NNP", j
            continue

        # --- single-morpheme units -----------------------------------------
        cat = tags.category(m.tag, m.form)
        if cat == tags.OTHER or tags.kind(m.tag, m.form) in ("foreign", "hanja"):
            cands = ()  # never looked up: foreign script and hanja are always unknown
        elif tags.is_predicate(m.tag):
            cands = (Candidate(m.form + "다", tags.PRED),)
        elif cat == tags.CONTENT:
            cands = (Candidate(m.form, tags.coarse_pos(m.tag)),)
        else:
            cands = ()  # particles, endings, stray affixes
        units.append(Unit((m,), cat, cands, word_of(m)))
        after_name = False
        i += 1
    return units


_WORD = re.compile(r"\S+")
_SPACE = re.compile(r"\s")


def _clean_after(span: tuple[int, int], tokens, line: str) -> bool:
    """A forced name may only be followed, within its eojeol, by particles,
    endings, suffixes, the copula or punctuation."""
    end = _SPACE.search(line, span[1])
    word_end = end.start() if end else len(line)
    for t in tokens:
        if span[1] <= t.start < word_end:
            b = tags.base_tag(t.tag)
            if not (b[0] in "JES" or b.startswith("XS") or b == "VCP"):
                return False
    return True


READER_MODEL = "cong-global"  # the Kiwi model the reader and the glossary analyse with

_shared_analysers: dict[str | None, Analyser] = {}
_shared_analysers_lock = Lock()


def shared_analyser(model_type: str | None = None) -> Analyser:
    """The process's one analyser of a Kiwi model (`None`: Kiwi's default model), loaded at
    the first call and kept for the life of the process. A loaded model holds several hundred
    megabytes of native memory, so everything that analyses with the same model shares it."""
    with _shared_analysers_lock:
        if model_type not in _shared_analysers:
            from kiwipiepy import Kiwi

            kiwi = Kiwi() if model_type is None else Kiwi(model_type=model_type)
            _shared_analysers[model_type] = Analyser(kiwi)
        return _shared_analysers[model_type]


class Analyser:
    """Thin wrapper around a Kiwi instance (loading Kiwi takes ~1 s). It keeps no state between
    calls and only reads the model, and `lock` lets one thread at a time into Kiwi, so one
    analyser can serve every thread of the process (`shared_analyser`)."""

    def __init__(self, kiwi=None):
        if kiwi is None:
            from kiwipiepy import Kiwi

            kiwi = Kiwi()
        self.kiwi = kiwi
        self.lock = Lock()

    def _tokenize(self, line: str, pat):
        with self.lock:
            found = names_mod.spans(line, pat)
            if not found:
                return self.kiwi.tokenize(line)
            tokens = self.kiwi.tokenize(line, pretokenized=[(s, e, "NNP") for s, e in found])
            good = [s for s in found if _clean_after(s, tokens, line)]
            if len(good) == len(found):
                return tokens
            if not good:
                return self.kiwi.tokenize(line)
            return self.kiwi.tokenize(line, pretokenized=[(s, e, "NNP") for s, e in good])

    def morphs(
        self, text: str, names: Iterable[str] = (), after_digits: Iterable[str] = ()
    ) -> list[Morph]:
        """Tokenise line by line (keeps memory flat on whole novels). `text`
        must already be normalised (`names.normalise`)."""
        pat = names_mod.pattern(names, after_digits)
        out: list[Morph] = []
        offset = 0
        for line in text.splitlines(keepends=True):
            if line.strip():
                for t in self._tokenize(line, pat):
                    s = offset + t.start
                    out.append(Morph(t.form, t.tag, s, s + t.len))
            offset += len(line)
        return out

    def analyse(
        self,
        text: str,
        names: Iterable[str] = (),
        known_noun: Callable[[str], bool] | None = None,
        after_digits: Iterable[str] = (),
    ) -> list[Unit]:
        """Units of `text`. `names`: the names list (see `names.py`), `after_digits` those of
        them that may also follow a digit; `known_noun`: lexicon membership for the compound
        join."""
        text = names_mod.normalise(text)
        names = frozenset(names_mod.normalise(n) for n in names)
        after_digits = frozenset(names_mod.normalise(n) for n in after_digits)
        word_starts = [w.start() for w in _WORD.finditer(text)]
        morphs = join_compounds(self.morphs(text, names, after_digits), known_noun, names)
        return units_from_morphs(morphs, word_starts, names)

    def analyse_top_n(self, text: str, n: int = 3) -> list[list[Unit]]:
        """Units for each of Kiwi's n best analyses (used by the match report)."""
        text = names_mod.normalise(text)
        word_starts = [w.start() for w in _WORD.finditer(text)]
        result = []
        with self.lock:
            analyses = self.kiwi.analyze(text, top_n=n)
        for tokens, _score in analyses:
            morphs = [Morph(t.form, t.tag, t.start, t.start + t.len) for t in tokens]
            result.append(units_from_morphs(morphs, word_starts))
        return result

    @staticmethod
    def words(text: str) -> list[str]:
        """The whitespace-separated words, indexed like `Unit.word`."""
        return _WORD.findall(names_mod.normalise(text))
