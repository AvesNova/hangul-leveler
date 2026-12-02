"""The item bank: lexicon words a quiz may show, their glosses, meaning-check options and a pool
of made-up words.

A lexicon lemma becomes a test item if
  - it has a rank <= MAX_RANK,
  - no source spells it with a hyphen (Kimchi's 교수-님, 소-곱창: a word plus
    a suffix or compound tail, not a dictionary headword) and no source
    calls it a proper noun,
  - it has two or more syllables, or is a TOPIK word (otherwise single
    syllables are mostly particles and fragments: 가, 도, 만),
  - Kiwi reads the bare lemma as exactly one content unit whose preferred
    form is the lemma itself, built only from a common noun, a verb or
    adjective stem, or an adverb (+ 하다/되다-type suffixes, + a prefix).
    That excludes proper nouns, pronouns, numerals, bound nouns, bare roots
    (깨끗) and noun + suffix forms (사람들, 교수님).
The item's POS is the one Kiwi gives (most Kimchi words have none in the list).
Its English gloss, for meaning checks, comes from `lexicon/glosses.py`: KRDict
when the private data checkout has it, else master_words.csv.

Building runs Kiwi over ~30k words and takes about half a minute, so the
bank is cached as JSON and rebuilt when the
lexicon or any word list changes.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from leveler.learner import made_up_words as pseudo
from leveler.text import tags
from leveler.text.lexicon import glosses as gloss_sources
from leveler.text.lexicon.glosses import content_words
from leveler.text.lexicon.sources import (
    _read_pipe,
    import_rank_word,
    import_topik,
    normalise_headword,
)
from leveler.text.lexicon.table import Lexicon

BANK_VERSION = 5
MAX_RANK = 30000
TEST_POS = (tags.NOUN, tags.PRED, tags.ADV)
_ALLOWED_TAGS = {"XPN", "NNG", "XR", "MAG", "MAJ", "VV", "VA", "XSV", "XSA"}

# Every word list we have, relative to the data directory. Used to reject
# pseudowords that are real words; missing files are skipped.
LIST_FILES = (
    "external/kimchi_words.csv",
    "external/kimchi_community_words.csv",
    "sources/kimchi_from_master.csv",
    "sources/topik_words.csv",
    "sources/master_words.csv",
)


@dataclass(frozen=True)
class Item:
    word: str
    pos: str
    rank: int
    gloss: str | None = None  # short English meaning, for meaning checks
    gloss_source: str | None = None  # "krdict" or "master": options never mix sources
    senses: tuple[str, ...] = ()  # every English meaning of the word known to the source
    gloss_pos: str = ""  # the gloss source's POS (KRDict 동사 / 형용사): options match it

    def __post_init__(self):
        object.__setattr__(self, "senses", tuple(self.senses))  # a list after JSON


@dataclass
class Bank:
    items: list[Item]  # sorted by rank
    pseudos: list[dict] = field(default_factory=list)  # word, pos, base, base_rank

    def to_json(self) -> dict:
        return {"items": [asdict(i) for i in self.items], "pseudos": self.pseudos}

    @classmethod
    def from_json(cls, d: dict) -> Bank:
        return cls([Item(**i) for i in d["items"]], d["pseudos"])


def testable_pos(lemma: str, analyser) -> str | None:
    """The coarse POS if Kiwi reads `lemma` as one clean content unit, else None."""
    units = [u for u in analyser.analyse(lemma) if u.candidates]
    if len(units) != 1:
        return None
    unit = units[0]
    form, pos = unit.candidates[0][:2]
    unit_tags = {tags.base_tag(m.tag) for m in unit.morphs}
    if form != lemma or pos not in TEST_POS or not unit_tags <= _ALLOWED_TAGS:
        return None
    if pos == tags.NOUN and "NNG" not in unit_tags:
        return None  # a bare root such as 깨끗
    return pos


def list_words(paths: list[Path]) -> set[str]:
    """Every headword (hyphens and homograph numbers removed) in the lists."""
    words: set[str] = set()
    for path in paths:
        if path.name.startswith("topik"):
            words.update(r.lemma for r in import_topik(path))
        elif path.name.startswith("master"):
            words.update(normalise_headword(row["Word"]) for row in _read_pipe(path))
        else:
            words.update(r.lemma for r in import_rank_word(path))
    return words


def select_items(
    lex: Lexicon, analyser, glosses: gloss_sources.Glosses, max_rank: int
) -> list[Item]:
    """(TOPIK 풀이 is not a gloss source: it is a Korean usage cue (밥을 ~) or
    hanja (問題), not a meaning, and next to English options it gives the answer away.)"""
    items = []
    for lemma, entries in lex.by_lemma.items():
        ranks = [e.rank for e in entries if e.rank is not None]
        if not ranks or min(ranks) > max_rank:
            continue
        if any("-" in e.headwords or e.pos == tags.PROPN for e in entries):
            continue
        in_topik = any(e.ranks.get("topik") or e.levels.get("topik") for e in entries)
        if len(lemma) < 2 and not in_topik:
            continue
        pos = testable_pos(lemma, analyser)
        if pos:
            g = glosses.get((lemma, pos))
            gloss = (g.text, g.source, g.senses, g.pos) if g else (None, None, (), "")
            items.append(Item(lemma, pos, min(ranks), *gloss))
    items.sort(key=lambda i: (i.rank, i.word))
    return items


def make_pseudos(
    items: list[Item],
    known: set[str],
    kiwi,
    n: int,
    seed: int = 0,
    common_words: set[str] | None = None,
    stats: Counter | None = None,
) -> list[dict]:
    """`n` pseudowords, made from bases spread evenly over log rank, so that
    a pseudoword can be shown among real words of similar difficulty."""
    strata = 10
    bottom = math.log(pseudo.MIN_BASE_RANK)
    top = math.log(max(i.rank for i in items) + 1)
    common = pseudo.common_syllables(i.word for i in items)
    out: list[dict] = []
    for s in range(strata):
        lo = bottom + (top - bottom) * s / strata
        hi = bottom + (top - bottom) * (s + 1) / strata
        bases = [(i.word, i.pos, i.rank) for i in items if lo <= math.log(i.rank) < hi]
        if bases:
            out += pseudo.generate(
                bases, known, kiwi, n // strata, common, seed + s, common_words, stats
            )
    return out


def build(
    lexicon_path: Path,
    list_paths: list[Path],
    glosses: gloss_sources.Glosses,
    analyser,
    max_rank: int = MAX_RANK,
    n_pseudo: int = 1500,
    seed: int = 0,
    stats: Counter | None = None,
) -> Bank:
    lex = Lexicon.load(lexicon_path)
    items = select_items(lex, analyser, glosses, max_rank)
    known = list_words(list_paths) | set(lex.by_lemma)
    common_words = {
        lemma
        for lemma, entries in lex.by_lemma.items()
        if any(e.rank is not None and e.rank <= pseudo.NEIGHBOUR_RANK for e in entries)
    }
    pseudos = make_pseudos(items, known, analyser.kiwi, n_pseudo, seed, common_words, stats)
    return Bank(items, pseudos)


def _stamp(paths: list[Path]) -> list:
    return [[str(p), p.stat().st_mtime_ns, p.stat().st_size] for p in paths]


def load_or_build(lexicon_path: Path, data_dir: Path, cache_path: Path, log=print) -> Bank:
    list_paths = [data_dir / f for f in LIST_FILES if (data_dir / f).exists()]
    gloss_paths = [
        p
        for p in (data_dir / gloss_sources.KRDICT_FILE, data_dir / gloss_sources.MASTER_FILE)
        if p.exists()
    ]
    key = {"version": BANK_VERSION, "files": _stamp([lexicon_path, *list_paths, *gloss_paths])}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("key") == key:
            return Bank.from_json(cached["bank"])
    from leveler.text.analyser import Analyser

    log("building the item bank (runs Kiwi over ~30k words) ...")
    bank = build(lexicon_path, list_paths, gloss_sources.load(data_dir), Analyser())
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"key": key, "bank": bank.to_json()}, ensure_ascii=False), encoding="utf-8"
    )
    glossed = sum(i.gloss is not None for i in bank.items)
    log(f"{len(bank.items)} items ({glossed} with a gloss), {len(bank.pseudos)} pseudowords")
    return bank


DISTRACTOR_POOL = 40  # meaning-check distractors come from this many words nearest in rank


def _style(item: Item) -> tuple:
    return (item.gloss_pos, item.gloss.startswith("be "), item.gloss.count(";"))


class MeaningOptions:
    """Builds the options of a "pick the meaning" check from the bank's glossed items."""

    def __init__(self, items: list[Item], rng: random.Random):
        self.rng = rng
        self.glossed: dict[tuple, list[Item]] = {}  # (POS, gloss source) -> items
        for item in items:
            if item.gloss:
                self.glossed.setdefault((item.pos, item.gloss_source), []).append(item)

    def options(self, item: Item) -> list[str] | None:
        """The gloss and three distractors, shuffled; None if there are not
        enough distractors. Distractors are glosses of words of the same POS,
        of similar rank and from the same gloss source, preferring ones of the
        same style (same source POS, such as 형용사; "be ..." or not; one or two
        parts), so that the wording gives nothing away. A distractor is
        skipped if it shares a content word with any meaning of the word (눈 is
        "eye" and "snow": "snowman" must not be a wrong answer) or with another
        option, or if the word's own gloss is one of the distractor word's
        meanings."""
        pool = self.glossed.get((item.pos, item.gloss_source), [])
        pool = [i for i in pool if i.word != item.word]
        pool.sort(key=lambda i: abs(math.log(i.rank / item.rank)))
        near = pool[:DISTRACTOR_POOL]
        taken = content_words(item.gloss) | set().union(*map(content_words, item.senses))
        mine = content_words(item.gloss)
        glosses: list[str] = []
        # same-style words may come from a wider rank window than the rest
        same = [c for c in pool[: 3 * DISTRACTOR_POOL] if _style(c) == _style(item)]
        same = self.rng.sample(same, len(same))[: DISTRACTOR_POOL // 2]
        rest = [c for c in self.rng.sample(near, len(near)) if _style(c) != _style(item)]
        for cand in same + rest:
            words = content_words(cand.gloss)
            if not words or words & taken:
                continue
            if mine & set().union(*map(content_words, cand.senses)):
                continue
            taken |= words
            glosses.append(cand.gloss)
            if len(glosses) == 3:
                break
        if len(glosses) < 3:
            return None
        options = [item.gloss, *glosses]
        self.rng.shuffle(options)
        return options
