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
from collections.abc import Collection, Mapping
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

BANK_VERSION = 6
MAX_RANK = 100_000  # the quiz pool is the top 100,000 lemmas (learner.model.TOP_WORDS)
MAX_PSEUDO_BASE_RANK = 30_000  # made-up words are made from words the learner could plausibly know
TEST_POS = (tags.NOUN, tags.PRED, tags.ADV)
_ALLOWED_TAGS = {"XPN", "NNG", "XR", "MAG", "MAJ", "VV", "VA", "XSV", "XSA"}

RELATIONS_FILE = "external/glosses/krdict_relations.json"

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
    top = math.log(MAX_PSEUDO_BASE_RANK + 1)
    common = pseudo.common_syllables(i.word for i in items if i.rank <= MAX_PSEUDO_BASE_RANK)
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


# Check versions: 1 = 4 options by rank; 2 = 5 options (page v13); 3 = the options of
# MeaningOptions plus "I don't know"; 4 = the same options as 3 but forced choice (no
# "I don't know"), which has its own guess rate.
CHECK_VERSION = 3
FORCED_CHOICE_CHECK_VERSION = 4
WRONG_OPTIONS = 4
CANDIDATES_EXAMINED = 200  # random candidates of a tier looked at per attempt
BUILD_ATTEMPTS = 10  # options are built from random candidates; a failed attempt may succeed again


class MeaningOptions:
    """Builds the options of a "pick the meaning" check (version 3): the right gloss and four
    wrong ones, shuffled.

    Wrong options are glosses of other words of the same part of speech and gloss source, all
    from one tier of KRDict topic: the same detailed topic if enough words qualify, else the same
    broad topic, else any topic. A candidate is skipped if
      - it is a KRDict synonym, short form or full form of the word (`related`),
      - its gloss shares a content word with any meaning of the word (눈 is "eye" and "snow":
        "snowman" must not be a wrong answer) or with another option,
      - one of its own meanings shares a content word with the word's gloss.
    Every option is a gloss: at most two senses (or terms) of its word.

    Version 3 follows the written rules (SPEC §4) of version 2, which was built by a script that
    is not in the repository; its exact behaviour could not be checked, so this is a new version
    (its guess rate is estimated separately).
    """

    def __init__(
        self,
        items: list[Item],
        rng: random.Random,
        topics: Mapping[str, str] | None = None,
        related: Mapping[str, Collection[str]] | None = None,
    ):
        """`topics`: lemma -> KRDict topic "broad > detailed"; `related`: lemma -> lemmas that
        must not be its wrong options."""
        self.rng = rng
        self.topics = topics or {}
        self.related = related or {}
        # (gloss POS, gloss source) -> tier -> items; tiers: detailed topic, broad topic, None
        self.glossed: dict[tuple, dict[str | None, list[Item]]] = {}
        for item in items:
            if item.gloss:
                tiers = self.glossed.setdefault(self._group(item), {})
                for tier in self._tiers(item):
                    tiers.setdefault(tier, []).append(item)

    @staticmethod
    def _group(item: Item) -> tuple:
        return (item.gloss_pos or item.pos, item.gloss_source)

    def _tiers(self, item: Item) -> list[str | None]:
        """The tier keys under which `item` is a candidate: its detailed topic, its broad topic
        (marked with a trailing " >"), and None for any topic."""
        topic = self.topics.get(item.word)
        if not topic:
            return [None]
        return [topic, topic.split(" > ")[0] + " >", None]

    def options(self, item: Item) -> list[str] | None:
        """The gloss and four wrong options, shuffled; None if no tier has enough wrong options
        (or this random attempt found too few: callers may retry)."""
        tiers = self.glossed.get(self._group(item), {})
        for tier in self._tiers(item):
            wrong = self._wrong_options(item, tiers.get(tier, []))
            if wrong is not None:
                options = [item.gloss, *wrong]
                self.rng.shuffle(options)
                return options
        return None

    def _wrong_options(self, item: Item, candidates: list[Item]) -> list[str] | None:
        excluded_words = set(self.related.get(item.word, ())) | {item.word}
        mine = content_words(item.gloss)
        taken = mine | set().union(*map(content_words, item.senses))
        glosses: list[str] = []
        examined = self.rng.sample(candidates, min(len(candidates), CANDIDATES_EXAMINED))
        for candidate in examined:
            words = content_words(candidate.gloss)
            if candidate.word in excluded_words or not words or words & taken:
                continue
            if mine & set().union(*map(content_words, candidate.senses)):
                continue
            taken |= words
            glosses.append(candidate.gloss)
            if len(glosses) == WRONG_OPTIONS:
                return glosses
        return None

    def build(self, item: Item) -> list[str] | None:
        """`options` with up to BUILD_ATTEMPTS random attempts."""
        for _ in range(BUILD_ATTEMPTS):
            options = self.options(item)
            if options is not None:
                return options
        return None


def topics_from_facts(facts: Mapping[str, dict]) -> dict[str, str]:
    """lemma -> KRDict topic ("broad > detailed") for lemmas whose entry has one."""
    return {lemma: entry["sem"] for lemma, entry in facts.items() if entry.get("sem")}


def load_relations(data_dir: Path) -> dict[str, list[str]]:
    """KRDict synonym / short form / full form relations (private data), or {} if missing."""
    path = data_dir / RELATIONS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
