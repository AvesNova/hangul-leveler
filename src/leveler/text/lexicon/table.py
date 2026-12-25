"""Read the built lexicon table and look units up in it.

Lookup order for one (lemma, POS) candidate:
  exact      the row (lemma, POS)
  no-pos     the row (lemma, "") — words only POS-less sources know
  krdict-pos the lemma has rows only under other POS, but KRDict has it with this POS:
             a row whose difficulty is KRDict's level for this POS and which has no
             rank (DET 수 "several" is not the rank-9 bound noun 수)
  other-pos  any row with that lemma, best rank — covers Kiwi/list POS
             disagreements (그래서 MAJ vs TOPIK 불, 그 NP vs 관)
A unit's candidates are tried in order (공부하다 before 공부); the first
candidate that matches anything wins, except that among candidates of the
same group (사람들 / 사람: they differ only by 들 or 님) the best rank wins.

Units that match nothing here can still be resolved by `leveler.text.resolver`, which adds the
match types derived (-게/-히/-이 adverb -> its adjective or verb), compound (parts all in the
lexicon), corrected (one jamo away from a frequent word) and may replace a Kiwi lemma that
exists nowhere by an alternative analysis's lemma.

A match on a `partial` candidate (a prefix or a non-transparent suffix was
dropped: 불확정성 -> 확정) has match "partial" and never counts as known
(`Resolved.scored_entry` is None). A content unit without candidates
(foreign script, hanja) resolves to match "none".

The built table starts with a `# leveler-lexicon {json}` line recording
where it came from (see `provenance.py`); it is kept in `Lexicon.meta`.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

from leveler.text import tags
from leveler.text.analyser import Unit
from leveler.text.lexicon.krdict import KrdictIndex, dictionary_classes
from leveler.text.lexicon.words import WordIndex, spelled

META_PREFIX = "# leveler-lexicon "
FREQUENT_RANK = 30000
DICTIONARY, FREQUENT, TAIL, NO_EVIDENCE = "dictionary", "frequent", "tail", "none"
_NOUN_POS = {tags.NOUN, ""}


@dataclass(frozen=True)
class Entry:
    lemma: str
    pos: str
    rank: int | None
    rank_source: str | None
    ranks: dict[str, int | None]
    levels: dict[str, str | None]
    headwords: str = ""


@dataclass(frozen=True)
class Resolved:
    unit: Unit
    lemma: str
    pos: str
    entry: Entry | None
    # exact | no-pos | krdict-pos | other-pos | partial | none | n/a (never looked up), and from
    # the resolver: derived | compound | corrected
    match: str
    parts: tuple[Entry, ...] = ()  # compound: the entry of each part
    matched_from: str | None = None  # the text's own lemma when `lemma` was derived or corrected
    # The distinct word the unit is (`lexicon/words.py`): what evidence about it is booked
    # under and what a card of it teaches. Empty for units that are not content. Set by
    # `Lexicon.identified` from the dictionary form and word class alone; the per-word record
    # of a text that is read replaces it with the word the use was checked to be.
    word: str = ""
    part_words: tuple[str, ...] = ()  # compound: the distinct word of each part

    @property
    def rank(self) -> int | None:
        return self.entry.rank if self.entry else None

    @property
    def scored_entry(self) -> Entry | None:
        """The entry the known-word model sees: none for a partial match."""
        return None if self.match == "partial" else self.entry


def _int(v: str) -> int | None:
    return int(v) if v.strip() else None


def _rank_key(e: Entry) -> tuple[bool, int]:
    return (e.rank is None, e.rank or 0)


def read_meta(path: Path) -> dict | None:
    """The provenance line of a built table, or None (older tables)."""
    with open(path, encoding="utf-8") as f:
        first = f.readline()
    if not first.startswith(META_PREFIX):
        return None
    return json.loads(first[len(META_PREFIX) :])


class Lexicon:
    def __init__(
        self,
        entries: list[Entry],
        meta: dict | None = None,
        krdict: KrdictIndex | None = None,
        words: WordIndex | None = None,
    ):
        self.meta = meta
        self.krdict = krdict or KrdictIndex()
        self.words = words or WordIndex()
        self.entries = {(e.lemma, e.pos): e for e in entries}
        self.by_lemma: dict[str, list[Entry]] = {}
        for e in entries:
            self.by_lemma.setdefault(e.lemma, []).append(e)

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def load(
        cls, path: Path, krdict: KrdictIndex | None = None, words: WordIndex | None = None
    ) -> Lexicon:
        entries = []
        meta = read_meta(path)
        with open(path, encoding="utf-8", newline="") as f:
            if meta is not None:
                f.readline()
            reader = csv.DictReader(f, delimiter="|")
            fields = reader.fieldnames or []
            rank_cols = [c[: -len("_rank")] for c in fields if c.endswith("_rank")]
            level_cols = [c[: -len("_level")] for c in fields if c.endswith("_level")]
            for row in reader:
                entries.append(
                    Entry(
                        lemma=row["lemma"],
                        pos=row["pos"],
                        rank=_int(row["rank"]),
                        rank_source=row["rank_source"] or None,
                        ranks={s: _int(row[f"{s}_rank"]) for s in rank_cols},
                        levels={s: row[f"{s}_level"] or None for s in level_cols},
                        headwords=row.get("headwords", ""),
                    )
                )
        return cls(entries, meta, krdict, words)

    def has_noun(self, lemma: str) -> bool:
        """A noun or POS-less row exists. Decides whether Kiwi's pieces of a
        compound are joined (구조 + 조정 -> 구조조정)."""
        return any(e.pos in _NOUN_POS for e in self.by_lemma.get(lemma, ()))

    def word_evidence(self, lemma: str) -> str:
        """How well a lemma, under any POS, is attested as a word (the one rule for "is this a
        word?"): dictionary (in KRDict), frequent (best frequency rank <= FREQUENT_RANK), tail
        (only a row without rank or beyond FREQUENT_RANK: the frequency lists are scraped from
        text and hold Kiwi's own non-words) or none (nowhere)."""
        if self.krdict.has_lemma(lemma):
            return DICTIONARY
        rows = self.by_lemma.get(lemma)
        if not rows:
            return NO_EVIDENCE
        best = min((e.rank for e in rows if e.rank is not None), default=None)
        return FREQUENT if best is not None and best <= FREQUENT_RANK else TAIL

    def is_word(self, lemma: str) -> bool:
        """The lemma is in KRDict or frequent: a word the reader may show whole."""
        return self.word_evidence(lemma) in (DICTIONARY, FREQUENT)

    def lookup(self, lemma: str, pos: str) -> tuple[Entry | None, str]:
        if (lemma, pos) in self.entries:
            return self.entries[(lemma, pos)], "exact"
        if (lemma, "") in self.entries:
            return self.entries[(lemma, "")], "no-pos"
        others = self.by_lemma.get(lemma)
        if others:
            level = self.krdict.level(lemma, pos)
            if level is not None:
                entry = Entry(lemma, pos, None, "krdict", {}, {"krdict": level})
                return entry, "krdict-pos"
            return min(others, key=_rank_key), "other-pos"
        return None, "none"

    def identified(self, resolved: Resolved) -> Resolved:
        """`resolved` with the distinct word code alone gives it (`WordIndex.default`): of the
        words its dictionary form can be in its word class, the most basic. A compound is
        its own word, spelled as written, and its parts are identified too. Only content units
        are a distinct word: grammar and names have none."""
        if resolved.unit.category != tags.CONTENT:
            return resolved
        if resolved.parts:
            return replace(
                resolved,
                word=spelled(resolved.lemma),
                part_words=tuple(
                    self.words.default(part.lemma, part.pos) for part in resolved.parts
                ),
            )
        exact = dictionary_classes([morph.tag for morph in resolved.unit.morphs], resolved.pos)
        return replace(
            resolved, word=self.words.default(resolved.lemma, resolved.pos, exact), part_words=()
        )

    def resolve(self, unit: Unit, *, prefer_longest: bool = False) -> Resolved:
        """Resolve a unit and identify its distinct word. The reader keeps the first match in
        longest-first candidate order."""
        return self.identified(self._resolve(unit, prefer_longest))

    def _resolve(self, unit: Unit, prefer_longest: bool) -> Resolved:
        cands = unit.candidates
        if not cands:
            how = "none" if unit.category == tags.CONTENT else "n/a"
            return Resolved(unit, unit.lemma, unit.pos, None, how)
        for i, c in enumerate(cands):
            entry, how = self.lookup(c.lemma, c.pos)
            if entry is None:
                continue
            # The scorer resolves variants such as 사람들 and 사람 by rank.
            for other in () if prefer_longest else cands[i + 1 :]:
                if other.group != c.group or other.partial != c.partial:
                    continue
                e2, how2 = self.lookup(other.lemma, other.pos)
                if e2 is not None and _rank_key(e2) < _rank_key(entry):
                    c, entry, how = other, e2, how2
            return Resolved(unit, c.lemma, c.pos, entry, "partial" if c.partial else how)
        return Resolved(unit, cands[0].lemma, cands[0].pos, None, "none")
