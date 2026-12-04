"""Read the built lexicon table and look units up in it.

Lookup order for one (lemma, POS) candidate:
  exact      the row (lemma, POS)
  no-pos     the row (lemma, "") — words only POS-less sources know
  other-pos  any row with that lemma, best rank — covers Kiwi/list POS
             disagreements (그래서 MAJ vs TOPIK 불, 그 NP vs 관)
A unit's candidates are tried in order (공부하다 before 공부); the first
candidate that matches anything wins, except that among candidates of the
same group (사람들 / 사람: they differ only by 들 or 님) the best rank wins.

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
from dataclasses import dataclass
from pathlib import Path

from leveler.text import tags
from leveler.text.analyser import Unit

META_PREFIX = "# leveler-lexicon "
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
    match: str  # exact | no-pos | other-pos | partial | none | n/a (never looked up)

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
    def __init__(self, entries: list[Entry], meta: dict | None = None):
        self.meta = meta
        self.entries = {(e.lemma, e.pos): e for e in entries}
        self.by_lemma: dict[str, list[Entry]] = {}
        for e in entries:
            self.by_lemma.setdefault(e.lemma, []).append(e)

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def load(cls, path: Path) -> Lexicon:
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
        return cls(entries, meta)

    def has_noun(self, lemma: str) -> bool:
        """A noun or POS-less row exists. Decides whether Kiwi's pieces of a
        compound are joined (구조 + 조정 -> 구조조정)."""
        return any(e.pos in _NOUN_POS for e in self.by_lemma.get(lemma, ()))

    def lookup(self, lemma: str, pos: str) -> tuple[Entry | None, str]:
        if (lemma, pos) in self.entries:
            return self.entries[(lemma, pos)], "exact"
        if (lemma, "") in self.entries:
            return self.entries[(lemma, "")], "no-pos"
        others = self.by_lemma.get(lemma)
        if others:
            return min(others, key=_rank_key), "other-pos"
        return None, "none"

    def resolve(self, unit: Unit, *, prefer_longest: bool = False) -> Resolved:
        """Resolve a unit. The reader keeps the first match in longest-first candidate order."""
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
