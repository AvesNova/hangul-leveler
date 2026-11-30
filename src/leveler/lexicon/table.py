"""Read the built lexicon table and look units up in it.

Lookup order for one (lemma, POS) candidate:
  exact      the row (lemma, POS)
  no-pos     the row (lemma, "") — words only POS-less sources know
  other-pos  any row with that lemma, best rank — covers Kiwi/list POS
             disagreements (그래서 MAJ vs TOPIK 불, 그 NP vs 관)
A unit's candidates are tried in order (공부하다 before 공부); the first
candidate that matches anything wins.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from ..analyser import Unit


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
    match: str  # exact | no-pos | other-pos | none | n/a (never looked up)

    @property
    def rank(self) -> int | None:
        return self.entry.rank if self.entry else None


def _int(v: str) -> int | None:
    return int(v) if v.strip() else None


def _rank_key(e: Entry) -> tuple[bool, int]:
    return (e.rank is None, e.rank or 0)


class Lexicon:
    def __init__(self, entries: list[Entry]):
        self.entries = {(e.lemma, e.pos): e for e in entries}
        self.by_lemma: dict[str, list[Entry]] = {}
        for e in entries:
            self.by_lemma.setdefault(e.lemma, []).append(e)

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def load(cls, path: Path) -> Lexicon:
        entries = []
        with open(path, encoding="utf-8", newline="") as f:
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
        return cls(entries)

    def lookup(self, lemma: str, pos: str) -> tuple[Entry | None, str]:
        if (lemma, pos) in self.entries:
            return self.entries[(lemma, pos)], "exact"
        if (lemma, "") in self.entries:
            return self.entries[(lemma, "")], "no-pos"
        others = self.by_lemma.get(lemma)
        if others:
            return min(others, key=_rank_key), "other-pos"
        return None, "none"

    def resolve(self, unit: Unit) -> Resolved:
        if not unit.candidates:
            return Resolved(unit, unit.lemma, unit.pos, None, "n/a")
        for lemma, pos in unit.candidates:
            entry, how = self.lookup(lemma, pos)
            if entry is not None:
                return Resolved(unit, lemma, pos, entry, how)
        lemma, pos = unit.candidates[0]
        return Resolved(unit, lemma, pos, None, "none")
