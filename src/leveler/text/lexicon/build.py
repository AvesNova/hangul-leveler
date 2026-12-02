"""Merge Records from several sources into one table keyed by (lemma, POS).

Rules, in order:

1. Homographs collapse. Within one source, all records with the same
   (lemma, POS) merge; the best (lowest) rank and best (A < B < C) level win.
   들다01 and 들다04 both become (들다, PRED).
2. POS-less records (Kimchi, TOPIK 불 contractions) attach to *every* row
   that already has that lemma with a POS. If there is none, they get their
   own row with POS "" (empty), which lookups fall back to.
3. Each source keeps its own `<source>_rank` (and `<source>_level` if it has
   levels) column.
4. `rank` is the first non-empty source rank in `priority` order, and
   `rank_source` says which one. Sources not named in `priority` never set
   `rank` (they only get their own column). Ranks from different sources
   are on different scales; the priority decides whose scale wins per word.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from leveler.text.lexicon.sources import Record
from leveler.text.lexicon.table import META_PREFIX


@dataclass
class _Cell:
    rank: int | None = None
    level: str | None = None
    headwords: set[str] = field(default_factory=set)

    def add(self, rec: Record) -> None:
        if rec.rank is not None and (self.rank is None or rec.rank < self.rank):
            self.rank = rec.rank
        if rec.level is not None and (self.level is None or rec.level < self.level):
            self.level = rec.level
        self.headwords.add(rec.headword)


def build_rows(
    records_by_source: dict[str, Iterable[Record]], priority: list[str]
) -> tuple[list[str], list[dict[str, str]]]:
    """Return (column names, rows) for the merged table."""
    sources = list(records_by_source)
    unknown = [s for s in priority if s not in sources]
    if unknown:
        raise ValueError(f"priority names unknown sources: {unknown}")

    # cells[(lemma, pos)][source] -> _Cell
    cells: dict[tuple[str, str], dict[str, _Cell]] = defaultdict(dict)
    posless: list[Record] = []
    has_level: set[str] = set()
    for source, records in records_by_source.items():
        for rec in records:
            if rec.level is not None:
                has_level.add(source)
            if rec.pos is None:
                posless.append(rec)
            else:
                cells[(rec.lemma, rec.pos)].setdefault(source, _Cell()).add(rec)

    keys_by_lemma: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key in cells:
        keys_by_lemma[key[0]].append(key)
    for rec in posless:
        for key in keys_by_lemma.get(rec.lemma) or [(rec.lemma, "")]:
            cells[key].setdefault(rec.source, _Cell()).add(rec)

    columns = ["lemma", "pos", "rank", "rank_source"]
    for s in sources:
        columns.append(f"{s}_rank")
        if s in has_level:
            columns.append(f"{s}_level")
    columns.append("headwords")

    rows = []
    for (lemma, pos), by_src in sorted(cells.items()):
        row = {"lemma": lemma, "pos": pos, "rank": "", "rank_source": ""}
        for s in priority:
            cell = by_src.get(s)
            if cell and cell.rank is not None:
                row["rank"], row["rank_source"] = str(cell.rank), s
                break
        for s in sources:
            cell = by_src.get(s)
            row[f"{s}_rank"] = str(cell.rank) if cell and cell.rank is not None else ""
            if s in has_level:
                row[f"{s}_level"] = (cell.level or "") if cell else ""
        row["headwords"] = ";".join(
            f"{s}:{h}" for s in sources if s in by_src for h in sorted(by_src[s].headwords)
        )
        rows.append(row)
    return columns, rows


def write_table(
    columns: list[str], rows: list[dict[str, str]], path: Path, meta: dict | None = None
) -> None:
    """Write the table; `meta` (see `provenance.py`) goes on a first comment line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        if meta is not None:
            f.write(META_PREFIX + json.dumps(meta, ensure_ascii=False) + "\n")
        w = csv.DictWriter(f, fieldnames=columns, delimiter="|", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
