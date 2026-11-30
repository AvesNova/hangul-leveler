"""Optional Kimchi Reader frequency ranks for grammar patterns.

The Kimchi grammar list (`data/external/kimchi_grammar.csv`, `Rank|Item`) is
private and gitignored, so neither its ranks nor its keys appear in tracked
files. Which pattern corresponds to which Kimchi item is stored in a links file
(`Pattern|Item`) that lives with the private data:

    data/external/kimchi_grammar_links.csv   (preferred: next to the list)
    data/user/grammar/kimchi_links.csv       (local, gitignored)

Without these files everything still works; ranks are simply absent. A pattern
may also carry `kimchi = "..."` inline in a private pattern file.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .patterns import Pattern

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_RANKS = DATA_DIR / "external" / "kimchi_grammar.csv"
DEFAULT_LINKS = (
    DATA_DIR / "external" / "kimchi_grammar_links.csv",
    DATA_DIR / "user" / "grammar" / "kimchi_links.csv",
)


def _rows(path: Path) -> list[list[str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.reader(f, delimiter="|") if len(row) >= 2][1:]  # skip header


def load_ranks(path: Path) -> dict[str, int]:
    """Kimchi item -> rank (1 = most frequent)."""
    return {item.strip(): int(rank) for rank, item, *_ in _rows(path)}


def load_links(path: Path) -> dict[str, str]:
    """Pattern id -> Kimchi item."""
    return {pid.strip(): item.strip() for pid, item, *_ in _rows(path)}


@dataclass
class KimchiRanks:
    ranks: dict[str, int] = field(default_factory=dict)  # item -> rank
    links: dict[str, str] = field(default_factory=dict)  # pattern id -> item

    @classmethod
    def load(
        cls, ranks_path: Path | None = None, links_paths: Iterable[Path] | None = None
    ) -> KimchiRanks:
        ranks_path = ranks_path or DEFAULT_RANKS
        ranks = load_ranks(ranks_path) if ranks_path.exists() else {}
        links: dict[str, str] = {}
        for p in reversed(list(links_paths or DEFAULT_LINKS)):  # earlier paths win
            if p.exists():
                links.update(load_links(p))
        return cls(ranks, links)

    def __bool__(self) -> bool:
        return bool(self.ranks)

    def item(self, pattern: Pattern) -> str | None:
        return pattern.kimchi or self.links.get(pattern.id)

    def rank(self, pattern: Pattern) -> int | None:
        item = self.item(pattern)
        return self.ranks.get(item) if item else None

    def coverage(self, patterns: Iterable[Pattern]) -> dict:
        """Which Kimchi items have a pattern, which do not, and which links
        point at nothing (a stale links file)."""
        patterns = list(patterns)
        linked: dict[str, list[str]] = {}
        for p in patterns:
            item = self.item(p)
            if item:
                linked.setdefault(item, []).append(p.id)
        ids = {p.id for p in patterns}
        by_rank = sorted(self.ranks.items(), key=lambda kv: kv[1])
        return {
            "items": len(self.ranks),
            "mapped": [
                {"item": i, "rank": r, "patterns": linked[i]} for i, r in by_rank if i in linked
            ],
            "unmapped": [{"item": i, "rank": r} for i, r in by_rank if i not in linked],
            "unknown_items": sorted(i for i in linked if i not in self.ranks),
            "unknown_patterns": sorted(pid for pid in self.links if pid not in ids),
            "patterns_without_item": sum(1 for p in patterns if not self.item(p)),
        }
