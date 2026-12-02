"""Per-source importers. Each turns one word list into `Record`s.

Adding a frequency list = writing one small function here that yields
Records, and registering it in `SOURCES`. Everything downstream (merging,
rank resolution, the match report) works on Records only.

Homograph numbers (하다01, 있다1) are stripped here; the original headword
is kept in `Record.headword` so the built table can show what was merged.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from leveler.text import tags

_HOMOGRAPH = re.compile(r"^(.*?\D)\d+$")


@dataclass(frozen=True)
class Record:
    source: str
    headword: str  # exactly as in the source file
    lemma: str  # headword with homograph number / alternates removed
    pos: str | None  # coarse POS (see tags.py); None = the source gives none
    rank: int | None  # frequency rank, lower = more common
    level: str | None = None  # e.g. TOPIK A/B/C


def normalise_headword(word: str) -> str:
    """`하다01` -> `하다`; `스물(스무)` -> `스물`; NFC-normalised."""
    word = unicodedata.normalize("NFC", word.strip())
    word = word.split("(", 1)[0].strip()
    m = _HOMOGRAPH.match(word)
    return m.group(1) if m else word


def _parse_rank(value: str) -> int | None:
    """`123` -> 123; Kimchi's per-meaning ranks `123.2` -> 123; blank -> None."""
    value = value.strip()
    if not value:
        return None
    return int(value.split(".", 1)[0])


def _read_pipe(path: Path) -> Iterator[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f, delimiter="|")


def import_topik(path: Path) -> Iterator[Record]:
    """TOPIK/NIKL learner list: `Index|순위|단어|품사|풀이|등급`.

    순위 is a rank from the 2002 NIKL frequency survey (blank for 68 rows,
    mostly place names and numerals); 등급 is the A/B/C level.
    """
    for row in _read_pipe(path):
        head = row["단어"].strip()
        yield Record(
            source="topik",
            headword=head,
            lemma=normalise_headword(head),
            pos=tags.TOPIK_POS.get(row["품사"].strip()),
            rank=_parse_rank(row["순위"]),
            level=row["등급"].strip() or None,
        )


def import_rank_word(path: Path, source: str = "kimchi") -> Iterator[Record]:
    """A `Rank|Word` frequency list (Kimchi Reader format). Extra columns are
    ignored (hanbox's scraper adds meaning columns). No POS information.

    Kimchi marks morpheme boundaries with hyphens in some headwords
    (교수-님, 민주-당, 소-곱창); they are removed: 교수님.
    """
    for row in _read_pipe(path):
        head = row["Word"].strip()
        rank = _parse_rank(row["Rank"])
        if head and rank is not None:
            yield Record(source, head, normalise_headword(head.replace("-", "")), None, rank)


def kimchi_from_master(master_path: Path) -> list[tuple[int, str]]:
    """Pull `(rank, word)` pairs out of hanbox's master_words.csv.

    Stopgap until the full Kimchi list exists. The master list attached each
    Kimchi rank to a *numbered* TOPIK homograph (있다1) by "lowest number
    wins", which is arbitrary, so the number and the TOPIK POS are dropped:
    Kimchi itself has neither.
    """
    best: dict[str, int] = {}
    for row in _read_pipe(master_path):
        rank = _parse_rank(row["Kimchi Rank"])
        if rank is None:
            continue
        word = normalise_headword(row["Word"])
        best[word] = min(rank, best.get(word, rank))
    return sorted(((r, w) for w, r in best.items()), key=lambda rw: (rw[0], rw[1]))


def write_rank_word(pairs: list[tuple[int, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("Rank|Word\n")
        for rank, word in pairs:
            f.write(f"{rank}|{word}\n")


@dataclass(frozen=True)
class SourceSpec:
    importer: Callable[[Path], Iterator[Record]]
    # Paths relative to the data directory; the first one that exists is used.
    paths: tuple[str, ...]
    optional: bool = False  # skipped (not an error) when no path exists


SOURCES: dict[str, SourceSpec] = {
    "topik": SourceSpec(import_topik, ("sources/topik_words.csv",)),
    # The full Kimchi list lives in data/external/ (not redistributable, gitignored).
    # Without it, fall back to the ~3.5k ranks extracted from master_words.csv.
    "kimchi": SourceSpec(
        lambda p: import_rank_word(p, "kimchi"),
        ("external/kimchi_words.csv", "sources/kimchi_from_master.csv"),
    ),
    # Words Kimchi Reader users are learning: a different ordering, not corpus
    # frequency. Kept as its own column; not in the default rank priority.
    "kimchi_community": SourceSpec(
        lambda p: import_rank_word(p, "kimchi_community"),
        ("external/kimchi_community_words.csv",),
        optional=True,
    ),
}


def default_paths(data_dir: Path) -> dict[str, Path]:
    """Source name -> file to read, for the sources whose files exist."""
    out = {}
    for name, spec in SOURCES.items():
        found = [data_dir / p for p in spec.paths if (data_dir / p).exists()]
        if found:
            out[name] = found[0]
        elif not spec.optional:
            raise FileNotFoundError(f"no file for source {name!r}: tried {spec.paths}")
    return out


def default_priority(paths: dict[str, Path]) -> list[str]:
    """Full Kimchi list first when present. The master_words.csv stopgap ranks
    are unreliable for many very common words (주다 56778, 그리고 36095), so
    with only those, TOPIK's 2002 ranks go first."""
    if "kimchi" in paths and paths["kimchi"].name == "kimchi_words.csv":
        return ["kimchi", "topik"]
    return ["topik", "kimchi"]
