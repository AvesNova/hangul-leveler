"""Where a built lexicon came from, and whether it is stale.

`leveler lexicon build` writes a first line `# leveler-lexicon {json}` with:

  fingerprint  sha256 over BUILD_FORMAT, the rank priority, and every source's
               name, file name and file contents
  sources      source name -> file name and record count
  priority     the rank priority used
  rows         rows in the table
  full_list    whether the full frequency list (data/external/kimchi_words.csv)
               was used. Without it ranks come from TOPIK's 2002 survey and a
               3.5k-word stopgap, and are unreliable beyond a few thousand words.

The default `data/lexicon.csv` is rebuilt automatically whenever the
fingerprint of the current source files differs from the recorded one
(`cli.load_lexicon`). Every score reports `identity()` of the lexicon used.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

# Bump when the build rules change, so existing tables are rebuilt.
BUILD_FORMAT = 2
FULL_LIST_FILE = "kimchi_words.csv"
FALLBACK_WARNING = (
    "the full frequency list (data/external/kimchi_words.csv) is missing: ranks come "
    "from TOPIK and a small stopgap list and are unreliable beyond a few thousand words"
)


def _file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(paths: dict[str, Path], priority: list[str]) -> str:
    h = hashlib.sha256(f"format={BUILD_FORMAT};priority={','.join(priority)}".encode())
    for name in sorted(paths):
        h.update(f";{name}={paths[name].name}:{_file_digest(paths[name])}".encode())
    return h.hexdigest()


def is_full_list(paths: dict[str, Path]) -> bool:
    return "kimchi" in paths and paths["kimchi"].name == FULL_LIST_FILE


def make_meta(
    paths: dict[str, Path], priority: list[str], counts: dict[str, int], rows: int
) -> dict:
    return {
        "fingerprint": fingerprint(paths, priority),
        "sources": {n: {"file": p.name, "records": counts.get(n)} for n, p in paths.items()},
        "priority": priority,
        "rows": rows,
        "full_list": is_full_list(paths),
    }


def identity(meta: dict | None, path: Path, rows: int) -> dict:
    """What `score --json` reports about the lexicon it used."""
    if meta is None:
        return {
            "path": str(path),
            "rows": rows,
            "fingerprint": None,
            "sources": None,
            "full_list": None,
            "warning": "lexicon has no provenance record: rebuild it with `leveler lexicon build`",
        }
    return {
        "path": str(path),
        "rows": rows,
        "fingerprint": meta["fingerprint"],
        "sources": meta["sources"],
        "priority": meta["priority"],
        "full_list": meta["full_list"],
        "warning": None if meta["full_list"] else FALLBACK_WARNING,
    }
