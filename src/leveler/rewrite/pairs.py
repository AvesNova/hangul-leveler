"""Paragraph pairs for a native speaker's blind comparison (app/comparisons.py): the same
source paragraph as two runs retold it.

A pair is made where both runs finished the same section with one paragraph per source
paragraph, the two versions differ, and both are at least `least_eojeol` long (a short line of
dialogue says little about naturalness). Two runs of one method give control pairs: how often
a judge prefers one of two versions when nothing but chance separates them.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

LEAST_EOJEOL = 14


def paragraph_pairs(
    first: dict[str, dict],
    second: dict[str, dict],
    labels: tuple[str, str],
    least_eojeol: int = LEAST_EOJEOL,
) -> list[dict]:
    """Every usable pair of two runs' section records (`run.read_records`), in book order."""
    # The id is shown to the judge's browser, so it must not name the methods.
    comparison = hashlib.sha256("|".join(labels).encode()).hexdigest()[:6]
    pairs = []
    for section_id, record in first.items():
        other = second.get(section_id)
        if other is None:
            continue
        source, ours, theirs = record["source"], record["paragraphs"], other["paragraphs"]
        if not len(source) == len(ours) == len(theirs):
            continue
        for index, (a, b) in enumerate(zip(ours, theirs, strict=True)):
            if a == b or min(len(a.split()), len(b.split())) < least_eojeol:
                continue
            pairs.append(
                {
                    "id": f"{section_id}-p{index + 1}-{comparison}",
                    "section": section_id,
                    "paragraph": index + 1,
                    "source": source[index],
                    "versions": [{"label": labels[0], "text": a}, {"label": labels[1], "text": b}],
                }
            )
    return pairs


def add_pairs(path: Path, comparisons: list[tuple[list[dict], int]], seed: int) -> int:
    """Append to the pairs file a random `count` of each comparison's pairs, shuffled together;
    pairs already in the file stay where they are. Returns how many were added."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    present = {json.loads(line)["id"] for line in lines if line.strip()}
    randomness = random.Random(seed)
    chosen = []
    for pairs, count in comparisons:
        new = [pair for pair in pairs if pair["id"] not in present]
        chosen += randomness.sample(new, min(count, len(new)))
    randomness.shuffle(chosen)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        for pair in chosen:
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")
    return len(chosen)
