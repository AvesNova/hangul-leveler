"""The table of headwords beside a test's own KRDict table (`text/lexicon/words.py`)."""

import csv
from collections.abc import Mapping
from pathlib import Path

from leveler.text.lexicon.krdict import (
    HEADWORD_KEY_COLUMN,
    KRDICT_FILE,
    STANDARD_HEADWORDS_FILE,
    WORD_CLASSES,
)


def write_headwords(data_dir: Path, keys: Mapping[str, str] | None = None) -> None:
    """Write the headword table for the content entries of the KRDict table under `data_dir`:
    `keys` maps entry id to headword key; an entry it does not name is a word of its own."""
    keys = keys or {}
    with open(data_dir / KRDICT_FILE, encoding="utf-8", newline="") as file:
        lemmas = {
            row["krdict_id"]: row["lemma"]
            for row in csv.DictReader(file)
            if row["pos"] in WORD_CLASSES
        }
    if unknown := keys.keys() - lemmas.keys():
        raise ValueError(f"no content entry has these ids: {sorted(unknown)}")
    lines = [f"krdict_id,lemma,{HEADWORD_KEY_COLUMN}"]
    lines += [f"{id_},{lemma},{keys.get(id_, '')}" for id_, lemma in lemmas.items()]
    (data_dir / STANDARD_HEADWORDS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
