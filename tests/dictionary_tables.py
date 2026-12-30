"""The tables that go with a test's own KRDict gloss table: the headwords (`text/lexicon/words.py`)
and the phrases (`app/dictionary.py`)."""

import csv
import io
from collections.abc import Iterable, Mapping
from pathlib import Path

from leveler.app.dictionary import GLOSSES_FILE, PHRASE_COLUMNS, PHRASES_FILE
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


def write_glosses_and_phrases(
    private: Path, gloss_table: str, phrases: Iterable[tuple[str, int, str]] = ()
) -> None:
    """Write KRDict's two tables of the private repository: `gloss_table` as it is, and `phrases`,
    each (entry id, sense, phrase), under the lemma and the meaning the gloss table gives."""
    rows = {
        (row["krdict_id"], int(row["sense"])): row
        for row in csv.DictReader(io.StringIO(gloss_table))
    }
    glosses, phrase_table = private / GLOSSES_FILE, private / PHRASES_FILE
    glosses.parent.mkdir(parents=True, exist_ok=True)
    glosses.write_text(gloss_table, encoding="utf-8")
    with open(phrase_table, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, PHRASE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for entry, sense, phrase in phrases:
            writer.writerow({**rows[entry, sense], "phrase": phrase})
