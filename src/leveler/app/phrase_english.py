"""The English of the dictionary phrases on card fronts: the store the back of a card reads
(`app/word_fronts.py`) and `leveler study translate-phrases` adds to (`app/phrase_translation.py`).

One file of the private repository, `glosses/phrase_english.jsonl`, append-only, a row for each word
and phrase:

    word            the distinct word (`text/lexicon/words.py`)
    entry, sense    the dictionary's entry and the number of the sense the phrase illustrates
    phrase          as the dictionary writes it
    english
    model           the model that answered
    effort          of its thinking; null: none was set
    prompt          the version of the prompt (`app/phrase_prompt.py`)
    time            when the call was made (UTC)
    log, request    the call: its file under `glosses/phrase_english/calls/`, and the digest of its
                    request there

The word and the sense are part of what a row is about: one phrase text can stand under several
words, and its English depends on the sense meant. A row that is not of this form, or a second one
for the same word, sense and phrase, raises at every look. The file is read as it grows, so a
running server has new rows at the next card it decides."""

from __future__ import annotations

from pathlib import Path

from leveler.stored import FoldedLog
from leveler.study.fronts import Sense

PHRASE_ENGLISH_FILE = "glosses/phrase_english.jsonl"

TEXT_FIELDS = (
    "word", "entry", "phrase", "english", "model", "prompt", "time", "log", "request",
)  # fmt: skip
FIELDS = frozenset({*TEXT_FIELDS, "sense", "effort"})

type PhraseKey = tuple[str, str, int, str]  # word, entry, sense, phrase


class PhraseEnglishError(ValueError):
    """A row of the store that cannot be."""


def phrase_key(word: str, sense: Sense, phrase: str) -> PhraseKey:
    return word, sense.entry, sense.number, phrase


def _take(english: dict[PhraseKey, str], row: dict) -> None:
    if not isinstance(row, dict) or row.keys() != FIELDS:
        raise PhraseEnglishError(f"{PHRASE_ENGLISH_FILE}: not the fields of a row: {row!r}")
    texts = [row[name] for name in TEXT_FIELDS]
    if not (
        all(isinstance(text, str) and text.strip() for text in texts)
        and type(row["sense"]) is int
        and (row["effort"] is None or isinstance(row["effort"], str))
    ):
        raise PhraseEnglishError(f"{PHRASE_ENGLISH_FILE}: a value that cannot be: {row!r}")
    key = (row["word"], row["entry"], row["sense"], row["phrase"])
    if key in english:
        raise PhraseEnglishError(f"{PHRASE_ENGLISH_FILE}: a second row for {key}")
    english[key] = row["english"]


class PhraseEnglish:
    def __init__(self, private_repo: Path) -> None:
        self._rows = FoldedLog[dict[PhraseKey, str]](
            private_repo / PHRASE_ENGLISH_FILE, dict, _take
        )

    def of(self, word: str, sense: Sense, phrase: str) -> str | None:
        """The English of a phrase of `word`; None when it was not translated."""
        return self._rows.current().get(phrase_key(word, sense, phrase))

    def add(self, row: dict) -> None:
        """Append a row; one that cannot be raises and does not reach the file."""
        self._rows.append(row)
