"""What KRDict (한국어기초사전) says about each lemma: which parts of speech it has and the
best learner level of each. Read from the private gloss file; absent -> an empty index.

KRDict is used for two things here, never for ranks: knowing that a lemma is a real
dictionary word (so a Kiwi analysis that produced it is probably right), and giving a
difficulty level to a (lemma, POS) the frequency lists only know under another POS.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from leveler.text import tags

KRDICT_FILE = "external/glosses/krdict_glosses.csv"
# Which headword of the Standard Korean Dictionary each entry sits under: entries of one lemma
# with the same key are one word (built by `text/lexicon/headword_mapping.py`).
STANDARD_HEADWORDS_FILE = "external/glosses/krdict_standard_headwords.csv"
HEADWORD_KEY_COLUMN = "headword_key"

# The dictionary's word classes of content words, and the coarse class of each.
WORD_CLASSES = {
    "명사": tags.NOUN,
    "의존 명사": tags.NOUN,
    "대명사": tags.NOUN,
    "수사": tags.NOUN,
    "동사": tags.PRED,
    "형용사": tags.PRED,
    "보조 동사": tags.PRED,
    "보조 형용사": tags.PRED,
    "부사": tags.ADV,
    "관형사": tags.DET,
    "감탄사": tags.INTJ,
}
LEVEL_ORDER = ("초급", "중급", "고급", "없음")  # most basic first; the last: no level given
AUXILIARY_CLASSES = frozenset({"보조 동사", "보조 형용사"})
# The dictionary word classes an analyser tag (Kiwi's, without its -I/-R marks) can be an entry
# of: finer than the coarse classes, which merge verbs with adjectives and nouns with pronouns.
DICTIONARY_CLASSES_OF_TAG = {
    "NNG": ("명사",),
    "NNP": ("명사",),
    "NNB": ("의존 명사", "명사"),
    "NP": ("대명사",),
    "NR": ("수사",),
    "XR": ("명사",),
    "VV": ("동사",),
    "VA": ("형용사",),
    "VX": ("보조 동사", "보조 형용사"),
    "MAG": ("부사",),
    "MAJ": ("부사",),
    "MM": ("관형사",),
    "IC": ("감탄사",),
    # a derived word is of the class its last suffix makes it
    "XSV": ("동사",),
    "XSA": ("형용사",),
    "XSM": ("부사",),
}

_DERIVING_SUFFIXES = frozenset({"XSV", "XSA", "XSM"})


def dictionary_classes(morph_tags: Sequence[str], word_class: str) -> tuple[str, ...]:
    """The dictionary word classes a unit analysed as these morphemes can be an entry of, as
    the coarse `word_class` it was looked up under: the class its last deriving suffix makes
    it, else its first morpheme's. Empty when the tags say nothing that agrees with
    `word_class` (the lookup dropped the suffix, or changed the class)."""
    if not morph_tags:
        return ()
    last = tags.base_tag(morph_tags[-1])
    tag = last if len(morph_tags) > 1 and last in _DERIVING_SUFFIXES else morph_tags[0]
    classes = DICTIONARY_CLASSES_OF_TAG.get(tags.base_tag(tag), ())
    return tuple(name for name in classes if WORD_CLASSES[name] == word_class)


@dataclass
class KrdictIndex:
    levels: dict[str, dict[str, str]] = field(default_factory=dict)  # lemma -> POS -> level

    @classmethod
    def load(cls, data_dir: Path) -> KrdictIndex:
        path = data_dir / KRDICT_FILE
        index = cls()
        if not path.exists():
            return index
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pos = WORD_CLASSES.get(row["pos"])
                if pos is None:
                    continue
                by_pos = index.levels.setdefault(row["lemma"], {})
                level = row["level"] if row["level"] in LEVEL_ORDER else "없음"
                if pos not in by_pos or LEVEL_ORDER.index(level) < LEVEL_ORDER.index(by_pos[pos]):
                    by_pos[pos] = level
        return index

    def has_lemma(self, lemma: str) -> bool:
        return lemma in self.levels

    def level(self, lemma: str, pos: str) -> str | None:
        """The best level (초급 < 중급 < 고급 < 없음) of `lemma` as `pos`, or None."""
        return self.levels.get(lemma, {}).get(pos)
