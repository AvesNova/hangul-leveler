"""What KRDict (한국어기초사전) says about each lemma: which parts of speech it has and the
best learner level of each. Read from the private gloss file; absent -> an empty index.

KRDict is used for two things here, never for ranks: knowing that a lemma is a real
dictionary word (so a Kiwi analysis that produced it is probably right), and giving a
difficulty level to a (lemma, POS) the frequency lists only know under another POS.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from leveler.text import tags

KRDICT_FILE = "external/glosses/krdict_glosses.csv"

_POS = {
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
_LEVEL_ORDER = ("초급", "중급", "고급", "없음")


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
                pos = _POS.get(row["pos"])
                if pos is None:
                    continue
                by_pos = index.levels.setdefault(row["lemma"], {})
                level = row["level"] if row["level"] in _LEVEL_ORDER else "없음"
                if pos not in by_pos or _LEVEL_ORDER.index(level) < _LEVEL_ORDER.index(by_pos[pos]):
                    by_pos[pos] = level
        return index

    def has_lemma(self, lemma: str) -> bool:
        return lemma in self.levels

    def level(self, lemma: str, pos: str) -> str | None:
        """The best level (초급 < 중급 < 고급 < 없음) of `lemma` as `pos`, or None."""
        return self.levels.get(lemma, {}).get(pos)
