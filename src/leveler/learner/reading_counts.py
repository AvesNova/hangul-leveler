"""Reading outcomes of some words, counted by what the reading readout distinguishes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from leveler.learner.ordered_readout import READING_OUTCOMES


@dataclass(frozen=True, eq=False)
class ReadingCounts:
    """One cell per (word, book slot, repeat count k, lasting count u) that has outcomes, sorted in
    that order, so that equal counts are equal arrays (`of`)."""

    words: int  # how many words the cells are of: rows 0 to words - 1
    slots: int  # book slots, slot 0 (no book) included
    word: np.ndarray  # (cells,) row of the word
    slot: np.ndarray  # (cells,)
    repeats: np.ndarray  # (cells,) k, at most REPEAT_COUNT_CAP
    passed: np.ndarray  # (cells,) u
    outcomes: np.ndarray  # (cells, outcomes) counts in `READING_OUTCOMES` order

    def __post_init__(self) -> None:
        cells = len(self.word)
        if self.outcomes.shape != (cells, len(READING_OUTCOMES)):
            raise ValueError(f"reading outcomes have the wrong shape: {self.outcomes.shape}")
        for name, size in (("word", self.words), ("slot", self.slots)):
            values = getattr(self, name)
            if cells and not (0 <= values.min() and values.max() < size):
                raise ValueError(f"reading outcomes of a {name} outside 0 to {size - 1}")
        if cells and min(self.repeats.min(), self.passed.min()) < 0:
            raise ValueError("a repeat count or a lasting count is negative")

    @classmethod
    def of(
        cls,
        words: int,
        slots: int,
        cells: Sequence[Sequence[int]] | np.ndarray,
        outcomes: np.ndarray,
    ) -> ReadingCounts:
        """From rows of (word, slot, k, u) in any order, each with its outcome counts. Rows alike in
        all four are added up, rows without outcomes left out."""
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, 4)
        outcomes = np.asarray(outcomes, dtype=float).reshape(-1, len(READING_OUTCOMES))
        seen = outcomes.any(axis=1)
        unique, cell_of = np.unique(cells[seen], axis=0, return_inverse=True)
        counts = np.zeros((len(unique), len(READING_OUTCOMES)))
        np.add.at(counts, cell_of.ravel(), outcomes[seen])
        return cls(words, slots, *unique.T, counts)

    def __len__(self) -> int:
        return len(self.word)

    def of_words(self, rows: Sequence[int | None]) -> ReadingCounts:
        """The counts of other rows of words: row i holds those of word `rows[i]` (None: a word
        without any). A word may come several times."""
        starts = np.searchsorted(self.word, np.arange(self.words + 1))
        lengths = np.diff(starts)
        taken = np.array([-1 if row is None else row for row in rows], dtype=np.int64)
        number = np.where(taken < 0, 0, np.append(lengths, 0)[taken])
        row = np.repeat(np.arange(len(taken)), number)
        # the place of each cell within its word's run of cells
        within = np.arange(len(row)) - np.repeat(np.cumsum(number) - number, number)
        cells = starts[taken[row]] + within
        return ReadingCounts(
            len(taken),
            self.slots,
            row,
            self.slot[cells],
            self.repeats[cells],
            self.passed[cells],
            self.outcomes[cells],
        )

    def _table(self) -> np.ndarray:
        """(cells, 7): word, slot, k, u and the outcome counts."""
        return np.column_stack((self.word, self.slot, self.repeats, self.passed, self.outcomes))

    def equals(self, other: ReadingCounts) -> bool:
        return (self.words, self.slots) == (other.words, other.slots) and np.array_equal(
            self._table(), other._table()
        )

    def words_that_differ(self, other: ReadingCounts) -> np.ndarray:
        """(words,): whether a word's counts are others in `other`, which is of the same words."""
        differ = np.zeros(self.words, dtype=bool)
        if not self.equals(other):
            rows, times = np.unique(
                np.concatenate((self._table(), other._table())), axis=0, return_counts=True
            )
            differ[rows[times == 1, 0].astype(int)] = True
        return differ

    def tobytes(self) -> bytes:
        """Identifies the counts, for a digest."""
        return np.array([self.words, self.slots]).tobytes() + self._table().tobytes()
