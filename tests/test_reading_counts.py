"""Reading outcomes counted in cells: only the combinations that occur."""

import numpy as np
import pytest

from leveler.learner.reading_counts import ReadingCounts

TAP, NO_TAP = (1, 0, 0), (0, 0, 1)
CELLS = [(2, 1, 0, 7), (0, 1, 3, 2), (0, 1, 3, 2), (0, 1, 0, 900), (1, 1, 0, 0)]
COUNTS = ReadingCounts.of(4, 2, CELLS, [NO_TAP, NO_TAP, TAP, NO_TAP, (0, 0, 0)])


def rows(counts):
    return [
        (*map(int, cell[:4]), *map(float, cell[4]))
        for cell in zip(
            counts.word, counts.slot, counts.repeats, counts.passed, counts.outcomes, strict=True
        )
    ]


def test_alike_rows_are_one_cell_and_rows_without_outcomes_none():
    assert rows(COUNTS) == [(0, 1, 0, 900, 0, 0, 1), (0, 1, 3, 2, 1, 0, 1), (2, 1, 0, 7, 0, 0, 1)]


def test_the_order_of_the_rows_does_not_matter():
    again = ReadingCounts.of(4, 2, CELLS[::-1], [(0, 0, 0), NO_TAP, TAP, NO_TAP, NO_TAP])
    assert again.equals(COUNTS) and again.tobytes() == COUNTS.tobytes()
    assert not again.words_that_differ(COUNTS).any()


def test_cells_of_other_rows_of_words():
    taken = COUNTS.of_words([2, None, 0, 3, 2])
    assert rows(taken) == [
        (0, 1, 0, 7, 0, 0, 1),
        (2, 1, 0, 900, 0, 0, 1),
        (2, 1, 3, 2, 1, 0, 1),
        (4, 1, 0, 7, 0, 0, 1),
    ]
    assert taken.words == 5
    assert len(COUNTS.of_words([])) == len(COUNTS.of_words([None])) == 0


def test_a_word_differs_when_any_count_of_it_does():
    other = ReadingCounts.of(4, 2, [*CELLS[:4], (3, 1, 0, 0)], [NO_TAP, NO_TAP, TAP, TAP, TAP])
    assert COUNTS.words_that_differ(other).tolist() == [True, False, False, True]
    later = ReadingCounts.of(4, 2, [(2, 1, 0, 8), *CELLS[1:4]], [NO_TAP, NO_TAP, TAP, NO_TAP])
    assert COUNTS.words_that_differ(later).tolist() == [False, False, True, False]
    assert COUNTS.tobytes() != later.tobytes()


def test_counts_outside_the_words_and_slots_and_negative_ones_are_refused():
    for cell, message in (
        ((4, 1, 0, 0), "a word outside 0 to 3"),
        ((0, 2, 0, 0), "a slot outside 0 to 1"),
        ((0, 1, 0, -1), "negative"),
    ):
        with pytest.raises(ValueError, match=message):
            ReadingCounts.of(4, 2, [cell], [TAP])
    assert np.array_equal(COUNTS.outcomes.sum(axis=0), [1, 0, 3])
