"""Bare fronts against phrases: the seconds of an item and the share passed, from the log; and the
tests failed by the sense their phrase uses.

How likely the bare word is differs by word, with the number of its phrases, and so do the words
themselves. A plain mean of each kind would compare words with few phrases to words with many.
So the fair comparison takes only draws in which both kinds could come, and weights each answer by
one over the chance of the kind that was drawn (inverse probability weighting): of both kinds the
weighted answers then stand for the same draws. The means are weighted sums over the sum of the
weights. They assume that `chance_bare` is the true chance, which it is by construction. A word
with at most `fronts_not_repeated` + 1 fronts soon has a single one left to draw and drops out, so
the comparison is mostly about words with many phrases.

The answers of one word are alike, and within a study day they have the same front, so the ranges
are over words: the words are drawn again with replacement (bootstrap), each with all its answers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from leveler.study.fronts import BARE, PHRASE, Sense
from leveler.study.state import ACTION_TEST, Item, StudyState

RESAMPLES = 2000
LEAST_WORDS = 10  # with fewer a range says more than is known


@dataclass(frozen=True)
class Range:
    """A mean and its 95% range; None with under `LEAST_WORDS` words of either kind."""

    mean: float
    low: float | None
    high: float | None


@dataclass(frozen=True)
class FrontResult:
    items: int
    words: int
    seconds: Range
    passed: Range


@dataclass(frozen=True)
class FrontComparison:
    bare: FrontResult | None  # None: no items
    phrase: FrontResult | None
    more_seconds: Range | None  # phrase minus bare; None without items of both
    more_passed: Range | None


def items_with_drawn_front(state: StudyState) -> list[Item]:
    """The answered items whose front was drawn, by time: not those of the time before."""
    return [item for item in state.answered() if "chance" in (item.shown.get("front") or {})]


def both_kinds_could_come(item: Item) -> bool:
    """Whether the front was drawn for this very showing, and either kind could come. Only such
    answers compare the kinds fairly: a kind of front kept from earlier comes again because of its
    answer (a failed test is taught, a failed card repeated), and where one kind alone could come
    the words differ."""
    front = item.shown["front"]
    return front["first_in_span"] and 0 < front["chance_bare"] < 1


def one_over_chance(item: Item) -> float:
    """The weight of an answer in the fair comparison: one over the chance of its kind of front."""
    front = item.shown["front"]
    return 1 / (front["chance_bare"] if front["kind"] == BARE else 1 - front["chance_bare"])


def compare_fronts(
    items: Sequence[Item], weight: Callable[[Item], float] = lambda item: 1.0
) -> FrontComparison:
    """The two kinds of front among `items`, each item counted with its `weight`."""
    if not items:
        return FrontComparison(None, None, None, None)
    words = sorted({item.word for item in items})
    rows = {word: row for row, word in enumerate(words)}
    counts = np.zeros((2, len(words)), dtype=int)  # (kinds, words)
    # (kinds, words, 3): the weights, and the weighted seconds and passes
    sums = np.zeros((2, len(words), 3))
    for item in items:
        place = (BARE, PHRASE).index(item.shown["front"]["kind"]), rows[item.word]
        counts[place] += 1
        sums[place] += weight(item) * np.array([1.0, item.counted_seconds, float(item.passed)])
    draws = np.random.default_rng(0).multinomial(
        len(words), np.full(len(words), 1 / len(words)), RESAMPLES
    )
    means, resampled, results = [], [], []
    for of_kind, count_of_kind in zip(sums, counts, strict=True):
        count = int(count_of_kind.sum())
        if not count:
            results.append(None)
            continue
        drawn = draws @ of_kind  # (resamples, 3)
        with np.errstate(invalid="ignore"):  # a resample without items of this kind
            resampled.append(drawn[:, 1:] / drawn[:, :1])
        means.append(of_kind[:, 1:].sum(axis=0) / of_kind[:, 0].sum())
        with_items = int((count_of_kind > 0).sum())
        seconds, passed = _ranges(means[-1], resampled[-1], with_items)
        results.append(FrontResult(count, with_items, seconds, passed))
    differences = (None, None)
    if None not in results:
        fewest = min(result.words for result in results)
        differences = _ranges(means[1] - means[0], resampled[1] - resampled[0], fewest)
    return FrontComparison(*results, *differences)


@dataclass(frozen=True)
class SenseResult:
    """The answered front-only tests whose phrase uses one kind of sense."""

    tests: int
    words: int
    failed: int


def phrase_tests_by_sense(
    items: Sequence[Item], first_sense: Callable[[str], Sense | None]
) -> tuple[SenseResult, SenseResult]:
    """The tests among `items` whose front was a phrase: those of the word's first-listed sense
    (`first_sense`), and those of another one."""
    of_first, of_another = [], []
    for item in items:
        front = item.shown["front"]
        if item.action == ACTION_TEST and front["kind"] == PHRASE:
            uses_first = front["sense"] == first_sense(item.word).key()
            (of_first if uses_first else of_another).append(item)
    return tuple(
        SenseResult(
            len(tests), len({item.word for item in tests}), sum(not item.passed for item in tests)
        )
        for tests in (of_first, of_another)
    )


def _ranges(means: np.ndarray, resampled: np.ndarray, words: int) -> tuple[Range, Range]:
    if words < LEAST_WORDS:
        return Range(float(means[0]), None, None), Range(float(means[1]), None, None)
    low, high = np.nanpercentile(resampled, [2.5, 97.5], axis=0)
    return tuple(Range(float(means[i]), float(low[i]), float(high[i])) for i in range(2))
