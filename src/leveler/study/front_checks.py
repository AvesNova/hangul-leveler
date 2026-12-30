"""Bare fronts against phrases: the seconds of an item and the share passed, from the log; and the
tests failed by the sense their phrase uses.

The answers of one word are alike, and within a block they have the same front, so the ranges are
over words: the words are drawn again with replacement (bootstrap), each with all its answers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from leveler.study.fronts import BARE, PHRASE, WHY_COIN, Sense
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


def decided_by_the_coin(item: Item) -> bool:
    """Whether a coin chose between the two kinds for this very showing. Only such answers compare
    the kinds fairly: a kind of front kept from earlier in the block comes again because of its
    answer (a failed test is taught, a failed card repeated), and without a coin the words
    differ."""
    front = item.shown["front"]
    return front["why"] == WHY_COIN and front["first_in_block"]


def compare_fronts(items: Sequence[Item]) -> FrontComparison:
    """The two kinds of front among `items`."""
    if not items:
        return FrontComparison(None, None, None, None)
    words = sorted({item.word for item in items})
    rows = {word: row for row, word in enumerate(words)}
    # (kinds, words, 3): the items, their seconds and their passes
    sums = np.zeros((2, len(words), 3))
    for item in items:
        kind = (BARE, PHRASE).index(item.shown["front"]["kind"])
        sums[kind, rows[item.word]] += (1.0, item.counted_seconds, float(item.passed))
    draws = np.random.default_rng(0).multinomial(
        len(words), np.full(len(words), 1 / len(words)), RESAMPLES
    )
    means, resampled, results = [], [], []
    for of_kind in sums:
        count = int(of_kind[:, 0].sum())
        if not count:
            results.append(None)
            continue
        drawn = draws @ of_kind  # (resamples, 3)
        with np.errstate(invalid="ignore"):  # a resample without items of this kind
            resampled.append(drawn[:, 1:] / drawn[:, :1])
        means.append(of_kind[:, 1:].sum(axis=0) / count)
        with_items = int((of_kind[:, 0] > 0).sum())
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
