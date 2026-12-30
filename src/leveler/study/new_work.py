"""The rule that picks new work: which word to test or to teach next.

This is the one place that decides it. It is given the candidates as arrays, with the forecast
chance known, the gain and the expected seconds of each, and returns one of them with the chance it
had of being picked. What may be a candidate at all (words with a card, resting words, whether a
teaching still fits) is decided before (`next_item.py`).

The rule: best first. The candidate with the most gain per second is picked. A share of the picks
(`random_share`) is instead a test of a word drawn by its frequency in general Korean, with
replacement, from every word that can be tested, words tested before included: these answers check
the forecasts on words the ranking would never show. They are a share of the new work and never
the whole of it: without a candidate to rank there is no pick, unless the share is 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Candidates:
    """Arrays, one entry per possible action."""

    is_teaching: np.ndarray  # else a test
    chance_known: np.ndarray
    gain: np.ndarray
    seconds: np.ndarray
    ranked: np.ndarray  # may be picked as the best
    frequency: np.ndarray  # the weight in the random draw; 0: cannot be drawn


@dataclass(frozen=True)
class Pick:
    index: int
    chance: float  # that this rule picked this candidate, by either of its parts
    by_random_part: bool


def pick_new_work(
    candidates: Candidates, random_share: float, generator: np.random.Generator
) -> Pick | None:
    """One candidate, or None when there is nothing to pick."""
    worth = candidates.ranked & (candidates.gain > 0)
    value = np.where(worth, candidates.gain / candidates.seconds, -np.inf)
    best = int(np.argmax(value)) if worth.any() else None
    if best is None and random_share < 1:
        return None
    total = float(candidates.frequency.sum())
    if not total > 0:
        return None if best is None else Pick(best, 1.0, False)
    by_random_part = bool(generator.random() < random_share)
    if by_random_part:
        up_to = np.cumsum(candidates.frequency)
        index = int(np.searchsorted(up_to, generator.random() * up_to[-1], side="right"))
    else:
        index = best
    chance = random_share * float(candidates.frequency[index]) / total
    if index == best:
        chance += 1.0 - random_share
    return Pick(index, chance, by_random_part)
