"""How often a word is met in general Korean: expected uses per eojeol, from its frequency rank.

    uses per eojeol of a spelling of rank r = scale * (r + offset) ^ -exponent

(the Zipf-Mandelbrot curve), fitted to counts of dictionary words in sample texts: books the reader
is not reading now. The fit compares square roots of the counted and the expected uses in
`RANK_BINS` bins of rank, equally wide on a log scale, which weights the bins about evenly for
counts. The rank tells the rate and not the word's own count, because one sample book uses its own
subject's words far too often and misses most rare words.

A spelling with several distinct words shares its rate among them in proportion to their uses in
the sample, with one use added to the word that code takes the spelling for (`WordIndex.default`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from leveler.text.lexicon.words import WordIndex, is_spelled

RANK_BINS = 40
_FIT_CELLS = 2000  # ranks this close on a log scale are read as one while fitting
# log scale, exponent, log offset
_STARTS = ((-2.0, 1.0, 3.0), (0.0, 1.1, 5.0), (2.0, 1.3, 6.0))
# wide of any language's curve; they only keep the fit to a few sentences finite
_BOUNDS = ((-15.0, 15.0), (0.3, 3.0), (-5.0, 10.0))


@dataclass(frozen=True)
class RankCurve:
    """The curve of the module docstring."""

    scale: float
    offset: float
    exponent: float

    def uses_per_eojeol(self, rank: np.ndarray) -> np.ndarray:
        return self.scale * (np.asarray(rank, dtype=float) + self.offset) ** -self.exponent

    @classmethod
    def fit(cls, ranks: np.ndarray, uses: np.ndarray, eojeol: int) -> RankCurve:
        """From each ranked spelling's uses in `eojeol` eojeol of text."""
        ranks, uses = np.asarray(ranks, dtype=float), np.asarray(uses, dtype=float)
        if eojeol <= 0 or not uses.sum() > 0:
            raise ValueError("the sample texts hold no word with a frequency rank")
        log_rank = np.log(ranks)
        width = max(float(np.ptp(log_rank)), 1e-9)
        place = (log_rank - log_rank.min()) / width
        cell = np.minimum((place * _FIT_CELLS).astype(int), _FIT_CELLS - 1)
        spellings = np.bincount(cell, minlength=_FIT_CELLS)
        used = spellings > 0
        rank_of_cell = np.bincount(cell, ranks, _FIT_CELLS)[used] / spellings[used]
        spellings = spellings[used]
        bin_of_cell = np.flatnonzero(used) * RANK_BINS // _FIT_CELLS
        counted = np.sqrt(np.bincount(cell * RANK_BINS // _FIT_CELLS, uses, RANK_BINS))

        def loss(parameters: np.ndarray) -> float:
            log_scale, exponent, log_offset = parameters
            rate = np.exp(log_scale - exponent * np.log(rank_of_cell + np.exp(log_offset)))
            expected = np.bincount(bin_of_cell, rate * spellings * eojeol, RANK_BINS)
            return float(((counted - np.sqrt(expected)) ** 2).sum())

        options = {"maxiter": 8000, "maxfev": 8000, "xatol": 1e-6, "fatol": 1e-6}
        log_scale, exponent, log_offset = min(
            (
                minimize(loss, start, method="Nelder-Mead", bounds=_BOUNDS, options=options)
                for start in _STARTS
            ),
            key=lambda result: result.fun,
        ).x
        return cls(float(np.exp(log_scale)), float(np.exp(log_offset)), float(exponent))


def word_rates(
    uses: Mapping[str, int], eojeol: int, rank_of_spelling: Mapping[str, int], words: WordIndex
) -> tuple[RankCurve, dict[str, float]]:
    """The curve, and the uses per eojeol of every distinct word of the dictionary whose spelling
    has a rank. `uses`: distinct word -> its uses in the sample of `eojeol` eojeol."""
    of_spelling: Counter = Counter()
    for word, count in uses.items():
        if not is_spelled(word):
            of_spelling[words.headword(word)] += count
    spellings = [spelling for spelling in rank_of_spelling if words.words(spelling)]
    ranks = np.array([rank_of_spelling[spelling] for spelling in spellings])
    curve = RankCurve.fit(ranks, np.array([of_spelling[s] for s in spellings]), eojeol)
    rates = {}
    for spelling, rate in zip(spellings, curve.uses_per_eojeol(ranks).tolist(), strict=True):
        most_basic = words.default(spelling, "")
        shares = {
            word.identity: uses.get(word.identity, 0) + (word.identity == most_basic)
            for word in words.words(spelling)
        }
        total = sum(shares.values())
        rates.update({word: rate * share / total for word, share in shares.items() if share})
    return curve, rates
