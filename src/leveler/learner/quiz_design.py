"""How quiz words are drawn: the pools and the draw probabilities (quiz_types.py picks one).

Every item is drawn at random with a known probability (never "the top k"), so that estimates
from the answers can be corrected for how the items were chosen. Items are drawn one at a time
without replacement; each recorded probability is that of the draw over the pool remaining at
that moment. Sessions are tiny next to the ~45,000-word pool, so this differs little from the
unconditional inclusion probability, and it is exact for what was done.

Designs
  uncertainty_floor  real words (general quiz): `uncertainty_share` of the probability follows
            each word's standard deviation of theta (the model's uncertainty about it; Neyman
            allocation for estimating a total) and the rest a smooth rank target (the floor,
            flat by default), so that every word keeps a chance.
  smooth    real words: a smooth target density over log rank (`SmoothRankTarget`): a floor plus
            a bump centred on the mid-frequency words, divided by how crowded the pool is there,
            so the draw follows the target however many words each rank range holds.
  made_up   a made-up word, uniform over the made-up words not yet used.
The pool is set by the quiz type: all bank words (general), or those never answered (validation).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from leveler.learner.item_bank import Item, MeaningOptions

# (lowest rank, highest rank) of each band, both inclusive: 1-1k, 1k-5k, 5k-20k, 20k-50k, 50k-100k
RANK_BANDS = ((1, 1_000), (1_001, 5_000), (5_001, 20_000), (20_001, 50_000), (50_001, 100_000))

UNCERTAINTY_FLOOR_DESIGN = "uncertainty_sd_with_floor"
SMOOTH_DESIGN = "smooth_rank_target"
MADE_UP_DESIGN = "made_up_uniform"


def band_of(rank: int) -> int:
    """Index in RANK_BANDS of a rank, or -1 above the last band."""
    for index, (_, highest) in enumerate(RANK_BANDS):
        if rank <= highest:
            return index
    return -1


def checkable_words(items: list[Item], options: MeaningOptions) -> frozenset[str]:
    """Words for which a meaning check can be built (a gloss and enough wrong options)."""
    return frozenset(item.word for item in items if item.gloss and options.build(item))


def uncertainty_floor_weights(
    uncertainty: np.ndarray,
    floor_weights: np.ndarray,
    available: np.ndarray,
    uncertainty_share: float,
) -> np.ndarray:
    """The general draw's probability per item, summing to 1 over the available items:
    `uncertainty_share` follows `uncertainty` (a word's standard deviation of theta)
    and the rest follows the `floor_weights`."""
    uncertainty_part = np.where(available, uncertainty, 0.0)
    if uncertainty_part.sum() <= 0:
        raise ValueError("no available word has any uncertainty to draw by")
    return uncertainty_share * uncertainty_part / uncertainty_part.sum() + (
        1 - uncertainty_share
    ) * normalised_weights(floor_weights, available)


def draw(weights: np.ndarray, generator: np.random.Generator) -> tuple[int, float]:
    """One index drawn with the given probabilities, and the probability it had."""
    index = int(generator.choice(len(weights), p=weights))
    return index, float(weights[index])


@dataclass(frozen=True)
class SmoothRankTarget:
    """The smooth target draw's settings (recorded in every selection's parameters).

    x = ln(max(rank, minimum_rank)). The band coordinate t(x) runs 0, 1, 2, ... through the
    `knots` (ranks) by monotone PCHIP interpolation, so t' is positive and continuous. The
    target density along t is floor + `bump_height` times a Gaussian bump (centre, width in band
    units); a bump_height of 0 is the flat
    target. The pool's own density along ln(rank) is estimated with a Gaussian kernel of
    `bandwidth` (log units).
    """

    knots: tuple[int, ...] = (100, 1_000, 5_000, 20_000, 50_000, 100_000)
    floor: float = 0.3
    bump_height: float = 1.0
    centre: float = 1.9
    width: float = 0.6
    minimum_rank: int = 100
    bandwidth: float = 0.25

    def parameters(self) -> dict:
        return asdict(self)


SMOOTH_TARGET = SmoothRankTarget()
FLAT_RANK_TARGET = SmoothRankTarget(floor=1.0, bump_height=0.0)  # g = 1: equal mass along t
_DENSITY_GRID_STEP = 0.005  # log-rank units; much finer than the kernel bandwidth


def _pool_density(log_ranks: np.ndarray, at: np.ndarray, bandwidth: float) -> np.ndarray:
    """Gaussian kernel density of `log_ranks` (integrates to 1), evaluated at `at`. Computed on a
    fine grid (histogram smoothed by the kernel), which agrees with the exact sum to well under
    a percent and avoids a pool-size squared computation."""
    grid = np.arange(0.0, log_ranks.max() + 4 * bandwidth, _DENSITY_GRID_STEP)
    counts, _ = np.histogram(
        log_ranks, bins=len(grid), range=(grid[0], grid[-1] + _DENSITY_GRID_STEP)
    )
    smoothed = gaussian_filter1d(
        counts.astype(float), bandwidth / _DENSITY_GRID_STEP, mode="constant"
    )
    density = smoothed / (len(log_ranks) * _DENSITY_GRID_STEP)
    return np.interp(at, grid + _DENSITY_GRID_STEP / 2, density)


def smooth_rank_weights(ranks: np.ndarray, target: SmoothRankTarget = SMOOTH_TARGET) -> np.ndarray:
    """Unnormalised draw weight of each pool word: g(t(x)) * t'(x) / f(x).

    g is the target density along the band coordinate t; t'(x) turns it into a density along x
    and f(x) divides out how many pool words sit there, so a word's chance is proportional to
    the target mass of its neighbourhood per word. Words below `minimum_rank` weigh as that rank.
    """
    x = np.log(np.maximum(ranks, target.minimum_rank).astype(float))
    knot_logs = np.log(np.array(target.knots, dtype=float))
    band_coordinate = PchipInterpolator(knot_logs, np.arange(len(knot_logs)))
    t = band_coordinate(x)
    target_density = target.floor + target.bump_height * np.exp(
        -0.5 * ((t - target.centre) / target.width) ** 2
    )
    pool_density = _pool_density(np.log(ranks.astype(float)), x, target.bandwidth)
    return target_density * band_coordinate.derivative()(x) / pool_density


def normalised_weights(weights: np.ndarray, available: np.ndarray) -> np.ndarray:
    """Probability per item, summing to 1 over the available items, proportional to `weights`."""
    masked = np.where(available, weights, 0.0)
    if masked.sum() <= 0:
        raise ValueError("no available item to draw")
    return masked / masked.sum()
