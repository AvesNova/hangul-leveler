"""The vocabulary curve: P(know | rank) = sigmoid(a * (theta - ln rank)).

  theta  ln of the rank where P = 0.5 (exp(theta) = "the 50% rank")
  a      slope: how fast P falls per unit of ln rank. With a = 1.5, P goes
         from 0.8 to 0.2 over a factor of exp(2 ln 4 / 1.5) = 6.3 in rank.

Fitting is MAP (maximum a posteriori) with weak Gaussian priors on theta and
ln a, so it gives a sensible answer from the very first response. The search
is Fisher scoring (Newton with the expected Hessian, which is always negative
definite) in (theta, ln a) with step halving. The posterior is approximated
by a Gaussian at the mode (Laplace) whose covariance is the inverse of the
Fisher information there.

Overclaiming: a learner who says "know" to a fraction `floor` of pseudowords
(false alarms) presumably does the same for real words they do not know, so
  P(says know | rank) = floor + (1 - floor) * curve(rank).
Fitting that, with `floor` fixed at the observed false-alarm rate, gives the
adjusted curve. (Subtracting the floor from a curve fitted without it is
biased: a plain logistic cannot follow a floor, so its slope is wrong.)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import cache

PRIOR_THETA = (math.log(3000), 2.0)  # mean, sd: 95% between ~60 and ~150k
PRIOR_LOG_A = (math.log(1.5), 0.75)  # slope between ~0.35 and ~6.5
TOP_N = 30000  # "known words among the top 30k ranks"

Matrix = tuple[tuple[float, float], tuple[float, float]]


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _softplus(z: float) -> float:  # ln(1 + e^z) without overflow
    return z + math.log1p(math.exp(-z)) if z > 0 else math.log1p(math.exp(z))


@dataclass(frozen=True)
class Fit:
    theta: float
    a: float
    cov: Matrix  # covariance of (theta, ln a)
    n: int  # number of observations

    def p(self, rank: float) -> float:
        return sigmoid(self.a * (self.theta - math.log(rank)))

    def rank_at(self, p: float) -> float:
        """The rank where the curve equals p."""
        return math.exp(self.theta - logit(p) / self.a)

    @property
    def rank50(self) -> float:
        return math.exp(self.theta)

    def to_json(self) -> dict:
        return {"theta": self.theta, "a": self.a, "cov": [list(r) for r in self.cov], "n": self.n}

    @classmethod
    def from_json(cls, d: dict) -> Fit:
        (c00, c01), (c10, c11) = d["cov"]
        return cls(d["theta"], d["a"], ((c00, c01), (c10, c11)), d["n"])


def _claim_p(z: float, floor: float) -> tuple[float, float]:
    """P(says know) and its derivative with respect to z."""
    s = sigmoid(z)
    return floor + (1 - floor) * s, (1 - floor) * s * (1 - s)


LOG_FLOOR = -1e4  # clamp per observation: finite even if z overflows to inf


def _log_post(obs, theta: float, b: float, floor: float) -> float:
    """Log posterior. Both terms are computed without forming 1 - p, which
    rounds to 0 once sigmoid(z) rounds to 1 (z > ~37) and made log(0) fail:
      y = 1: log(floor + (1 - floor) * s)
      y = 0: log(1 - p) = log((1 - floor)(1 - s)) = log1p(-s) + log(1 - floor),
             with log1p(-s) = log(1 - sigmoid(z)) = -softplus(z) exactly.
    Each term is clamped at LOG_FLOOR."""
    a = math.exp(b)
    log_keep = math.log1p(-floor)
    ll = 0.0
    for x, y in obs:
        z = a * (theta - x)
        if y:
            if floor == 0:
                term = z - _softplus(z)  # log sigmoid(z)
            else:
                term = math.log(max(_claim_p(z, floor)[0], 1e-300))
        else:
            term = -_softplus(z) + log_keep
        ll += max(term, LOG_FLOOR)
    (m0, s0), (m1, s1) = PRIOR_THETA, PRIOR_LOG_A
    return ll - 0.5 * ((theta - m0) / s0) ** 2 - 0.5 * ((b - m1) / s1) ** 2


def _score_and_information(obs, theta: float, b: float, floor: float):
    """Gradient of the log posterior and the Fisher information (the expected
    negative Hessian, prior included) in (theta, ln a)."""
    a = math.exp(b)
    (m0, s0), (m1, s1) = PRIOR_THETA, PRIOR_LOG_A
    g0, g1 = -(theta - m0) / s0**2, -(b - m1) / s1**2
    h00, h01, h11 = 1 / s0**2, 0.0, 1 / s1**2
    for x, y in obs:
        z = a * (theta - x)  # dz/dtheta = a, dz/d(ln a) = z
        p, dp = _claim_p(z, floor)
        v = max(p * (1 - p), 1e-12)
        r, w = (y - p) * dp / v, dp * dp / v
        g0 += r * a
        g1 += r * z
        h00 += w * a * a
        h01 += w * a * z
        h11 += w * z * z
    return (g0, g1), (h00, h01, h11)


def fit(
    observations: list[tuple[float, bool]], floor: float = 0.0, start: Fit | None = None
) -> Fit:
    """MAP fit to (rank, said-know) pairs.

    `floor` is a false-alarm rate: the learner is assumed to say "know" to
    a fraction `floor` of the words they do not know, so P(says know) =
    floor + (1 - floor) * curve. With floor = 0 this is plain logistic
    regression; with floor = the pseudoword false-alarm rate the fitted
    curve is the overclaiming-adjusted estimate of what is really known."""
    obs = [(math.log(r), 1.0 if k else 0.0) for r, k in observations]
    floor = min(floor, 0.9)  # at 1 the answers say nothing about the curve
    theta, b = (start.theta, math.log(start.a)) if start else (PRIOR_THETA[0], PRIOR_LOG_A[0])
    current = _log_post(obs, theta, b, floor)
    for _ in range(100):
        (g0, g1), (h00, h01, h11) = _score_and_information(obs, theta, b, floor)
        det = h00 * h11 - h01 * h01
        d0, d1 = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        step = 1.0
        while step > 1e-4:  # halve the step until the posterior improves
            new = _log_post(obs, theta + step * d0, b + step * d1, floor)
            if new >= current:
                break
            step /= 2
        else:
            break
        theta, b = theta + step * d0, b + step * d1
        gain, current = new - current, new
        if abs(step * d0) + abs(step * d1) < 1e-7 or gain < 1e-10:
            break
    _, (h00, h01, h11) = _score_and_information(obs, theta, b, floor)
    det = h00 * h11 - h01 * h01
    cov = ((h11 / det, -h01 / det), (-h01 / det, h00 / det))
    return Fit(theta, math.exp(b), cov, len(obs))


# --- summaries ---------------------------------------------------------------


@cache
def _rank_bins(n_max: int) -> tuple[tuple[int, float], ...]:
    """(count, mean ln rank) for bins covering ranks 1..n_max, ~2% wide.
    Summing P over 30,000 ranks for every posterior draw is slow in pure
    Python; over ~400 bins it is fast and accurate to well under 0.1%."""
    out, lo = [], 1
    while lo <= n_max:
        hi = min(max(lo + 1, int(lo * 1.02)), n_max + 1)  # [lo, hi)
        out.append((hi - lo, (math.log(lo) + math.log(hi - 1)) / 2))
        lo = hi
    return tuple(out)


def known_count(theta: float, a: float, n_max: int = TOP_N) -> float:
    """Expected number of known words among ranks 1..n_max (sum of P)."""
    return sum(n * sigmoid(a * (theta - x)) for n, x in _rank_bins(n_max))


def _draws(f: Fit, n: int, seed: int):
    """Samples of (theta, a) from the Laplace posterior."""
    rng = random.Random(seed)
    (c00, c01), (_, c11) = f.cov
    l00 = math.sqrt(max(c00, 0.0))
    l10 = c01 / l00 if l00 else 0.0
    l11 = math.sqrt(max(c11 - l10 * l10, 0.0))
    b = math.log(f.a)
    for _ in range(n):
        u, v = rng.gauss(0, 1), rng.gauss(0, 1)
        yield f.theta + l00 * u, math.exp(b + l10 * u + l11 * v)


def _quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(int(q * len(xs)), len(xs) - 1)]


def summary(f: Fit, draws: int = 400, seed: int = 0) -> dict:
    """Headline numbers with 90% intervals from the Laplace posterior. For an
    adjusted fit the interval ignores the uncertainty in the floor itself."""
    known = [known_count(t, a) for t, a in _draws(f, draws, seed)]
    r50 = [math.exp(t) for t, _ in _draws(f, draws, seed)]
    return {
        "rank50": f.rank50,
        "rank50_90": [_quantile(r50, 0.05), _quantile(r50, 0.95)],
        "known": known_count(f.theta, f.a),
        "known_90": [_quantile(known, 0.05), _quantile(known, 0.95)],
    }
