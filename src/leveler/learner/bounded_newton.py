"""Newton's method for a smooth function of few parameters, some of them bounded on one side.

Each step is taken over the free parameters: those not held at a bound that the gradient pushes them
against. Along each eigenvector of their Hessian, with eigenvalue c, it is

    -(slope of the function along it) / (|c| + damping)

and the point reached is clipped to the bounds. Where the Hessian is positive definite and the
damping 0 this is the plain Newton step, which converges quadratically. Along a direction of
negative curvature a Newton step would climb to the saddle; with |c| it goes down instead, about as
far as the curvature holds (Nocedal and Wright, Numerical Optimization, 3.4; Dauphin et al. 2014).
A step is no longer than a trusted length: the damping is the one that keeps it there, 0 if none is
needed. The length is kept from step to step, shortened when a step fails to lower the value and
lengthened when one succeeds at it (a trust region, chapter 4 of the same book), so the search needs
to know neither the scale of the function nor that of a nearly flat direction.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

# parameters -> (value, gradient, Hessian)
Evaluation = tuple[float, np.ndarray, np.ndarray]

# The search ends where the undamped step promises to lower the value by less than this. For a
# negative log posterior that is a distance to the optimum of sqrt(2e-10), about 1.4e-5, posterior
# standard deviations.
SMALLEST_DECREASE = 1e-10
# the share of the decrease promised by the gradient that a step must reach to be taken
SUFFICIENT_SHARE = 1e-4
# How far the value may rise, relative to its size, and still count as unchanged: near the optimum
# of a large value the decrease left is below the rounding of the value.
ROUNDING = 1e-14
# A curvature this small beside the largest is rounding error, which says nothing about how far
# away the minimum is: the curvature is taken as 1 there.
ROUNDED_CURVATURE = 1e-14
# A gradient this small against a bound may be 0 at the stationary point nearby, where the
# parameter is then free to leave the bound.
WEAK_HOLD = 1e-4
# the trusted length after a step that failed, and after one that succeeded, in lengths of the step
SHORTEN = 0.25
LENGTHEN = 2.0
# a pass tries one step, or leaves one saddle
MAXIMUM_PASSES = 300


def minimize_bounded(
    evaluate: Callable[[np.ndarray], Evaluation],
    initial: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """A local minimum of `evaluate` within the bounds, searched from `initial` (clipped to them).
    Raises RuntimeError when none is found within `MAXIMUM_PASSES`."""
    point = np.clip(initial, lower, upper)
    value, gradient, hessian = evaluate(point)
    trusted = np.inf
    for _ in range(MAXIMUM_PASSES):
        held = ((point <= lower) & (gradient > 0)) | ((point >= upper) & (gradient < 0))
        # A parameter at its optimum whatever the others are is left exactly where it is.
        coupled = np.count_nonzero(hessian, axis=1) > 1
        settled = (gradient == 0) & ~coupled & (hessian.diagonal() > 0)
        step, promised = _step(gradient, hessian, ~held & ~settled, trusted)
        if promised < SMALLEST_DECREASE:
            free = ~settled & (~held | (np.abs(gradient) < WEAK_HOLD))
            beyond = _beyond_saddle(evaluate, point, value, hessian, free, lower, upper)
            if beyond is None:
                return point
            point, (value, gradient, hessian) = beyond
            trusted = np.inf
            continue
        length = np.linalg.norm(step)
        trial = np.clip(point + step, lower, upper)
        trial_value, trial_gradient, trial_hessian = evaluate(trial)
        allowed = SUFFICIENT_SHARE * (gradient @ (trial - point)) + ROUNDING * abs(value)
        if trial_value <= value + allowed and (trial != point).any():
            point, value, gradient, hessian = trial, trial_value, trial_gradient, trial_hessian
            trusted = max(trusted, LENGTHEN * length)
        else:
            trusted = SHORTEN * length
    raise RuntimeError(f"no minimum found in {MAXIMUM_PASSES} passes of the search")


def _step(
    gradient: np.ndarray, hessian: np.ndarray, free: np.ndarray, trusted: float
) -> tuple[np.ndarray, float]:
    """The step of the module docstring over the `free` parameters, 0 for the others, and the
    decrease that the undamped step, whatever its length, promises."""
    step = np.zeros(len(gradient))
    if not free.any():
        return step, 0.0
    curvatures, directions = eigh(hessian[np.ix_(free, free)])
    sizes = np.abs(curvatures)
    sizes[sizes <= ROUNDED_CURVATURE * sizes.max()] = 1.0
    slopes = directions.T @ gradient[free]
    promised = 0.5 * (slopes**2 / sizes).sum()

    def too_long(damping: float) -> float:
        return np.linalg.norm(slopes / (sizes + damping)) - trusted

    damping = 0.0
    if too_long(0.0) > 0:  # at the upper end the step is at most half as long as trusted
        damping = brentq(too_long, 0.0, 2 * np.linalg.norm(slopes) / trusted, rtol=1e-3)
    step[free] = -directions @ (slopes / (sizes + damping))
    return step, promised


def _beyond_saddle(
    evaluate: Callable[[np.ndarray], Evaluation],
    point: np.ndarray,
    value: float,
    hessian: np.ndarray,
    free: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, Evaluation] | None:
    """A lower point beside a stationary `point` and its evaluation. At a saddle the gradient does
    not show the way down: both ways along each eigenvector of negative curvature are tried, the
    most negative first, each from as far as would lower a quadratic function by 1/2 to ever
    nearer. None where none of these, clipped to the bounds, is lower; a way down that only a
    combination of the eigenvectors has is not seen."""
    if not free.any():
        return None
    curvatures, eigenvectors = eigh(hessian[np.ix_(free, free)])
    for number in np.flatnonzero(curvatures < 0):  # eigh sorts them, lowest first
        direction = np.zeros(len(point))
        direction[free] = eigenvectors[:, number]
        promised = 0.5
        while promised > SMALLEST_DECREASE:
            length = np.sqrt(2 * promised / -curvatures[number])
            tried = [np.clip(point + way * length * direction, lower, upper) for way in (1, -1)]
            found = min(((trial, evaluate(trial)) for trial in tried), key=lambda pair: pair[1][0])
            if found[1][0] < value - SMALLEST_DECREASE - ROUNDING * abs(value):
                return found
            promised /= 10
    return None
