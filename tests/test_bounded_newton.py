"""Newton's method within bounds, on functions whose minimum is known."""

import numpy as np
import pytest

from leveler.learner.bounded_newton import MAXIMUM_PASSES, _step, minimize_bounded

FREE = np.full(2, -np.inf), np.full(2, np.inf)


def quadratic(point):
    """Minimum at (1, -2), with the two parameters coupled."""
    hessian = np.array([[2.0, 1.0], [1.0, 3.0]])
    away = point - [1.0, -2.0]
    return 0.5 * away @ hessian @ away, hessian @ away, hessian


def rosenbrock(point, steepness=100):
    """A curved valley, minimum at (1, 1); the Hessian is indefinite above the valley."""
    x, y = point
    across = y - x**2
    return (
        (1 - x) ** 2 + steepness * across**2,
        np.array([-2 * (1 - x) - 4 * steepness * x * across, 2 * steepness * across]),
        np.array(
            [
                [2 - 4 * steepness * (across - 2 * x**2), -4 * steepness * x],
                [-4 * steepness * x, 2 * steepness],
            ]
        ),
    )


def counted(evaluate):
    calls = []

    def counting(point):
        calls.append(point)
        return evaluate(point)

    return counting, calls


def test_a_quadratic_takes_one_step():
    evaluate, calls = counted(quadratic)
    np.testing.assert_allclose(minimize_bounded(evaluate, np.zeros(2), *FREE), [1, -2])
    assert len(calls) == 2


def test_a_parameter_is_held_at_its_bound_and_the_others_are_fitted_given_it():
    lower = np.array([-np.inf, 0.0])
    found = minimize_bounded(quadratic, np.array([5.0, 5.0]), lower, FREE[1])
    np.testing.assert_allclose(found, [0, 0], atol=1e-9)  # 2 (x - 1) + (0 + 2) = 0 at x = 0
    upper = np.array([0.5, np.inf])
    found = minimize_bounded(quadratic, np.zeros(2), FREE[0], upper)
    np.testing.assert_allclose(found, [0.5, -2 + 0.5 / 3])


def test_a_parameter_leaves_a_bound_it_starts_at_or_outside_of():
    lower = np.array([-3.0, -3.0])
    found = minimize_bounded(quadratic, np.array([-9.0, -3.0]), lower, FREE[1])
    np.testing.assert_allclose(found, [1, -2])


def test_an_indefinite_hessian_on_the_way_does_not_stop_the_search():
    start = np.array([0.0, 2.0])
    assert np.linalg.eigvalsh(rosenbrock(start)[2])[0] < 0
    np.testing.assert_allclose(minimize_bounded(rosenbrock, start, *FREE), [1, 1], atol=1e-5)


def saddle(steepness, flatness=1.0):
    """steepness * (x y + (x^4 + y^4) / 4 * flatness): a saddle at 0, minima at (1, -1) and
    (-1, 1) over sqrt(flatness)."""

    def evaluate(point):
        x, y = point
        return (
            steepness * (x * y + flatness * (x**4 + y**4) / 4),
            steepness * np.array([y + flatness * x**3, x + flatness * y**3]),
            steepness * np.array([[3 * flatness * x**2, 1], [1, 3 * flatness * y**2]]),
        )

    return evaluate


@pytest.mark.parametrize("steepness", [1e-3, 1.0, 1e6])
@pytest.mark.parametrize("beside", [0.0, 1e-9, 1e-4])
def test_a_saddle_is_left_quickly_whatever_the_scale(steepness, beside):
    """From the saddle itself, where the gradient is 0, and from just beside it."""
    evaluate, calls = counted(saddle(steepness))
    found = minimize_bounded(evaluate, np.array([beside, beside]), *FREE)
    np.testing.assert_allclose(np.sort(found), [-1, 1], atol=1e-3)
    assert len(calls) < 40


def test_a_saddle_on_a_bound_is_left_into_the_allowed_side():
    """x starts at its bound 0 with no gradient; the way down needs x up and y down together."""
    lower = np.array([0.0, -np.inf])
    found = minimize_bounded(saddle(1.0), np.zeros(2), lower, FREE[1])
    np.testing.assert_allclose(found, [1, -1], atol=1e-4)


def test_a_stationary_point_whose_only_way_down_is_out_of_bounds_is_the_end():
    found = minimize_bounded(saddle(1.0), np.zeros(2), np.zeros(2), FREE[1])
    np.testing.assert_array_equal(found, [0, 0])


def test_a_gentler_way_down_is_found_where_the_bounds_block_the_steepest():
    """2 x y - z^2 / 2 + (x^4 + y^4 + z^4) / 4 from 0 with x, y >= 0: curvature -2 along x up and y
    down, which the bounds block both ways, and -1 along z, which leads to minima at z = 1, -1."""
    coupling = np.array([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, -1.0]])

    def evaluate(point):
        return (
            0.5 * point @ coupling @ point + (point**4).sum() / 4,
            coupling @ point + point**3,
            coupling + np.diag(3 * point**2),
        )

    lower = np.array([0.0, 0.0, -np.inf])
    found = minimize_bounded(evaluate, np.zeros(3), lower, np.full(3, np.inf))
    np.testing.assert_allclose(np.abs(found), [0, 0, 1], atol=1e-4)
    assert evaluate(found)[0] == pytest.approx(-0.25)


def test_a_narrow_curved_valley_is_followed_without_trying_too_long_a_step_each_time():
    """Full steps overshoot the bend all the way along: a search that forgets after each step how
    far it could be trusted needs 140 evaluations, one that remembers 109."""
    evaluate, calls = counted(lambda point: rosenbrock(point, steepness=1e4))
    found = minimize_bounded(evaluate, np.array([-1.2, 1.44]), *FREE)
    np.testing.assert_allclose(found, [1, 1], atol=1e-4)
    assert len(calls) < 125


def test_rounding_errors_of_a_large_value_do_not_stop_the_search():
    """Near the optimum the decrease of a step is smaller than the rounding of a value of 1e9:
    here each value comes out a little higher than the one before."""
    values = []

    def rounded(point):
        value, gradient, hessian = quadratic(point)
        values.append(1e9 + value + 2e-7 * len(values))
        return values[-1], gradient, hessian

    found = minimize_bounded(rounded, np.array([1.0001, -2.0]), *FREE)
    assert values[1] > values[0]
    np.testing.assert_allclose(found, [1, -2], atol=1e-9)


def test_a_curvature_lost_in_rounding_does_not_promise_that_the_minimum_is_near():
    """Beside a curvature of 1e30 rounding leaves errors of about 1e14 in the others. Taken at its
    size, such an error would promise a decrease of 2e-12 from a slope of 20 and end the search;
    it is taken as 1. The Hessian is diagonal, so its curvatures reach the step as given here."""
    hessian = np.diag([1e30, 1e14])
    step, promised = _step(np.array([0.0, 20.0]), hessian, np.full(2, True), np.inf)
    np.testing.assert_allclose(step, [0, -20])
    assert promised == pytest.approx(200)


def test_no_step_raises_the_value():
    evaluate, calls = counted(rosenbrock)
    found = minimize_bounded(evaluate, np.array([-1.2, 1.0]), *FREE)
    assert rosenbrock(found)[0] <= min(rosenbrock(point)[0] for point in calls) + 1e-10


def test_a_search_that_finds_no_minimum_raises():
    def downhill(point):
        return point.sum(), np.ones(2), np.zeros((2, 2))

    with pytest.raises(RuntimeError, match=str(MAXIMUM_PASSES)):
        minimize_bounded(downhill, np.zeros(2), *FREE)
