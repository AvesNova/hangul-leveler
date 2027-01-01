"""The static strength model's objective and optimum, its ordered reading readout, its warm start
and its book offsets."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import Bounds, minimize
from scipy.special import log_softmax, logsumexp, softmax

from leveler.learner import strength_models
from leveler.learner.event_replay import (
    EMISSION_INDEX,
    EMISSIONS,
    FOUR_BUTTON_FIRST_GROUP,
    GROUPS,
    READING_GROUP,
    second_tap_group,
)
from leveler.learner.observations import FOUR_BUTTON_ANSWERS, SECOND_TAPS, THREE_BUTTON_ANSWERS
from leveler.learner.ordered_readout import (
    READING_OUTCOMES,
    ordered_log_probabilities,
    ordered_probabilities,
)
from leveler.learner.reading_counts import ReadingCounts
from leveler.learner.repeat_curve import REGULARIZATION, RepeatCurve
from leveler.learner.strength_likelihood import SLOPE_INDEX
from leveler.learner.strength_models import Evidence, StrengthModel

THRESHOLDS = (-0.5, 0.7)  # planted c_low, c_high on the reading scale
as_first_meetings = Evidence.first_meetings  # counts without text order: every outcome at k = u = 0


def evidence(seed: int = 0, words: int = 40, book_shift: float = 0.0, scale: float = 1.0):
    """Random lexical features and (words, 3 slots, emissions) counts: quiz-like noise in slot 0
    and three-way reading outcomes in two books, drawn from an ordered readout of the feature
    with `THRESHOLDS`. Book 2 is easier to read by `book_shift` on the reading scale."""
    generator = np.random.default_rng(seed)
    lexical = np.column_stack((np.ones(words), generator.normal(size=words)))
    counts = np.zeros((words, 3, len(EMISSIONS)))
    counts[:, 0] = generator.poisson(0.3, size=(words, len(EMISSIONS)))
    reading = [EMISSION_INDEX[READING_GROUP, outcome] for outcome in READING_OUTCOMES]
    for slot, shift in ((1, 0.0), (2, book_shift)):
        scale_position = lexical[:, 1] + shift
        probabilities = ordered_probabilities(
            scale_position - THRESHOLDS[1], THRESHOLDS[1] - THRESHOLDS[0]
        )
        trials = generator.poisson(4 * scale, size=words)
        for word in range(words):
            counts[word, slot, reading] += generator.multinomial(trials[word], probabilities[word])
    return lexical, counts


PLANTED_CURVE = RepeatCurve(shift=1.0, lasting=0.5, decay=-0.4)


def no_quiz(words: int) -> np.ndarray:
    return np.zeros((words, len(EMISSIONS)))


def no_reading(words: int, slots: int = 2) -> ReadingCounts:
    return ReadingCounts.of(words, slots, [], [])


def repeat_evidence(words: int = 600, seed: int = 0, curve: RepeatCurve = PLANTED_CURVE):
    """Words with a planted strength s (the feature plus unit noise), each read in one book a
    few times in a row: the i-th reading has repeat count k = i, and lasting count u = the meetings
    passed before the first of them (any number, whatever the strength) and among them. Every
    outcome is drawn from the ordered readout with `THRESHOLDS`, slope 1 and `curve`, at its own
    k and u."""
    generator = np.random.default_rng(seed)
    lexical = np.column_stack((np.ones(words), generator.normal(size=words)))
    strength = lexical[:, 1] + generator.normal(size=words)
    cells, outcomes = [], []
    for word in range(words):
        passed = int(generator.exponential(1) ** 2 * 5)
        for repeat in range(1 + generator.poisson(3)):
            log_repeats = np.log1p(repeat)
            scale = (1 + repeat) ** curve.decay * strength[word]
            credit = curve.shift * log_repeats + curve.lasting * np.log1p(passed)
            no_tap_logit = credit + scale - THRESHOLDS[1]
            probabilities = ordered_probabilities(no_tap_logit, THRESHOLDS[1] - THRESHOLDS[0])
            outcome = generator.choice(3, p=probabilities)
            cells.append((word, 1, repeat, passed))
            outcomes.append(np.eye(3)[outcome])
            passed += READING_OUTCOMES[outcome] == "no_tap"
    return lexical, Evidence(no_quiz(words), ReadingCounts.of(words, 2, cells, outcomes))


def quiz_and_repeat_evidence(words: int = 40) -> tuple[np.ndarray, Evidence]:
    """Answers in every quiz group, and outcomes of every kind at several counts."""
    lexical, repeats = repeat_evidence(words=words)
    _, counts = evidence(words=words)
    return lexical, Evidence(as_first_meetings(counts).quiz, repeats.reading)


def search_of_fit(monkeypatch, lexical, evidence):
    """What the fit hands to its search: the objective, the starting point and the bounds."""
    captured = []

    def capture(*arguments):
        captured.extend(arguments)
        raise StopIteration

    with monkeypatch.context() as patch:
        patch.setattr(strength_models, "minimize_bounded", capture)
        with pytest.raises(StopIteration):
            StrengthModel.fit(lexical, evidence, points=9)
    return captured


def parameters_of(model: StrengthModel) -> np.ndarray:
    books = tuple(map(str, range(len(model.offsets))))
    return model.parameters(books, books, len(model.coefficients))


def model_at(parameters: np.ndarray, like: StrengthModel) -> StrengthModel:
    """A model with these parameters, in the layout of `StrengthModel.parameters`."""
    ends = np.cumsum([len(like.coefficients), len(EMISSIONS), len(SLOPE_INDEX), len(like.offsets)])
    coefficients, intercepts, fitted_slopes, offsets, curve = np.split(parameters, ends)
    slopes = np.zeros(len(EMISSIONS))
    slopes[SLOPE_INDEX] = fitted_slopes
    return replace(
        like,
        coefficients=coefficients[:, None],
        intercepts=intercepts,
        slopes=slopes,
        offsets=offsets,
        repeat_curve=RepeatCurve(*curve),
    )


EVIDENCE_OF_EACH_KIND = {
    "first meetings in two books": lambda: (
        (made := evidence())[0],
        as_first_meetings(made[1]),
    ),
    "quiz answers and repeats": quiz_and_repeat_evidence,
    "reading only": lambda: repeat_evidence(words=40),
    "quiz answers only": lambda: (
        (made := quiz_and_repeat_evidence())[0],
        Evidence(made[1].quiz, no_reading(len(made[1].quiz))),
    ),
}


@pytest.fixture(params=EVIDENCE_OF_EACH_KIND)
def some_evidence(request):
    return EVIDENCE_OF_EACH_KIND[request.param]()


def test_objective_derivatives_match_finite_differences(monkeypatch, some_evidence):
    objective, initial, *_ = search_of_fit(monkeypatch, *some_evidence)
    point = initial + np.random.default_rng(1).normal(0, 0.3, initial.size)
    _, gradient, hessian = objective(point)
    steps = 1e-5 * np.eye(len(point))
    around = [(objective(point + step), objective(point - step)) for step in steps]
    by_value = [(above[0] - below[0]) / 2e-5 for above, below in around]
    by_gradient = [(above[1] - below[1]) / 2e-5 for above, below in around]
    np.testing.assert_allclose(gradient, by_value, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(hessian, by_gradient, rtol=1e-6, atol=1e-6)


def log_likelihood_by_hand(model: StrengthModel, lexical, seen: Evidence) -> np.ndarray:
    """(words, nodes): log prior weight plus log-likelihood, one answer and outcome at a time."""
    scores = np.tile(model.log_weights, (len(lexical), 1))
    strengths = lexical @ model.coefficients + model.nodes
    for word, strength in enumerate(strengths):
        for group, values in GROUPS.items():
            if group != READING_GROUP:
                rows = [EMISSION_INDEX[group, value] for value in values]
                logits = model.intercepts[rows, None] + model.slopes[rows, None] * strength
                scores[word] += seen.quiz[word, rows] @ log_softmax(logits, axis=0)
        reading = seen.reading
        for cell in np.flatnonzero(reading.word == word):
            slot, repeats, passed = (
                int(counts[cell]) for counts in (reading.slot, reading.repeats, reading.passed)
            )
            no_tap_logit = (
                model.intercepts[strength_models.READ_NO_TAP]
                + (model.offsets[slot - 1] if slot else 0.0)
                + model.repeat_curve.shift * np.log1p(repeats)
                + model.repeat_curve.lasting * np.log1p(passed)
                + model.slopes[strength_models.READ_NO_TAP]
                * (1 + repeats) ** model.repeat_curve.decay
                * strength
            )
            outcomes = ordered_log_probabilities(no_tap_logit, model.check_width)
            scores[word] += outcomes @ reading.outcomes[cell]
    return scores


def test_the_objective_and_the_posterior_are_those_of_the_described_likelihood(
    monkeypatch, some_evidence
):
    """At any parameters the fit's objective is the likelihood of the module docstring plus the
    penalty, and the forecasts are averaged over that likelihood's posterior."""
    lexical, seen = some_evidence
    objective, initial, *_ = search_of_fit(monkeypatch, lexical, seen)
    point = initial + np.random.default_rng(1).normal(0, 0.3, initial.size)
    model = model_at(point, like=StrengthModel.fit(lexical, seen, points=9))
    scores = log_likelihood_by_hand(model, lexical, seen)
    expected = 0.5 * REGULARIZATION * (point @ point) - logsumexp(scores, axis=1).sum()
    assert objective(point)[0] == pytest.approx(expected, rel=1e-12)
    posterior = model.reading_terms(lexical, seen).posterior
    np.testing.assert_allclose(posterior, softmax(scores, axis=1), rtol=1e-10)


def test_the_fit_ends_at_the_optimum(monkeypatch, some_evidence):
    """A search of another kind, run until it can get no further, ends at the same parameters."""
    lexical, seen = some_evidence
    objective, initial, lower, upper = search_of_fit(monkeypatch, lexical, seen)
    reference = minimize(
        lambda parameters: objective(parameters)[:2],
        initial,
        jac=True,
        bounds=Bounds(lower, upper),
        method="L-BFGS-B",
        options={"ftol": 0, "gtol": 1e-8, "maxiter": 10_000, "maxfun": 10_000, "maxcor": 50},
    )
    fitted = parameters_of(StrengthModel.fit(lexical, seen, points=9))
    # the penalty's curvature, 2, and the decrease the search may leave, 1e-10, allow 1e-5
    np.testing.assert_allclose(fitted, reference.x, atol=1e-5)
    assert objective(fitted)[0] <= reference.fun + 1e-9


def test_a_warm_start_reaches_the_same_fit():
    """A fit started from an earlier fit on part of the evidence (books moved to their new
    slots, a new book at 0) ends where a fit from scratch does."""
    lexical, counts = evidence(words=80)
    earlier = StrengthModel.fit(
        lexical, as_first_meetings(counts[:, :2]), points=9
    )  # only book "a" so far
    cold = StrengthModel.fit(lexical, as_first_meetings(counts), points=9)
    start = earlier.parameters(("a", "b"), ("a",), lexical.shape[1])
    assert start[-5:-3].tolist() == [earlier.offsets[0], 0.0]  # then the three of the curve
    warm = StrengthModel.fit(lexical, as_first_meetings(counts), points=9, initial=start)
    rows = len(lexical)
    warm_forecast, cold_forecast = (
        model.predict(
            lexical,
            as_first_meetings(counts),
            np.zeros(rows, int),
            np.zeros(rows),
            np.full(rows, 2),
        )
        for model in (warm, cold)
    )
    np.testing.assert_allclose(warm_forecast, cold_forecast, atol=1e-6)


def evaluations_of_fit(monkeypatch, *arguments, **keywords) -> tuple[StrengthModel, int]:
    """A fit and how often it evaluated the objective."""
    search, evaluated = strength_models.minimize_bounded, []

    def counting(objective, *rest):
        return search(lambda point: evaluated.append(1) or objective(point), *rest)

    with monkeypatch.context() as patch:
        patch.setattr(strength_models, "minimize_bounded", counting)
        return StrengthModel.fit(*arguments, **keywords), len(evaluated)


def test_a_warm_start_saves_evaluations_and_one_of_another_length_is_not_used(monkeypatch):
    lexical, counts = evidence(words=200)
    seen = as_first_meetings(counts)
    fitted, cold = evaluations_of_fit(monkeypatch, lexical, seen, points=9)
    start = parameters_of(fitted)
    _, warm = evaluations_of_fit(monkeypatch, lexical, seen, points=9, initial=start)
    assert warm == 1 < cold  # it starts at the optimum
    for other in (start[:-1], np.r_[start, 0.0]):  # as if fitted with another number of books
        refitted, evaluations = evaluations_of_fit(
            monkeypatch, lexical, seen, points=9, initial=other
        )
        assert evaluations == cold
        np.testing.assert_array_equal(parameters_of(refitted), start)


# Spelled out, not read from SLOPE_BOUNDS: a bound missing there has to fail here. Whether each
# option may only get likelier (True) or less likely (False) with strength.
RISES_WITH_STRENGTH = {
    (READING_GROUP, "no_tap"): True,
    ("first", "know"): True,
    ("first", "new"): False,
    ("after_know", "match"): True,
    (FOUR_BUTTON_FIRST_GROUP, "unknown"): False,
    (FOUR_BUTTON_FIRST_GROUP, "guess"): True,
    (FOUR_BUTTON_FIRST_GROUP, "known"): True,
    (second_tap_group("guess"), "known"): True,
    (second_tap_group("known"), "known"): True,
}


@pytest.mark.parametrize("bounded", RISES_WITH_STRENGTH, ids="-".join)
def test_a_slope_planted_against_its_bound_ends_at_the_bound(bounded):
    """Words with a strength that reading and another quiz group agree on, and the answers of one
    bounded option running the other way: its slope is 0, where a free one would have crossed."""
    words = 300
    lexical = np.column_stack((np.ones(words), np.linspace(-2, 2, words)))
    strong = lexical[:, 1] > 0
    group, option = bounded
    counts = np.zeros((words, 2, len(EMISSIONS)))

    def answer(rows, given):
        counts[rows, int(given[0] == READING_GROUP), EMISSION_INDEX[given]] += 3

    # what says which words are strong: two agreeing groups other than the one under test
    for clear, weak_value, strong_value in (
        (READING_GROUP, "tap", "no_tap"),
        ("first", "new", "know"),
        (FOUR_BUTTON_FIRST_GROUP, "unknown", "known"),
    ):
        if clear != group:
            answer(~strong, (clear, weak_value))
            answer(strong, (clear, strong_value))
    rises = RISES_WITH_STRENGTH[bounded]
    reference = {
        READING_GROUP: "tap",
        "first": "familiar",
        "after_know": "miss",
        FOUR_BUTTON_FIRST_GROUP: "familiar",
    }.get(group, "unknown")
    answer(~strong if rises else strong, bounded)
    answer(strong if rises else ~strong, (group, reference))
    model = StrengthModel.fit(lexical, as_first_meetings(counts), points=9)
    assert model.slopes[EMISSION_INDEX[bounded]] == 0
    clear_slopes = np.abs(model.slopes).max()
    assert clear_slopes > 0.5 and abs(model.coefficients[1, 0]) > 0.5  # the strength is there


def new_reader_evidence(seed: int, outcomes: int) -> tuple[np.ndarray, Evidence]:
    """The first reading outcomes of a learner with no quiz answers, one word each, mostly no
    taps: with so little evidence the slope and the coefficients near 0 are a saddle."""
    generator = np.random.default_rng(seed)
    features = generator.normal(size=(outcomes, 5))
    lexical = np.column_stack((np.ones(outcomes), features))
    drawn = generator.choice(3, size=outcomes, p=(0.2, 0.05, 0.75))
    cells = [(word, 1, 0, 0) for word in range(outcomes)]
    reading = ReadingCounts.of(outcomes, 2, cells, np.eye(3)[drawn])
    return lexical, Evidence(no_quiz(outcomes), reading)


def test_a_new_reader_is_fitted_after_every_outcome(monkeypatch):
    """Each fit starts from the one before, often at or beside a saddle: none may fail or take
    long, and each ends where no parameter that may move has a way down."""
    for seed in range(10):
        start = None
        for outcomes in range(1, 41):
            lexical, seen = new_reader_evidence(seed, 40)
            lexical, seen = (
                lexical[:outcomes],
                Evidence(seen.quiz[:outcomes], seen.reading.of_words(range(outcomes))),
            )
            model, evaluations = evaluations_of_fit(
                monkeypatch, lexical, seen, points=9, initial=start
            )
            assert evaluations <= 60
            start = parameters_of(model)
            objective, _, lower, upper = search_of_fit(monkeypatch, lexical, seen)
            _, gradient, hessian = objective(start)
            held = ((start <= lower) & (gradient > 1e-4)) | ((start >= upper) & (gradient < -1e-4))
            assert np.abs(gradient[~held]).max() < 1e-4
            assert np.linalg.eigvalsh(hessian[np.ix_(~held, ~held)])[0] > -1e-4


def test_book_offsets_recover_a_difference_in_tap_rate():
    """Same words, same strengths: the book read with fewer taps gets the larger no-tap offset,
    by about the planted log-odds difference, and its forecasts have fewer taps."""
    lexical, counts = evidence(words=300, book_shift=1.0, scale=1.0)
    model = StrengthModel.fit(lexical, as_first_meetings(counts), points=9)
    assert model.offsets[1] - model.offsets[0] == pytest.approx(1.0, abs=0.35)
    rows = len(lexical)
    forecast = [
        model.predict(
            lexical,
            as_first_meetings(counts),
            np.zeros(rows, int),
            np.zeros(rows),
            np.full(rows, s),
        )
        for s in (1, 2)
    ]
    assert forecast[1].mean() > forecast[0].mean()


def test_a_single_slot_has_no_offsets():
    lexical, counts = evidence()
    model = StrengthModel.fit(
        lexical, as_first_meetings(counts.sum(axis=1, keepdims=True)), points=9
    )
    assert model.offsets.size == 0


def test_reading_in_a_book_the_model_does_not_know_is_refused():
    """A model fitted on two books has no offset for a third."""
    lexical, counts = evidence()
    model = StrengthModel.fit(lexical, as_first_meetings(counts), points=9)
    third_book = np.concatenate((counts, counts[:, 2:]), axis=1)
    with pytest.raises(ValueError, match="reading outcomes in book slot 3 of 2"):
        model.reading_outcomes(lexical, as_first_meetings(third_book), np.zeros(len(lexical)))


def test_the_fitted_reading_readout_is_ordered_and_its_outcomes_sum_to_one():
    lexical, counts = evidence(words=400)
    model = StrengthModel.fit(lexical, as_first_meetings(counts), points=9)
    low, high = model.reading_thresholds
    assert low < high
    assert model.check_width == pytest.approx(high - low)
    # the planted thresholds are 1.2 apart on a scale the fit may stretch: the width is clear
    assert model.check_width > 0.3
    unmet, slot = np.zeros(len(lexical)), np.full(len(lexical), 1)
    outcomes = model.reading_outcomes(lexical, as_first_meetings(counts), unmet, slot)
    np.testing.assert_allclose(outcomes.sum(axis=1), 1.0)
    assert (outcomes > 0).all()
    # the yes/no reading forecast is the no-tap column: the gloss stays closed
    no_tap = model.predict(
        lexical, as_first_meetings(counts), np.zeros(len(lexical), int), unmet, slot
    )
    np.testing.assert_allclose(no_tap, outcomes[:, 2])
    # the fit reproduces the share of each outcome in the evidence
    reading = [EMISSION_INDEX[READING_GROUP, outcome] for outcome in READING_OUTCOMES]
    observed = counts[:, 1:, reading].sum(axis=(0, 1))
    np.testing.assert_allclose(outcomes.mean(axis=0), observed / observed.sum(), atol=0.04)


def test_a_check_is_evidence_between_a_tap_and_no_tap():
    """Three words alike but for one more reading outcome: the one tapped is forecast to be
    read with a closed gloss least often, the one not tapped most often, the checked one
    between them; and the same order holds for not being looked up."""
    lexical, counts = evidence(words=400)
    model = StrengthModel.fit(lexical, as_first_meetings(counts), points=9)
    word = np.tile(lexical[:1], (3, 1))
    seen = np.zeros((3, 3, len(EMISSIONS)))
    for row, outcome in enumerate(READING_OUTCOMES):
        seen[row, 1, EMISSION_INDEX[READING_GROUP, outcome]] = 1
    tap, check, no_tap = model.reading_outcomes(
        word, as_first_meetings(seen), np.zeros(3), np.full(3, 1)
    )
    assert tap[2] < check[2] < no_tap[2]  # P(no tap) next time
    assert tap[0] > check[0] > no_tap[0]  # P(tap) next time
    means = (model.reading_terms(word, as_first_meetings(seen)).posterior * model.nodes).sum(axis=1)
    assert means[0] < means[1] < means[2]  # the posterior mean of the strength itself


FOUR_BUTTON_GROUPS = (FOUR_BUTTON_FIRST_GROUP, *map(second_tap_group, FOUR_BUTTON_ANSWERS))
FOUR_BUTTON_EMISSIONS = [
    EMISSION_INDEX[group, value] for group in FOUR_BUTTON_GROUPS for value in GROUPS[group]
]


def softmax_draw(generator, logits) -> int:
    probabilities = np.exp(logits - np.max(logits))
    return int(generator.choice(len(logits), p=probabilities / probabilities.sum()))


def both_scales_evidence(words: int = 1200, seed: int = 0):
    """Words with a planted strength (the feature plus unit noise). Every word has reading
    outcomes; half the words one answer on three buttons, the other half one on four with a
    second tap: each a softmax readout of the strength."""
    generator = np.random.default_rng(seed)
    lexical, counts = evidence(seed, words)
    counts[:, 0] = 0
    strength = lexical[:, 1] + generator.normal(size=words)
    for word, s in enumerate(strength):
        if word % 2:
            tap = THREE_BUTTON_ANSWERS[softmax_draw(generator, np.array([1.5 * s, 0.0, -1.5 * s]))]
            counts[word, 0, EMISSION_INDEX["first", tap]] += 1
            if tap == "know":
                match = generator.random() < 1 / (1 + np.exp(-(1.5 * s + 1)))
                counts[word, 0, EMISSION_INDEX["after_know", ("miss", "match")[int(match)]]] += 1
        else:
            logits = np.array([-1.5 * s, 0.0, 0.5 * s, 1.5 * s - 0.5])
            tap = FOUR_BUTTON_ANSWERS[softmax_draw(generator, logits)]
            counts[word, 0, EMISSION_INDEX[FOUR_BUTTON_FIRST_GROUP, tap]] += 1
            known = generator.random() < 1 / (1 + np.exp(-1.5 * s))
            counts[word, 0, EMISSION_INDEX[second_tap_group(tap), SECOND_TAPS[int(known)]]] += 1
    return lexical, counts


def test_without_four_button_answers_their_parameters_stay_at_zero():
    """A scale nobody has answered on has no likelihood term: its intercepts and slopes start at
    the ridge penalty's optimum, zero, and stay there, and its groups read out as uniform."""
    lexical, counts = evidence(words=200)
    counts[:, :, FOUR_BUTTON_EMISSIONS] = 0
    model = StrengthModel.fit(lexical, as_first_meetings(counts), points=9)
    assert (model.intercepts[FOUR_BUTTON_EMISSIONS] == 0).all()
    assert (model.slopes[FOUR_BUTTON_EMISSIONS] == 0).all()
    assert abs(model.slopes[EMISSION_INDEX[READING_GROUP, "no_tap"]]) > 0.1  # the rest is fitted


def test_four_button_answers_are_read_on_the_shared_strength():
    """Four-button taps get their own slopes, and a word answered only on four buttons moves
    the chance known, which is the chance of the top one of the four buttons."""
    lexical, counts = both_scales_evidence()
    model = StrengthModel.fit(lexical, as_first_meetings(counts), points=9)
    first = {
        tap: model.slopes[EMISSION_INDEX[FOUR_BUTTON_FIRST_GROUP, tap]]
        for tap in FOUR_BUTTON_ANSWERS
    }
    assert first["unknown"] < -0.3 and first["familiar"] == 0 and first["known"] > 0.3
    assert first["guess"] >= 0
    assert model.slopes[EMISSION_INDEX[second_tap_group("known"), "known"]] > 0.3

    def seen(*emissions):
        """The evidence of one word answered once: these emissions and nothing else."""
        word = np.zeros((1, counts.shape[1], len(EMISSIONS)))
        for emission in emissions:
            word[0, 0, EMISSION_INDEX[emission]] = 1
        return word

    def recall(*emissions):
        return float(model.quiz_readout(lexical[:1], as_first_meetings(seen(*emissions))).recall[0])

    def no_tap(*emissions):
        return float(
            model.predict(
                lexical[:1],
                as_first_meetings(seen(*emissions)),
                np.zeros(1, int),
                np.zeros(1),
                np.ones(1, int),
            )[0]
        )

    # by hand: the average over the word's posterior of that button's softmax probability
    evidence = as_first_meetings(seen((FOUR_BUTTON_FIRST_GROUP, "unknown")))
    strengths = lexical[:1] @ model.coefficients + model.nodes
    scores = {
        tap: np.exp(
            model.intercepts[EMISSION_INDEX[FOUR_BUTTON_FIRST_GROUP, tap]]
            + model.slopes[EMISSION_INDEX[FOUR_BUTTON_FIRST_GROUP, tap]] * strengths
        )
        for tap in FOUR_BUTTON_ANSWERS
    }
    shares = {tap: score / sum(scores.values()) for tap, score in scores.items()}
    posterior = np.exp(model.log_weights) * shares["unknown"]
    posterior /= posterior.sum()
    readout = model.quiz_readout(lexical[:1], evidence)
    assert readout.recall[0] == pytest.approx(float((posterior * shares["known"]).sum()))
    spread = float((posterior * (shares["known"] - readout.recall[0]) ** 2).sum())
    assert readout.recall_variance[0] == pytest.approx(spread)

    pressed_known = (FOUR_BUTTON_FIRST_GROUP, "known")
    assert recall((FOUR_BUTTON_FIRST_GROUP, "unknown")) < recall() < recall(pressed_known)
    assert recall(pressed_known) < recall(pressed_known, ("second_after_known", "known"))
    assert recall(pressed_known, ("second_after_known", "unknown")) < recall(pressed_known)
    assert no_tap((FOUR_BUTTON_FIRST_GROUP, "unknown")) < no_tap() < no_tap(pressed_known)


def test_at_a_first_meeting_the_reading_readout_is_the_static_one():
    """At k = 0 and u = 0 no term of the curve enters: the forecast and the likelihood of a reading
    outcome are those of the scale -c_high + offset + slope * s alone."""
    lexical, evidence_with_repeats = repeat_evidence(words=300)
    model = StrengthModel.fit(lexical, evidence_with_repeats, points=9)
    no_curve = RepeatCurve(shift=0.0, lasting=0.0, decay=0.0)
    assert model.repeat_curve != no_curve
    flat = replace(model, repeat_curve=no_curve)
    word = lexical[:5]
    unseen = Evidence(no_quiz(5), no_reading(5))
    slot, unmet = np.ones(5, int), np.zeros(5)
    np.testing.assert_allclose(
        model.reading_outcomes(word, unseen, unmet, slot),
        flat.reading_outcomes(word, unseen, unmet, slot),
    )
    # one tap at k = 0 and u = 0: the posterior is the prior times the static readout's P(tap)
    tap = ReadingCounts.of(5, 2, [(row, 1, 0, 0) for row in range(5)], [(1, 0, 0)] * 5)
    tapped = Evidence(unseen.quiz, tap)
    terms = model.reading_terms(word, tapped, slot)
    strengths = word @ model.coefficients + model.nodes[None, :]
    static_logit = model.intercepts[strength_models.READ_NO_TAP] + model.offsets[0]
    log_tap = ordered_log_probabilities(
        static_logit + model.slopes[strength_models.READ_NO_TAP] * strengths, model.check_width
    )[..., 0]
    expected = np.exp(model.log_weights + log_tap)
    np.testing.assert_allclose(terms.posterior, expected / expected.sum(axis=1, keepdims=True))


def test_the_fit_recovers_planted_repeat_terms():
    """Outcomes drawn at their own counts from a planted shift, lasting credit and decay: the
    joint fit finds all three, and the reading thresholds and slope with them."""
    lexical, evidence_with_repeats = repeat_evidence(words=1500, seed=4)
    model = StrengthModel.fit(lexical, evidence_with_repeats, points=9)
    slope = model.slopes[strength_models.READ_NO_TAP] * model.coefficients[1, 0]
    assert slope == pytest.approx(1.0, abs=0.25)
    assert model.repeat_curve.shift == pytest.approx(PLANTED_CURVE.shift, abs=0.25)
    assert model.repeat_curve.lasting == pytest.approx(PLANTED_CURVE.lasting, abs=0.15)
    assert model.repeat_curve.decay == pytest.approx(PLANTED_CURVE.decay, abs=0.25)
    assert model.reading_thresholds[1] - model.offsets[0] == pytest.approx(THRESHOLDS[1], abs=0.3)


def test_a_lasting_credit_that_is_not_there_is_not_found():
    """The same counts u, but outcomes that do not depend on them."""
    planted = replace(PLANTED_CURVE, lasting=0.0)
    lexical, seen = repeat_evidence(words=1500, seed=4, curve=planted)
    model = StrengthModel.fit(lexical, seen, points=9)
    assert model.repeat_curve.lasting == pytest.approx(0.0, abs=0.1)


def test_untapped_repeats_say_less_than_untapped_first_meetings():
    """Ten readings without a tap move a word's strength posterior up. They move it less where a
    no-tap is likely whatever the strength: when they are repeats (k = 1 to 10), when the word was
    passed before (u = 0 to 9), and least when both."""
    lexical, seen = repeat_evidence(words=600, seed=2)
    model = StrengthModel.fit(lexical, seen, points=9)
    word = np.tile(lexical[:1], (5, 1))
    cells = [
        *((1, 1, 0, 0) for _ in range(10)),  # ten first meetings
        *((2, 1, 0, passed) for passed in range(10)),
        *((3, 1, repeat, 0) for repeat in range(1, 11)),
        *((4, 1, repeat, repeat - 1) for repeat in range(1, 11)),
    ]
    reading = ReadingCounts.of(5, 2, cells, [(0, 0, 1)] * len(cells))
    terms = model.reading_terms(word, Evidence(no_quiz(5), reading))
    nothing, first, passed, repeats, both = (terms.posterior * model.nodes).sum(axis=1)
    assert nothing < both < repeats < first
    assert both < passed < first


def test_a_reading_forecast_without_the_lasting_count_fails():
    lexical, seen = repeat_evidence(words=40)
    model = StrengthModel.fit(lexical, seen, points=9)
    with pytest.raises(TypeError, match="passed"):
        model.reading_outcomes(lexical, seen)
    with pytest.raises(TypeError, match="passed"):
        model.predict(lexical, seen, np.zeros(len(lexical), int))
    with pytest.raises(ValueError, match="40 rows need as many repeat counts and lasting counts"):
        model.reading_outcomes(lexical, seen, np.zeros(39))


def test_each_meeting_passed_raises_the_forecast_and_an_unbounded_count_has_no_cap():
    lexical, seen = repeat_evidence(words=300)
    model = StrengthModel.fit(lexical, seen, points=9)
    word = np.tile(lexical[:1], (4, 1))
    forecast = model.reading_outcomes(
        word, Evidence(no_quiz(4), no_reading(4)), np.array([0, 1, 30, 300])
    )
    assert (np.diff(forecast[:, 2]) > 0).all()
