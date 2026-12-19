"""The static strength model's objective, its ordered reading readout, its warm start and its
book offsets."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime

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
    OBSERVED_READING_OUTCOMES,
    READING_OUTCOMES,
    ordered_log_probabilities,
    ordered_probabilities,
)
from leveler.learner.repeat_curve import REPEAT_COUNT_CAP, RepeatCurve
from leveler.learner.strength_models import Evidence, StrengthModel

THRESHOLDS = (-0.5, 0.7)  # planted c_low, c_high on the reading scale
OBSERVED = len(OBSERVED_READING_OUTCOMES)  # tap, check, no tap, opened (kind unknown)
as_first_meetings = Evidence.first_meetings  # counts without text order: every outcome at k = 0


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


PLANTED_CURVE = RepeatCurve(shift=1.0, decay=-0.4)


def repeat_evidence(words: int = 600, seed: int = 0, curve: RepeatCurve = PLANTED_CURVE):
    """Words with a planted strength s (the feature plus unit noise), each read in one book a
    few times in a row: the i-th reading has repeat count k = i. Every outcome is drawn from the
    ordered readout with `THRESHOLDS`, slope 1 and `curve`, at its own k."""
    generator = np.random.default_rng(seed)
    lexical = np.column_stack((np.ones(words), generator.normal(size=words)))
    strength = lexical[:, 1] + generator.normal(size=words)
    reading = np.zeros((words, 2, REPEAT_COUNT_CAP + 1, OBSERVED))
    for word in range(words):
        for repeat in range(1 + generator.poisson(3)):
            log_repeats = np.log1p(repeat)
            scale = (1 + repeat) ** curve.decay * strength[word]
            no_tap_logit = curve.shift * log_repeats + scale - THRESHOLDS[1]
            probabilities = ordered_probabilities(no_tap_logit, THRESHOLDS[1] - THRESHOLDS[0])
            reading[word, 1, repeat, generator.choice(3, p=probabilities)] += 1
    return lexical, Evidence(np.zeros((words, len(EMISSIONS))), reading)


def captured_objective(monkeypatch, lexical, evidence):
    """The fit's objective and starting point, without running the search."""
    captured = {}

    def capture(objective, initial, **_):
        captured["objective"], captured["initial"] = objective, initial
        raise StopIteration

    monkeypatch.setattr(strength_models, "minimize", capture)
    with pytest.raises(StopIteration):
        StrengthModel.fit(lexical, evidence, points=9)
    return captured["objective"], captured["initial"]


@pytest.mark.parametrize("with_repeats", [False, True])
def test_objective_gradient_matches_finite_differences(monkeypatch, with_repeats):
    if with_repeats:
        lexical, both = repeat_evidence(words=40)
        _, counts = evidence(words=40)
        quiz = counts[:, 0].copy()
        quiz[:, [EMISSION_INDEX[READING_GROUP, outcome] for outcome in READING_OUTCOMES]] = 0
        reading = both.reading.copy()
        reading[::2, ..., 3] = reading[::2, ..., :2].sum(axis=-1)  # openings of unknown kind
        reading[::2, ..., :2] = 0
        both = Evidence(quiz, reading)
    else:
        lexical, counts = evidence()
        both = as_first_meetings(counts)
    objective, initial = captured_objective(monkeypatch, lexical, both)
    point = initial + np.random.default_rng(1).normal(0, 0.3, initial.size)
    _, gradient = objective(point)
    numeric = approx_fprime(point, lambda parameters: objective(parameters)[0], 1e-6)
    np.testing.assert_allclose(gradient, numeric, rtol=1e-4, atol=1e-4)


def test_a_warm_start_reaches_the_same_fit():
    """A fit started from an earlier fit on part of the evidence (books moved to their new
    slots, a new book at 0) ends where a fit from scratch does."""
    lexical, counts = evidence(words=80)
    earlier = StrengthModel.fit(
        lexical, as_first_meetings(counts[:, :2]), points=9
    )  # only book "a" so far
    cold = StrengthModel.fit(lexical, as_first_meetings(counts), points=9)
    start = earlier.parameters(("a", "b"), ("a",), lexical.shape[1])
    assert start[-4:-2].tolist() == [earlier.offsets[0], 0.0]  # then shift and decay
    warm = StrengthModel.fit(lexical, as_first_meetings(counts), points=9, initial=start)
    rows = len(lexical)
    warm_forecast, cold_forecast = (
        model.predict(lexical, as_first_meetings(counts), np.zeros(rows, int), np.full(rows, 2))
        for model in (warm, cold)
    )
    np.testing.assert_allclose(warm_forecast, cold_forecast, atol=2e-3)


def test_book_offsets_recover_a_difference_in_tap_rate():
    """Same words, same strengths: the book read with fewer taps gets the larger no-tap offset,
    by about the planted log-odds difference, and its forecasts have fewer taps."""
    lexical, counts = evidence(words=300, book_shift=1.0, scale=1.0)
    model = StrengthModel.fit(lexical, as_first_meetings(counts), points=9)
    assert model.offsets[1] - model.offsets[0] == pytest.approx(1.0, abs=0.35)
    rows = len(lexical)
    forecast = [
        model.predict(lexical, as_first_meetings(counts), np.zeros(rows, int), np.full(rows, s))
        for s in (1, 2)
    ]
    assert forecast[1].mean() > forecast[0].mean()


def test_a_single_slot_has_no_offsets():
    lexical, counts = evidence()
    model = StrengthModel.fit(
        lexical, as_first_meetings(counts.sum(axis=1, keepdims=True)), points=9
    )
    assert model.offsets.size == 0


def test_the_fitted_reading_readout_is_ordered_and_its_outcomes_sum_to_one():
    lexical, counts = evidence(words=400)
    model = StrengthModel.fit(lexical, as_first_meetings(counts), points=9)
    low, high = model.reading_thresholds
    assert low < high
    assert model.check_width == pytest.approx(high - low)
    # the planted thresholds are 1.2 apart on a scale the fit may stretch: the width is clear
    assert model.check_width > 0.3
    outcomes = model.reading_outcomes(lexical, as_first_meetings(counts), np.full(len(lexical), 1))
    np.testing.assert_allclose(outcomes.sum(axis=1), 1.0)
    assert (outcomes > 0).all()
    # the yes/no reading forecast is the no-tap column: the gloss stays closed
    no_tap = model.predict(
        lexical, as_first_meetings(counts), np.zeros(len(lexical), int), np.full(len(lexical), 1)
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
    tap, check, no_tap = model.reading_outcomes(word, as_first_meetings(seen), np.full(3, 1))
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
    the recall readout, which stays the three-button one (Know then Match)."""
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
                lexical[:1], as_first_meetings(seen(*emissions)), np.zeros(1, int), np.ones(1, int)
            )[0]
        )

    pressed_known = (FOUR_BUTTON_FIRST_GROUP, "known")
    assert recall((FOUR_BUTTON_FIRST_GROUP, "unknown")) < recall() < recall(pressed_known)
    assert recall(pressed_known) < recall(pressed_known, ("second_after_known", "known"))
    assert recall(pressed_known, ("second_after_known", "unknown")) < recall(pressed_known)
    assert no_tap((FOUR_BUTTON_FIRST_GROUP, "unknown")) < no_tap() < no_tap(pressed_known)


def test_at_a_first_meeting_the_reading_readout_is_the_static_one():
    """At k = 0 neither shift nor decay enters: the forecast and the likelihood of a reading
    outcome are those of the scale -c_high + offset + slope * s alone."""
    lexical, evidence_with_repeats = repeat_evidence(words=300)
    model = StrengthModel.fit(lexical, evidence_with_repeats, points=9)
    assert model.repeat_curve != RepeatCurve()
    flat = StrengthModel(**{**model.__dict__, "repeat_curve": RepeatCurve()})
    word = lexical[:5]
    unseen = Evidence(
        np.zeros((5, len(EMISSIONS))), np.zeros((5, 2, REPEAT_COUNT_CAP + 1, OBSERVED))
    )
    slot = np.ones(5, int)
    np.testing.assert_allclose(
        model.reading_outcomes(word, unseen, slot), flat.reading_outcomes(word, unseen, slot)
    )
    # one tap at k = 0: the posterior is the prior times the static readout's P(tap)
    tapped = Evidence(unseen.quiz, unseen.reading.copy())
    tapped.reading[:, 1, 0, 0] = 1
    terms = model.reading_terms(word, tapped, slot)
    strengths = word @ model.coefficients + model.nodes[None, :]
    static_logit = model.intercepts[strength_models.READ_NO_TAP] + model.offsets[0]
    log_tap = ordered_log_probabilities(
        static_logit + model.slopes[strength_models.READ_NO_TAP] * strengths, model.check_width
    )[..., 0]
    expected = np.exp(model.log_weights + log_tap)
    np.testing.assert_allclose(terms.posterior, expected / expected.sum(axis=1, keepdims=True))


def test_the_fit_recovers_planted_repeat_terms():
    """Outcomes drawn at their own repeat counts from a planted shift and decay: the joint fit
    finds both, and the reading thresholds and slope with them."""
    lexical, evidence_with_repeats = repeat_evidence(words=1500, seed=4)
    model = StrengthModel.fit(lexical, evidence_with_repeats, points=9)
    slope = model.slopes[strength_models.READ_NO_TAP] * model.coefficients[1, 0]
    assert slope == pytest.approx(1.0, abs=0.25)
    assert model.repeat_curve.shift == pytest.approx(PLANTED_CURVE.shift, abs=0.25)
    assert model.repeat_curve.decay == pytest.approx(PLANTED_CURVE.decay, abs=0.25)
    assert model.reading_thresholds[1] - model.offsets[0] == pytest.approx(THRESHOLDS[1], abs=0.3)


def test_untapped_repeats_say_less_than_untapped_first_meetings():
    """Ten readings without a tap move a word's strength posterior up; when they are repeats
    (k = 1 to 10, where a no-tap is likely whatever the strength) they move it less than ten
    first meetings (k = 0) do."""
    lexical, evidence_with_repeats = repeat_evidence(words=600, seed=2)
    model = StrengthModel.fit(lexical, evidence_with_repeats, points=9)
    word = np.tile(lexical[:1], (3, 1))
    reading = np.zeros((3, 2, REPEAT_COUNT_CAP + 1, OBSERVED))
    reading[1, 1, 0, 2] = 10  # ten no-taps as first meetings
    reading[2, 1, 1:11, 2] = 1  # ten no-taps at k = 1, ..., 10
    seen = Evidence(np.zeros((3, len(EMISSIONS))), reading)
    means = (model.reading_terms(word, seen).posterior * model.nodes).sum(axis=1)
    assert means[0] < means[2] < means[1]


def check_reader_evidence(words: int, seed: int, unknown_kind_as_taps: bool):
    """A reader met each word a few times (first meetings, one book), outcomes drawn from the
    ordered readout with `THRESHOLDS`. For a random half of the words the openings (taps and
    checks) were stored without their kind: as openings of unknown kind, or, when
    `unknown_kind_as_taps`, as taps (the old storage)."""
    generator = np.random.default_rng(seed)
    lexical = np.column_stack((np.ones(words), generator.normal(size=words)))
    strength = lexical[:, 1] + generator.normal(size=words)
    probabilities = ordered_probabilities(strength - THRESHOLDS[1], THRESHOLDS[1] - THRESHOLDS[0])
    reading = np.zeros((words, 2, REPEAT_COUNT_CAP + 1, OBSERVED))
    for word in range(words):
        reading[word, 1, 0, :3] = generator.multinomial(
            1 + generator.poisson(3), probabilities[word]
        )
    unrecorded = generator.random(words) < 0.5
    openings = reading[unrecorded, 1, 0, :2].sum(axis=-1)
    reading[unrecorded, 1, 0, :2] = 0
    reading[unrecorded, 1, 0, 0 if unknown_kind_as_taps else 3] = openings
    return lexical, Evidence(np.zeros((words, len(EMISSIONS))), reading)


def test_an_unknown_kind_opening_is_a_tap_or_a_check():
    """Its likelihood is P(tap) + P(check) = 1 - P(no tap) at the same scale and width."""
    model = StrengthModel.fit(
        *check_reader_evidence(words=200, seed=1, unknown_kind_as_taps=False), points=9
    )
    lexical = np.array([[1.0, 0.3]])
    reading = np.zeros((1, 2, REPEAT_COUNT_CAP + 1, OBSERVED))
    likelihoods = []
    for outcome in range(OBSERVED):
        reading[:] = 0
        reading[0, 1, 2, outcome] = 1  # one outcome at k = 2 in book 1
        strengths = model._strengths(lexical)
        cells = strength_models._ReadingCells.of(reading)
        scores = model._log_scores(
            np.zeros((1, len(EMISSIONS))),
            model._quiz_log_emissions(strengths),
            cells,
            model._cell_readout(strengths, cells),
        )
        likelihoods.append(np.exp(scores - model.log_weights)[0])
    tap, check, no_tap, opened = likelihoods
    np.testing.assert_allclose(opened, tap + check, rtol=1e-10)
    np.testing.assert_allclose(opened, 1 - no_tap, rtol=1e-10)


def test_openings_of_unknown_kind_keep_the_check_rate_that_taps_would_bias_down():
    """A reader checks at a planted rate, and half the words' openings were stored without their
    kind. Read as openings of unknown kind, the fit recovers the planted check width; read as
    taps (as the old storage did), it finds checks rarer than they were."""
    planted_width = THRESHOLDS[1] - THRESHOLDS[0]
    as_unknown = StrengthModel.fit(
        *check_reader_evidence(words=1500, seed=5, unknown_kind_as_taps=False), points=9
    )
    as_taps = StrengthModel.fit(
        *check_reader_evidence(words=1500, seed=5, unknown_kind_as_taps=True), points=9
    )
    assert as_unknown.check_width == pytest.approx(planted_width, abs=0.15)
    assert as_taps.check_width < planted_width - 0.3
