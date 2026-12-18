"""Simulated learners and hand-made models for the learner tests (synthetic data only)."""

import numpy as np

from leveler.learner.class_model import ClassFit, prior_answer_probabilities
from leveler.learner.features import ContinuousScaler, FeatureEncoder, WordFeatureSource
from leveler.learner.model import LearnerModel
from leveler.learner.observations import (
    THREE_BUTTON_SCALE,
    FollowUp,
    MultipleChoice,
    Observation,
)
from leveler.learner.occasions import build_occasion_data
from leveler.text.lexicon.table import Entry, Lexicon

TAPS = ("new", "familiar", "know")
GRADES = ("miss", "match", "unrecognized", "recognized")


def make_source(size: int) -> WordFeatureSource:
    ranks = np.exp(np.linspace(np.log(5), np.log(60000), size))
    entries = [Entry(f"w{i}", "", int(r), "test", {}, {}) for i, r in enumerate(ranks)]
    facts = {
        f"w{i}": {
            "origin_kind": "loan" if i % 2 else "native",
            "pos": "N",
            "level": "L",
            "sem": "t",
        }
        for i in range(size)
    }
    return WordFeatureSource(Lexicon(entries), facts)


def observation(
    index: int, word: str, tap: str, real: bool, grade=None, check=None, scale=THREE_BUTTON_SCALE
):
    """`check`: an old multiple-choice record, for tests of reading old logs. `scale`: the
    buttons `tap` and `grade` were given on."""
    path = "self_test" if grade else "multiple_choice" if check else "none"
    return Observation(
        id=f"o{index}",
        time="2026-01-01T00:00:00+00:00",
        source="simulation",
        kind="vocabulary_answer",
        word=word,
        part_of_speech=None,
        is_real_word=real,
        answer_scale=scale,
        answer=tap,
        response_ms=None,
        purpose="general",
        selection=None,
        follow_up=FollowUp(path, 0.3, True, check, grade),
        screen_times=None,
    )


def old_choice(version: int, right: bool) -> MultipleChoice:
    """A multiple-choice record as early logs hold it (nothing asks one any more)."""
    options = tuple("abcde"[: 4 if version == 1 else 5])
    return MultipleChoice(version, options, "a", "a" if right else "b", right)


def ordered_draw(generator, m, loading, thresholds) -> int:
    """Draw 0, 1 or 2 from P(>= k) = sigmoid(loading m - threshold_k)."""
    above = 1 / (1 + np.exp(-(loading * m - np.asarray(thresholds))))
    return int(generator.choice(3, p=[1 - above[0], above[0] - above[1], above[1]]))


def parametric_model(source, intercept: float, slope: float) -> LearnerModel:
    """A learner model with chosen parameters instead of a fit (no answers behind it).

    theta = P(known class) = sigmoid(intercept + slope * ln rank) for every word; the class
    "learning" is empty and only the known class gives a matched Know response.
    It cannot be bootstrapped.
    """
    encoder = FeatureEncoder(with_facts=False).fit([])
    scaler = ContinuousScaler().fit(np.zeros((1, 1)))  # mean 0, scale 1: coefficient as given
    fit = ClassFit(
        strength=1.0,
        encoder=encoder,
        scaler=scaler,
        coefficients=np.array([slope]),
        thresholds=np.array([-intercept - 30.0, -intercept]),
        tap_given_class=np.array([[0.9, 0.05, 0.05], [0.3, 0.4, 0.3], [0.0, 0.0, 1.0]]),
        grade_given_class=np.array(
            [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.5, 0.5], [0.0, 1.0, 0.0, 1.0]]
        ),
        four_button_tap_given_class=prior_answer_probabilities().four_button_tap,
        second_tap_given_class=prior_answer_probabilities().second_tap,
        posterior_by_lemma={},
        log_likelihood=float("nan"),
        iterations=0,
        converged=True,
        seconds=0.0,
    )
    return LearnerModel(fit, source, build_occasion_data([], source))
