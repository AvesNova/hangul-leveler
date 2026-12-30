"""The learner model: three classes (unknown, learning, known), fitted by EM.

Each real word is in one class. Class probabilities are an ordered logit on beta . x_w:
P(class >= 1) = sigmoid(eta - c_1), P(class >= 2) = sigmoid(eta - c_2), c_1 < c_2. Given the class,
the first tap and each of the two reveal questions have their own probabilities. The reveal
question is chosen by the first tap. Made-up words are fixed in the class "unknown". Weak
Dirichlet / Beta pseudo-counts fix which class is which (ordering) and keep rare cells off zero;
beta has an L2 penalty fitted by a penalised ordered-logit M-step on soft class labels.

Answers given on four buttons (observations.py) are read next to those on three: given the
class, the four-way first tap has its own probabilities, and so has the second tap (unknown or
known) after each first tap. The two scales share only the classes; no category of one is tied
to a category of the other. theta, the quantity everything else uses, stays the three-button
readout P(Know then Match): the answers that pin it down are on that scale.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from leveler.learner.channel_predictions import ChannelProbabilities
from leveler.learner.features import ContinuousScaler, FeatureEncoder, WordFeatures
from leveler.learner.occasions import (
    FOUR_BUTTON_TAPS,
    KNOW_TAP,
    MATCH_GRADE,
    NO_GRADE,
    NOT_A_WORD,
    OccasionData,
)

CLASS_NAMES = ("unknown", "learning", "known")
UNKNOWN_CLASS, LEARNING_CLASS, KNOWN_CLASS = range(3)
# Pseudo-counts per class, ordered towards claimed knowledge.
TAP_PRIOR = np.array([[4.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 1.0, 4.0]])
# Row probabilities are normalized within each pair: (Miss, Match), (New, Recognized).
GRADE_PRIOR = np.array([[4.0, 1.0, 4.0, 1.0], [2.0, 2.0, 2.0, 2.0], [1.0, 4.0, 1.0, 4.0]])
# Four buttons, in the same style. The first tap: (classes, unknown / familiar / guess / known).
FOUR_BUTTON_TAP_PRIOR = np.array([[4.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [1.0, 1.0, 1.0, 4.0]])
# The second tap: (classes, first tap it follows, unknown / known), normalized within each pair.
SECOND_TAP_PRIOR = np.repeat(
    np.array([[4.0, 1.0], [2.0, 2.0], [1.0, 4.0]])[:, None, :], len(FOUR_BUTTON_TAPS), axis=1
)


@dataclass(frozen=True)
class AnswerProbabilities:
    """P(answer | class) of every tap of both scales. Each has the classes on its first axis.

    tap              (3, 3) three-button first tap
    grade            (3, 4) three-button reveal questions, pairs normalized separately
    four_button_tap  (3, 4) four-button first tap
    second_tap       (3, 4, 2) four-button second tap after each first tap
    """

    tap: np.ndarray
    grade: np.ndarray
    four_button_tap: np.ndarray
    second_tap: np.ndarray

    @classmethod
    def from_counts(
        cls,
        tap: np.ndarray,
        grade: np.ndarray,
        four_button_tap: np.ndarray,
        second_tap: np.ndarray,
    ) -> AnswerProbabilities:
        """Each count table normalized over the answers of one question."""
        return cls(
            tap / tap.sum(axis=1, keepdims=True),
            _normalize_grades(grade),
            four_button_tap / four_button_tap.sum(axis=1, keepdims=True),
            second_tap / second_tap.sum(axis=2, keepdims=True),
        )


def prior_answer_probabilities() -> AnswerProbabilities:
    """The answer probabilities the pseudo-counts alone give: where EM starts, and what a scale
    without answers keeps."""
    return AnswerProbabilities.from_counts(
        TAP_PRIOR, GRADE_PRIOR, FOUR_BUTTON_TAP_PRIOR, SECOND_TAP_PRIOR
    )


@dataclass(frozen=True)
class Readout:
    """Per word: the chance that the word is recalled when shown alone, and that chance's
    variance over what the evidence leaves open about the word. The class model's is theta = P(Know
    then Match on a self-test); the strength model's the chance known on the four buttons
    (strength_models.py)."""

    recall: np.ndarray
    recall_variance: np.ndarray


@dataclass
class ClassFit:
    """A fitted three-class model."""

    strength: float
    encoder: FeatureEncoder
    scaler: ContinuousScaler
    coefficients: np.ndarray
    thresholds: np.ndarray  # c_1 < c_2
    tap_given_class: np.ndarray  # (3 classes, 3 answers)
    grade_given_class: np.ndarray  # (3 classes, 4 grades), pairs normalized separately
    four_button_tap_given_class: np.ndarray  # (3 classes, 4 answers)
    second_tap_given_class: np.ndarray  # (3 classes, 4 first taps, unknown / known)
    posterior_by_lemma: dict[str, np.ndarray]  # P(class | the word's fitted occasions)
    log_likelihood: float
    iterations: int
    converged: bool
    seconds: float

    def class_prior(self, features: Sequence[WordFeatures]) -> np.ndarray:
        """P(class) from the features alone, shape (words, 3)."""
        eta = self.scaler.transform(self.encoder.transform(features)) @ self.coefficients
        return class_probabilities(eta, self.thresholds)

    def class_weights(
        self, lemmas: Sequence[str | None], features: Sequence[WordFeatures]
    ) -> np.ndarray:
        """Posterior class weights of lemmas in the fit data, the prior otherwise."""
        weights = self.class_prior(features)
        for row, lemma in enumerate(lemmas):
            if lemma in self.posterior_by_lemma:
                weights[row] = self.posterior_by_lemma[lemma]
        return weights

    @property
    def answer_probabilities(self) -> AnswerProbabilities:
        return AnswerProbabilities(
            self.tap_given_class,
            self.grade_given_class,
            self.four_button_tap_given_class,
            self.second_tap_given_class,
        )

    def readout(self, lemmas: Sequence[str | None], features: Sequence[WordFeatures]) -> Readout:
        weights = self.class_weights(lemmas, features)
        knew = self.tap_given_class[:, KNOW_TAP] * self.grade_given_class[:, MATCH_GRADE]
        mean = weights @ knew
        variance = weights @ knew**2 - mean**2
        return Readout(mean, np.maximum(variance, 0.0))

    def predict_occasions(self, data: OccasionData, use_posterior: bool) -> ChannelProbabilities:
        """Probabilities of every reading of every occasion on its own scale: from the word's
        posterior given its own answers (`use_posterior`) or from its features alone (a word the
        model never saw)."""
        lemmas = [None if w == NOT_A_WORD else data.lemmas[w] for w in data.word_index]
        real = data.word_index != NOT_A_WORD
        weights = np.zeros((data.occasion_count, 3))
        weights[~real, UNKNOWN_CLASS] = 1.0
        if real.any():
            features = [data.word_features[w] for w in data.word_index[real]]
            real_lemmas = [lemmas[i] for i in np.flatnonzero(real)]
            weights[real] = (
                self.class_weights(real_lemmas, features)
                if use_posterior
                else self.class_prior(features)
            )
        three, four = data.three_button, data.four_button
        count = data.occasion_count
        first_tap, self_grade = np.full((count, 3), np.nan), np.full((count, 4), np.nan)
        four_button_tap, second_tap = np.full((count, 4), np.nan), np.full((count, 2), np.nan)
        # The first tap is available when the quiz asks what comes after the reveal.
        first_tap[three] = weights[three] @ self.tap_given_class
        grade_weights = weights[three] * self.tap_given_class[:, data.first_tap[three]].T
        grade_weights /= grade_weights.sum(axis=1, keepdims=True)
        self_grade[three] = grade_weights @ self.grade_given_class
        four_button_tap[four] = weights[four] @ self.four_button_tap_given_class
        pressed = data.first_tap[four]
        second_weights = weights[four] * self.four_button_tap_given_class[:, pressed].T
        second_weights /= second_weights.sum(axis=1, keepdims=True)
        second_tap[four] = np.einsum(
            "oc,cot->ot", second_weights, self.second_tap_given_class[:, pressed, :]
        )
        return ChannelProbabilities(first_tap, self_grade, four_button_tap, second_tap)


def class_probabilities(eta: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Ordered-logit class probabilities, shape (len(eta), 3)."""
    a, b = expit(eta - thresholds[0]), expit(eta - thresholds[1])
    return np.stack([1 - a, a - b, b], axis=1)


def _ordered_penalised_loss(vector, features, soft_labels, strength):
    """Negative weighted log-likelihood of the ordered logit plus the L2 penalty, and gradient."""
    count = features.shape[1]
    beta, c_1, raw = vector[:count], vector[count], vector[count + 1]
    c_2 = c_1 + np.logaddexp(0.0, raw)
    eta = features @ beta
    a, b = expit(eta - c_1), expit(eta - c_2)
    da, db = a * (1 - a), b * (1 - b)
    probability = np.maximum(np.stack([1 - a, a - b, b], axis=1), 1e-12)
    loss = -(soft_labels * np.log(probability)).sum() + beta @ beta / (2 * strength)
    wrt_eta = np.stack([-da, da - db, db], axis=1) / probability
    wrt_c1 = np.stack([da, -da, np.zeros_like(da)], axis=1) / probability
    wrt_c2 = np.stack([np.zeros_like(da), db, -db], axis=1) / probability
    gradient_beta = -features.T @ (soft_labels * wrt_eta).sum(axis=1) + beta / strength
    gradient_c1 = -(soft_labels * (wrt_c1 + wrt_c2)).sum()
    gradient_raw = -(soft_labels * wrt_c2).sum() * expit(raw)
    return loss, np.concatenate([gradient_beta, [gradient_c1, gradient_raw]])


def fit_class_model(
    data: OccasionData,
    strength: float,
    start: ClassFit | None = None,
    tolerance: float = 1e-7,
    max_iterations: int = 500,
) -> ClassFit:
    """Fit by EM. With `start`, its encoder and scaler are reused (for bootstrap refits)."""
    started = time.perf_counter()
    if start is None:
        encoder = FeatureEncoder(True).fit(data.word_features)
        scaler = ContinuousScaler().fit(encoder.transform(data.word_features))
    else:
        encoder, scaler = start.encoder, start.scaler
    features = scaler.transform(encoder.transform(data.word_features))
    real = data.word_index != NOT_A_WORD
    word_count = len(data.lemmas)

    answers = prior_answer_probabilities()
    vector = np.concatenate([np.zeros(features.shape[1]), [-0.5, 0.0]])

    previous = -np.inf
    converged = False
    iterations = 0
    for step in range(max_iterations):
        iterations = step + 1
        beta, c_1, raw = vector[:-2], vector[-2], vector[-1]
        thresholds = np.array([c_1, c_1 + np.logaddexp(0.0, raw)])
        prior = class_probabilities(features @ beta, thresholds)
        log_emission = _occasion_log_emission(data, answers)  # (O, 3)
        word_log = np.zeros((word_count, 3))
        np.add.at(word_log, data.word_index[real], log_emission[real])
        joint = np.log(np.maximum(prior, 1e-300)) + word_log
        evidence = np.logaddexp.reduce(joint, axis=1)
        posterior = np.exp(joint - evidence[:, None])
        log_likelihood = float(evidence.sum() + log_emission[~real, UNKNOWN_CLASS].sum())
        if abs(log_likelihood - previous) < tolerance:
            converged = True
            break
        previous = log_likelihood

        weights = np.zeros((data.occasion_count, 3))
        weights[real] = posterior[data.word_index[real]]
        weights[~real, UNKNOWN_CLASS] = 1.0
        answers = _emission_m_step(data, weights)
        fitted = minimize(
            _ordered_penalised_loss,
            vector,
            args=(features, posterior, strength),
            jac=True,
            method="L-BFGS-B",
        )
        vector = fitted.x
    beta, c_1, raw = vector[:-2], vector[-2], vector[-1]
    by_lemma: dict[str, list[np.ndarray]] = {}
    for lemma, weights_row in zip(data.lemmas, posterior, strict=True):
        by_lemma.setdefault(lemma, []).append(weights_row)
    return ClassFit(
        strength=strength,
        encoder=encoder,
        scaler=scaler,
        coefficients=beta,
        thresholds=np.array([c_1, c_1 + np.logaddexp(0.0, raw)]),
        tap_given_class=answers.tap,
        grade_given_class=answers.grade,
        four_button_tap_given_class=answers.four_button_tap,
        second_tap_given_class=answers.second_tap,
        posterior_by_lemma={k: np.mean(v, axis=0) for k, v in by_lemma.items()},
        log_likelihood=log_likelihood,
        iterations=iterations,
        converged=converged,
        seconds=time.perf_counter() - started,
    )


def _occasion_log_emission(data: OccasionData, answers: AnswerProbabilities) -> np.ndarray:
    """log P(the occasion's readings | class) for each class, shape (occasions, 3): the first
    tap and, where one was given, the self-grade, each on the occasion's own scale."""
    three, four = data.three_button, data.four_button
    asked = data.self_grade != NO_GRADE
    result = np.empty((data.occasion_count, 3))
    result[three] = np.log(answers.tap[:, data.first_tap[three]]).T
    result[four] = np.log(answers.four_button_tap[:, data.first_tap[four]]).T
    graded, second = three & asked, four & asked
    result[graded] += np.log(answers.grade[:, data.self_grade[graded]]).T
    result[second] += np.log(
        answers.second_tap[:, data.first_tap[second], data.self_grade[second]]
    ).T
    return result


def _emission_m_step(data: OccasionData, weights: np.ndarray) -> AnswerProbabilities:
    """Class-specific answer probabilities from weighted counts plus the pseudo-counts."""
    tap_counts, grade_counts = TAP_PRIOR.copy(), GRADE_PRIOR.copy()
    four_button_counts, second_counts = FOUR_BUTTON_TAP_PRIOR.copy(), SECOND_TAP_PRIOR.copy()
    three, four = data.three_button, data.four_button
    asked = data.self_grade != NO_GRADE
    for answer in range(tap_counts.shape[1]):
        tap_counts[:, answer] += weights[three & (data.first_tap == answer)].sum(axis=0)
    for answer in range(grade_counts.shape[1]):
        chosen = three & asked & (data.self_grade == answer)
        grade_counts[:, answer] += weights[chosen].sum(axis=0)
    for first in range(four_button_counts.shape[1]):
        pressed = four & (data.first_tap == first)
        four_button_counts[:, first] += weights[pressed].sum(axis=0)
        for second in range(second_counts.shape[2]):
            chosen = pressed & asked & (data.self_grade == second)
            second_counts[:, first, second] += weights[chosen].sum(axis=0)
    return AnswerProbabilities.from_counts(
        tap_counts, grade_counts, four_button_counts, second_counts
    )


def _normalize_grades(counts: np.ndarray) -> np.ndarray:
    pairs = counts.reshape(-1, 2, 2)
    return (pairs / pairs.sum(axis=2, keepdims=True)).reshape(counts.shape)


def held_out_log_likelihood(fit: ClassFit, data: OccasionData) -> tuple[float, int]:
    """Joint marginal log-likelihood of held-out occasions from features alone (the class mixture
    per word) and the number of occasions."""
    log_emission = _occasion_log_emission(data, fit.answer_probabilities)
    real = data.word_index != NOT_A_WORD
    word_log = np.zeros((len(data.lemmas), 3))
    np.add.at(word_log, data.word_index[real], log_emission[real])
    prior = fit.class_prior(data.word_features) if data.lemmas else np.zeros((0, 3))
    total = np.logaddexp.reduce(np.log(np.maximum(prior, 1e-300)) + word_log, axis=1).sum()
    total += log_emission[~real, UNKNOWN_CLASS].sum()
    return float(total), data.occasion_count
