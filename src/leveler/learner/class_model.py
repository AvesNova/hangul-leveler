"""The learner model: three classes (unknown, learning, known), fitted by EM.

Each real word is in one class. Class probabilities are an ordered logit on beta . x_w:
P(class >= 1) = sigmoid(eta - c_1), P(class >= 2) = sigmoid(eta - c_2), c_1 < c_2. Given the class,
the first tap, each of the two reveal questions and each check version's right/wrong have their
own probabilities. The reveal question is chosen by the first tap. Made-up words are fixed
in the class "unknown". Weak Dirichlet / Beta pseudo-counts fix which class is which (ordering)
and keep rare cells off zero; beta has an L2 penalty fitted by a penalised ordered-logit M-step on
soft class labels.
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
    KNOW_TAP,
    MATCH_GRADE,
    NO_CHECK,
    NO_GRADE,
    NOT_A_WORD,
    OccasionData,
    check_slots,
)

CLASS_NAMES = ("unknown", "learning", "known")
UNKNOWN_CLASS, LEARNING_CLASS, KNOWN_CLASS = range(3)
# Pseudo-counts per class, ordered towards claimed knowledge.
TAP_PRIOR = np.array([[4.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 1.0, 4.0]])
# Row probabilities are normalized within each pair: (Miss, Match), (New, Recognized).
GRADE_PRIOR = np.array([[4.0, 1.0, 4.0, 1.0], [2.0, 2.0, 2.0, 2.0], [1.0, 4.0, 1.0, 4.0]])
# check right-rate pseudo-counts: class "unknown" Beta around chance, then means 0.6 and 0.9
CHECK_PRIOR_STRENGTH = 4.0
GUESS_PRIOR_STRENGTH = 8.0  # class "unknown": Beta with mean 1 / options


@dataclass(frozen=True)
class Readout:
    """Per word: theta = P(Know then Match on a self-test), its variance across the
    class posterior, and P(first tap = know)."""

    recall: np.ndarray
    recall_variance: np.ndarray
    first_tap_know: np.ndarray


@dataclass
class ClassFit:
    """A fitted three-class model."""

    strength: float
    encoder: FeatureEncoder
    scaler: ContinuousScaler
    versions: tuple[int, ...]
    coefficients: np.ndarray
    thresholds: np.ndarray  # c_1 < c_2
    tap_given_class: np.ndarray  # (3 classes, 3 answers)
    grade_given_class: np.ndarray  # (3 classes, 4 grades), pairs normalized separately
    check_right_given_class: np.ndarray  # (3 classes, versions)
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

    def readout(self, lemmas: Sequence[str | None], features: Sequence[WordFeatures]) -> Readout:
        weights = self.class_weights(lemmas, features)
        knew = self.tap_given_class[:, KNOW_TAP] * self.grade_given_class[:, MATCH_GRADE]
        mean = weights @ knew
        variance = weights @ knew**2 - mean**2
        return Readout(mean, np.maximum(variance, 0.0), weights @ self.tap_given_class[:, KNOW_TAP])

    def predict_occasions(self, data: OccasionData, use_posterior: bool) -> ChannelProbabilities:
        """Probabilities of every reading of every occasion: from the word's posterior given its own
        answers (`use_posterior`) or from its features alone (a word the model never saw)."""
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
        if self.versions:
            slot = np.maximum(check_slots(self.versions, data.check_version), 0)
            right = (weights * self.check_right_given_class[:, slot].T).sum(axis=1)
        else:  # fitted without any multiple-choice check
            right = np.full(data.occasion_count, np.nan)
        # The first tap is available when the quiz asks the reveal question.
        grade_weights = weights * self.tap_given_class[:, data.first_tap].T
        grade_weights /= grade_weights.sum(axis=1, keepdims=True)
        return ChannelProbabilities(
            weights @ self.tap_given_class, grade_weights @ self.grade_given_class, right
        )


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


def _check_prior(options: int) -> tuple[np.ndarray, np.ndarray]:
    """Beta pseudo-counts (right, wrong) per class for one check version."""
    means = np.array([1.0 / options, 0.6, 0.9])
    strengths = np.array([GUESS_PRIOR_STRENGTH, CHECK_PRIOR_STRENGTH, CHECK_PRIOR_STRENGTH])
    return means * strengths, (1 - means) * strengths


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
    versions = tuple(sorted(data.check_option_counts)) if start is None else start.versions
    slots = check_slots(versions, data.check_version)
    real = data.word_index != NOT_A_WORD
    word_count = len(data.lemmas)

    tap = TAP_PRIOR / TAP_PRIOR.sum(axis=1, keepdims=True)
    grade = _normalize_grades(GRADE_PRIOR)
    check = np.array([_check_prior(data.check_option_counts[v]) for v in versions]).reshape(
        len(versions), 2, 3
    )
    check_right = (check[:, 0, :] / check.sum(axis=1)).T  # (3, V)
    vector = np.concatenate([np.zeros(features.shape[1]), [-0.5, 0.0]])

    previous = -np.inf
    converged = False
    iterations = 0
    for step in range(max_iterations):
        iterations = step + 1
        beta, c_1, raw = vector[:-2], vector[-2], vector[-1]
        thresholds = np.array([c_1, c_1 + np.logaddexp(0.0, raw)])
        prior = class_probabilities(features @ beta, thresholds)
        log_emission = _occasion_log_emission(data, slots, tap, grade, check_right)  # (O, 3)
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
        tap, grade, check_right = _emission_m_step(data, slots, weights, versions)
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
        versions=versions,
        coefficients=beta,
        thresholds=np.array([c_1, c_1 + np.logaddexp(0.0, raw)]),
        tap_given_class=tap,
        grade_given_class=grade,
        check_right_given_class=check_right,
        posterior_by_lemma={k: np.mean(v, axis=0) for k, v in by_lemma.items()},
        log_likelihood=log_likelihood,
        iterations=iterations,
        converged=converged,
        seconds=time.perf_counter() - started,
    )


def _occasion_log_emission(data, slots, tap, grade, check_right) -> np.ndarray:
    """log P(the occasion's readings | class) for each class, shape (occasions, 3)."""
    result = np.log(tap[:, data.first_tap]).T
    asked = data.self_grade != NO_GRADE
    result[asked] += np.log(grade[:, data.self_grade[asked]]).T
    checked = slots != NO_CHECK
    p_right = check_right[:, slots[checked]].T  # (n, 3)
    right = data.check_right[checked][:, None]
    result[checked] += np.log(np.where(right, p_right, 1 - p_right))
    return result


def _emission_m_step(data, slots, weights, versions):
    """Class-specific answer probabilities from weighted counts plus the pseudo-counts."""
    tap_counts = TAP_PRIOR.copy()
    grade_counts = GRADE_PRIOR.copy()
    asked = data.self_grade != NO_GRADE
    for answer in range(3):
        tap_counts[:, answer] += weights[data.first_tap == answer].sum(axis=0)
    for answer in range(grade_counts.shape[1]):
        grade_counts[:, answer] += weights[asked & (data.self_grade == answer)].sum(axis=0)
    check_right = np.zeros((3, len(versions)))
    for k, version in enumerate(versions):
        a, b = _check_prior(data.check_option_counts[version])
        of_version = slots == k
        right = weights[of_version & data.check_right].sum(axis=0)
        total = weights[of_version].sum(axis=0)
        check_right[:, k] = (a + right) / (a + b + total)
    return (
        tap_counts / tap_counts.sum(axis=1, keepdims=True),
        _normalize_grades(grade_counts),
        check_right,
    )


def _normalize_grades(counts: np.ndarray) -> np.ndarray:
    pairs = counts.reshape(-1, 2, 2)
    return (pairs / pairs.sum(axis=2, keepdims=True)).reshape(counts.shape)


def held_out_log_likelihood(fit: ClassFit, data: OccasionData) -> tuple[float, int]:
    """Joint marginal log-likelihood of held-out occasions from features alone (the class mixture
    per word) and the number of occasions."""
    slots = check_slots(fit.versions, data.check_version)
    log_emission = _occasion_log_emission(
        data, slots, fit.tap_given_class, fit.grade_given_class, fit.check_right_given_class
    )
    real = data.word_index != NOT_A_WORD
    word_log = np.zeros((len(data.lemmas), 3))
    np.add.at(word_log, data.word_index[real], log_emission[real])
    prior = fit.class_prior(data.word_features) if data.lemmas else np.zeros((0, 3))
    total = np.logaddexp.reduce(np.log(np.maximum(prior, 1e-300)) + word_log, axis=1).sum()
    total += log_emission[~real, UNKNOWN_CLASS].sum()
    return float(total), data.occasion_count
