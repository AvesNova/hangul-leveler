"""The latent-class learner model, fitted by EM.

Each real word w has one hidden state K_w (known or not).
  prior        P(K_w = 1) = sigmoid(intercept + beta . x_w), x_w = the dictionary features
  answer       P(answer | K = 1) = answer_given_known[answer], P(answer | K = 0) = ...unknown
  multiple choice  P(correct | K = 1) = 1 - slip, P(correct | K = 0) = guess[check version]
               (read from follow_up.multiple_choice; a forced choice without "I don't know" is
               its own version; self-grades are recorded but not fitted yet)
Several observations of one word multiply. Made-up words are K = 0 by construction, so their
answers (and choices) inform the K = 0 error rates. Which follow-up path was drawn is ignorable
for the likelihood (it depended only on earlier data, not on K), so path probabilities are not
used.

EM: the E-step gives each word's posterior q = P(K = 1 | its observations); the M-step refits beta
by L2 logistic regression on soft labels (each word as two rows, weight q for "known" and 1 - q
for "not known") and the error rates by weighted counts plus weak priors. It stops when the
log-likelihood changes by less than a tolerance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression

from leveler.learner.features import (
    ContinuousScaler,
    FeatureEncoder,
    WordFeatures,
    WordFeatureSource,
)
from leveler.learner.observations import KIND_VOCABULARY_ANSWER, Observation

# The model's answer classes. The data keeps every button; this is the one place they are merged
# (looks_made_up is too rare to estimate separately).
ANSWER_CLASSES = ("know", "unsure", "dont_know")
ANSWER_CLASS_OF = {
    "know": "know",
    "unsure": "unsure",
    "dont_know": "dont_know",
    "looks_made_up": "dont_know",
}
KNOW, UNSURE, DONT_KNOW = range(3)

# Weak priors, as pseudo-counts added to the weighted counts.
ANSWER_GIVEN_KNOWN_PRIOR = np.array([4.0, 1.0, 1.0])
DIFFICULTY_SLOPE_STRENGTH = 1.0  # sklearn C for the answer-given-known slopes
ANSWER_GIVEN_UNKNOWN_PRIOR = np.array([1.0, 1.0, 4.0])
SLIP_PRIOR = (1.0, 9.0)  # Beta(a, b), mean 0.1
GUESS_PRIOR_STRENGTH = 8.0  # Beta(8 / options, 8 - 8 / options): mean = chance level

NOT_A_WORD = -1  # word index of made-up words


@dataclass(frozen=True)
class LatentData:
    """Observations as arrays, one entry per observation row.

    word_index         index into `word_features` for real words, NOT_A_WORD for made-up words
    answer             index into ANSWER_CLASSES
    check_index        index into `check_versions`, -1 if no meaning check was asked
    check_correct      True/False (False where no check)
    """

    lemmas: tuple[str, ...]
    word_features: tuple[WordFeatures, ...]
    check_versions: tuple[int, ...]
    check_option_counts: tuple[int, ...]
    word_index: np.ndarray
    answer: np.ndarray
    check_index: np.ndarray
    check_correct: np.ndarray

    @property
    def row_count(self) -> int:
        return len(self.answer)

    def take_rows(self, rows: np.ndarray) -> LatentData:
        """The given rows (repeats allowed); words are renumbered to those still used."""
        word_index = self.word_index[rows]
        used = np.unique(word_index[word_index != NOT_A_WORD])
        renumber = np.full(len(self.lemmas), NOT_A_WORD)
        renumber[used] = np.arange(len(used))
        return LatentData(
            lemmas=tuple(self.lemmas[i] for i in used),
            word_features=tuple(self.word_features[i] for i in used),
            check_versions=self.check_versions,
            check_option_counts=self.check_option_counts,
            word_index=np.where(word_index == NOT_A_WORD, NOT_A_WORD, renumber[word_index]),
            answer=self.answer[rows],
            check_index=self.check_index[rows],
            check_correct=self.check_correct[rows],
        )

    def resample(self, generator: np.random.Generator) -> LatentData:
        """A bootstrap sample: real-word rows and made-up rows each drawn with replacement.

        Every drawn real-word row becomes its own word, so a row drawn twice counts as two
        words (as in resampling words) rather than as double evidence about one word.
        """
        real = generator.choice(self.real_rows, len(self.real_rows), replace=True)
        made_up = generator.choice(self.made_up_rows, len(self.made_up_rows), replace=True)
        rows = np.concatenate([real, made_up])
        original_words = self.word_index[real]
        return LatentData(
            lemmas=tuple(self.lemmas[i] for i in original_words),
            word_features=tuple(self.word_features[i] for i in original_words),
            check_versions=self.check_versions,
            check_option_counts=self.check_option_counts,
            word_index=np.concatenate([np.arange(len(real)), np.full(len(made_up), NOT_A_WORD)]),
            answer=self.answer[rows],
            check_index=self.check_index[rows],
            check_correct=self.check_correct[rows],
        )

    def rows_of_words(self, words: np.ndarray) -> np.ndarray:
        """Rows belonging to the given word indices."""
        return np.flatnonzero(np.isin(self.word_index, words))

    @property
    def made_up_rows(self) -> np.ndarray:
        return np.flatnonzero(self.word_index == NOT_A_WORD)

    @property
    def real_rows(self) -> np.ndarray:
        return np.flatnonzero(self.word_index != NOT_A_WORD)


def empty_latent_data() -> LatentData:
    """No observations at all (for models made from given parameters)."""
    return LatentData((), (), (), (), *(np.array([], dtype=t) for t in (int, int, int, bool)))


def build_latent_data(observations: Sequence[Observation], source: WordFeatureSource) -> LatentData:
    """Vocabulary answers (real and made-up words) as model input, using effective answers."""
    lemma_index: dict[str, int] = {}
    features: list[WordFeatures] = []
    option_counts: dict[int, int] = {}
    word_index, answer, check_version, check_correct = [], [], [], []
    for observation in observations:
        if observation.kind != KIND_VOCABULARY_ANSWER:
            continue
        if observation.is_real_word:
            if observation.word not in lemma_index:
                word_feature = source.features(observation.word)
                if word_feature is None:
                    raise ValueError(f"{observation.word!r} has no frequency rank in the lexicon")
                lemma_index[observation.word] = len(features)
                features.append(word_feature)
            word_index.append(lemma_index[observation.word])
        else:
            word_index.append(NOT_A_WORD)
        answer.append(ANSWER_CLASSES.index(ANSWER_CLASS_OF[observation.answer]))
        check = observation.follow_up.multiple_choice
        check_version.append(-1 if check is None else check.version)
        check_correct.append(False if check is None else check.correct)
        if check is not None:
            option_counts[check.version] = len(check.options)
    versions = tuple(sorted(option_counts))
    return LatentData(
        lemmas=tuple(lemma_index),
        word_features=tuple(features),
        check_versions=versions,
        check_option_counts=tuple(option_counts[v] for v in versions),
        word_index=np.array(word_index, dtype=int),
        answer=np.array(answer, dtype=int),
        check_index=np.array([versions.index(v) if v != -1 else -1 for v in check_version]),
        check_correct=np.array(check_correct, dtype=bool),
    )


@dataclass
class LatentFit:
    """A fitted model: the prior's parameters and the error rates.

    P(answer | known, w) has a constant share `dont_know_given_known` of "dont_know" (so a known
    word is never explained away as an unknown one), and splits the rest between "know" and
    "unsure" by a logistic function of the word's difficulty: P(know | known, not dont_know) =
    sigmoid(know_split_intercept + know_split_slope * z_w), z_w = the word's prior logit
    (log-odds of being known from its features; high for easy words). That is 3 parameters, 1
    more than a constant answer distribution (slope fixed at 0 when `difficulty_dependent` is
    False). P(answer | not known) is constant, anchored by the made-up words.
    """

    with_facts: bool
    difficulty_dependent: bool
    strength: float
    encoder: FeatureEncoder
    scaler: ContinuousScaler
    intercept: float
    coefficients: np.ndarray  # on the scaled features (see ContinuousScaler)
    dont_know_given_known: float
    know_split_intercept: float
    know_split_slope: float
    answer_given_unknown: np.ndarray
    slip: float
    guess: np.ndarray  # per check version, aligned with LatentData.check_versions
    check_versions: tuple[int, ...]
    iterations: int
    log_likelihood: float
    converged: bool
    history: list[float] = field(default_factory=list, repr=False)

    def prior_logit(self, features: Sequence[WordFeatures]) -> np.ndarray:
        """Log-odds of being known for each word from its features alone."""
        scaled = self.scaler.transform(self.encoder.transform(features))
        return self.intercept + scaled @ self.coefficients

    def prior(self, features: Sequence[WordFeatures]) -> np.ndarray:
        """P(known) for each word from its features alone."""
        return _sigmoid(self.prior_logit(features))

    def answer_given_known(self, difficulty: np.ndarray | float) -> np.ndarray:
        """P(answer | known) for words whose prior logit is `difficulty`: shape (..., 3)."""
        return _answer_given_known(self.parameters(), difficulty)

    def named_coefficients(self) -> list[tuple[str, float]]:
        """Coefficients on the natural scale (log-odds per unit), largest first."""
        natural = self.coefficients / self.scaler.scale_
        ranked = zip(self.encoder.names, natural, strict=True)
        return sorted(ranked, key=lambda pair: -abs(pair[1]))

    def parameters(self) -> ErrorRates:
        return ErrorRates(
            self.dont_know_given_known,
            self.know_split_intercept,
            self.know_split_slope,
            self.answer_given_unknown,
            self.slip,
            self.guess,
        )


@dataclass(frozen=True)
class ErrorRates:
    dont_know_given_known: float
    know_split_intercept: float
    know_split_slope: float
    answer_given_unknown: np.ndarray
    slip: float
    guess: np.ndarray


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _answer_given_known(rates: ErrorRates, difficulty: np.ndarray | float) -> np.ndarray:
    know_share = _sigmoid(
        rates.know_split_intercept + rates.know_split_slope * np.asarray(difficulty)
    )
    dont_know = rates.dont_know_given_known
    return np.stack(
        [(1 - dont_know) * know_share, (1 - dont_know) * (1 - know_share)]
        + [np.full_like(know_share, dont_know)],
        axis=-1,
    )


def row_likelihoods(
    rates: ErrorRates, data: LatentData, difficulty: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """P(answer and check | K = 1) and P(... | K = 0) for every row.

    `difficulty` is the prior logit of each word (made-up rows use 0; they are never known).
    """
    real = data.word_index != NOT_A_WORD
    row_difficulty = np.zeros(data.row_count)
    row_difficulty[real] = difficulty[data.word_index[real]]
    answers = np.arange(data.row_count)
    if_known = _answer_given_known(rates, row_difficulty)[answers, data.answer]
    if_unknown = rates.answer_given_unknown[data.answer]
    asked = data.check_index >= 0
    chance = rates.guess[data.check_index[asked]]
    right = data.check_correct[asked]
    if_known[asked] *= np.where(right, 1 - rates.slip, rates.slip)
    if_unknown[asked] *= np.where(right, chance, 1 - chance)
    return if_known, if_unknown


def word_likelihoods(
    rates: ErrorRates, data: LatentData, difficulty: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per real word: the product of its rows' likelihoods under K = 1 and K = 0."""
    if_known, if_unknown = row_likelihoods(rates, data, difficulty)
    real = data.word_index != NOT_A_WORD
    count = len(data.lemmas)
    log_known = np.bincount(data.word_index[real], np.log(if_known[real]), minlength=count)
    log_unknown = np.bincount(data.word_index[real], np.log(if_unknown[real]), minlength=count)
    return np.exp(log_known), np.exp(log_unknown)


def made_up_log_likelihood(rates: ErrorRates, data: LatentData) -> float:
    _, if_unknown = row_likelihoods(rates, data, np.zeros(len(data.lemmas)))
    return float(np.log(if_unknown[data.made_up_rows]).sum())


def fit_latent(
    data: LatentData,
    strength: float,
    with_facts: bool = True,
    difficulty_dependent: bool = True,
    tolerance: float = 1e-6,
    max_iterations: int = 500,
) -> LatentFit:
    """Fit by EM with L2 strength `strength` (sklearn's C: small = more shrinkage)."""
    encoder = FeatureEncoder(with_facts).fit(data.word_features)
    scaler = ContinuousScaler().fit(encoder.transform(data.word_features))
    matrix = scaler.transform(encoder.transform(data.word_features))
    stacked = np.vstack([matrix, matrix])
    stacked_labels = np.repeat([1, 0], len(matrix))
    regression = LogisticRegression(C=strength, max_iter=1000, warm_start=True)

    rates = ErrorRates(
        dont_know_given_known=0.05,
        know_split_intercept=np.log(0.8 / 0.15),
        know_split_slope=0.0,
        answer_given_unknown=np.array([0.03, 0.12, 0.85]),
        slip=0.1,
        guess=np.array([1.0 / n for n in data.check_option_counts]),
    )
    intercept, coefficients = 0.0, np.zeros(matrix.shape[1])
    difficulty = np.zeros(len(matrix))

    previous = -np.inf
    history: list[float] = []
    converged = False
    for _ in range(max_iterations):
        prior = _sigmoid(difficulty)
        like_known, like_unknown = word_likelihoods(rates, data, difficulty)
        evidence = prior * like_known + (1 - prior) * like_unknown
        posterior = prior * like_known / evidence
        log_likelihood = float(np.log(evidence).sum()) + made_up_log_likelihood(rates, data)
        history.append(log_likelihood)
        if abs(log_likelihood - previous) < tolerance:
            converged = True
            break
        previous = log_likelihood

        regression.fit(
            stacked, stacked_labels, sample_weight=np.concatenate([posterior, 1 - posterior])
        )
        intercept, coefficients = float(regression.intercept_[0]), regression.coef_[0].copy()
        difficulty = intercept + matrix @ coefficients
        rates = _rates_from_posterior(data, posterior, difficulty, difficulty_dependent)
    return LatentFit(
        with_facts=with_facts,
        difficulty_dependent=difficulty_dependent,
        strength=strength,
        encoder=encoder,
        scaler=scaler,
        intercept=intercept,
        coefficients=coefficients,
        dont_know_given_known=rates.dont_know_given_known,
        know_split_intercept=rates.know_split_intercept,
        know_split_slope=rates.know_split_slope,
        answer_given_unknown=rates.answer_given_unknown,
        slip=rates.slip,
        guess=rates.guess,
        check_versions=data.check_versions,
        iterations=len(history),
        log_likelihood=log_likelihood,
        converged=converged,
        history=history,
    )


def _rates_from_posterior(
    data: LatentData,
    posterior: np.ndarray,
    difficulty: np.ndarray,
    difficulty_dependent: bool,
) -> ErrorRates:
    """M-step for the error rates: weighted counts / regressions plus the weak priors."""
    known_weight = np.zeros(data.row_count)  # P(K = 1) of each row's word; 0 for made-up words
    real = data.word_index != NOT_A_WORD
    known_weight[real] = posterior[data.word_index[real]]
    unknown_weight = 1 - known_weight

    dont_know, intercept, slope = _known_answer_model(
        data.answer[real],
        difficulty[data.word_index[real]],
        known_weight[real],
        difficulty_dependent,
    )
    unknown_counts = ANSWER_GIVEN_UNKNOWN_PRIOR + np.bincount(
        data.answer, unknown_weight, minlength=3
    )

    asked = data.check_index >= 0
    right = data.check_correct & asked
    wrong = ~data.check_correct & asked
    slip_a, slip_b = SLIP_PRIOR
    slip = (slip_a - 1 + known_weight[wrong].sum()) / (
        slip_a + slip_b - 2 + known_weight[asked].sum()
    )
    guess = []
    for version_slot, options in enumerate(data.check_option_counts):
        a = GUESS_PRIOR_STRENGTH / options
        b = GUESS_PRIOR_STRENGTH - a
        of_version = data.check_index == version_slot
        guess.append(
            (a - 1 + unknown_weight[right & of_version].sum())
            / (a + b - 2 + unknown_weight[of_version].sum())
        )
    return ErrorRates(
        dont_know,
        intercept,
        slope,
        unknown_counts / unknown_counts.sum(),
        float(slip),
        np.array(guess),
    )


def _known_answer_model(
    answers: np.ndarray, difficulty: np.ndarray, weights: np.ndarray, difficulty_dependent: bool
) -> tuple[float, float, float]:
    """M-step for P(answer | known): the constant dont_know share, then a weighted logistic
    regression of know-vs-unsure on the word's prior logit.

    The weak Dirichlet prior enters as pseudo-counts (ANSWER_GIVEN_KNOWN_PRIOR); for the split
    they are pseudo-observations at difficulty 0. The slope is shrunk by an L2 penalty.
    """
    prior = ANSWER_GIVEN_KNOWN_PRIOR
    is_dont_know = answers == DONT_KNOW
    dont_know = (prior[DONT_KNOW] + weights[is_dont_know].sum()) / (prior.sum() + weights.sum())
    split_rows = ~is_dont_know
    know_weight = prior[KNOW] + weights[split_rows & (answers == KNOW)].sum()
    unsure_weight = prior[UNSURE] + weights[split_rows & (answers == UNSURE)].sum()
    if not difficulty_dependent:
        return float(dont_know), float(np.log(know_weight / unsure_weight)), 0.0
    regression = LogisticRegression(C=DIFFICULTY_SLOPE_STRENGTH, max_iter=1000)
    regression.fit(
        np.concatenate([difficulty[split_rows], [0.0, 0.0]])[:, None],
        np.concatenate([answers[split_rows] == KNOW, [True, False]]),
        sample_weight=np.concatenate([weights[split_rows], [prior[KNOW], prior[UNSURE]]]),
    )
    return float(dont_know), float(regression.intercept_[0]), float(regression.coef_[0, 0])


def posterior_known(fit: LatentFit, data: LatentData) -> np.ndarray:
    """P(known | prior and this data's observations) for each real word of `data`."""
    difficulty = fit.prior_logit(data.word_features)
    like_known, like_unknown = word_likelihoods(fit.parameters(), data, difficulty)
    prior = _sigmoid(difficulty)
    return prior * like_known / (prior * like_known + (1 - prior) * like_unknown)


def held_out_log_likelihood(fit: LatentFit, data: LatentData) -> tuple[float, int]:
    """Sum over words of log(p P(obs | K=1) + (1-p) P(obs | K=0)) with p from features only.

    Returns the sum and the number of observation rows of the real words in `data`.
    """
    difficulty = fit.prior_logit(data.word_features)
    like_known, like_unknown = word_likelihoods(fit.parameters(), data, difficulty)
    prior = _sigmoid(difficulty)
    total = np.log(prior * like_known + (1 - prior) * like_unknown).sum()
    return float(total), len(data.real_rows)
