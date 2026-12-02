"""The learner model's public face: P(known) for any word, and the total-known estimate.

`LearnerModel.fit` reads observations, chooses the L2 strength by held-out likelihood and fits the
latent-class model (latent.py). `probability_known` gives the posterior for words that were
answered and the feature-based prior for every other word.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from leveler.learner.features import (
    NO_ENTRY,
    ContinuousScaler,
    FeatureEncoder,
    WordFeatures,
    WordFeatureSource,
    word_features,
)
from leveler.learner.latent import (
    LatentData,
    LatentFit,
    build_latent_data,
    empty_latent_data,
    fit_latent,
    posterior_known,
)
from leveler.learner.latent_validation import (
    DEFAULT_LATENT_STRENGTHS,
    VARIANTS,
    WITH_DIFFICULTY,
    choose_strength,
)
from leveler.learner.observations import Observation

TOP_WORDS = 100_000
# The model: dictionary prior and answer rates that depend on word difficulty
WITH_DIFFICULTY_RATES = VARIANTS[WITH_DIFFICULTY]


@dataclass
class LearnerModel:
    fit: LatentFit
    posterior_by_word: dict[str, float]
    source: WordFeatureSource
    data: LatentData

    @classmethod
    def from_fit(cls, fit: LatentFit, data: LatentData, source: WordFeatureSource) -> LearnerModel:
        by_lemma: dict[str, list[float]] = {}
        for lemma, probability in zip(data.lemmas, posterior_known(fit, data), strict=True):
            by_lemma.setdefault(lemma, []).append(float(probability))
        # A lemma has several entries only in a bootstrap sample; then use their mean.
        return cls(fit, {k: sum(v) / len(v) for k, v in by_lemma.items()}, source, data)

    @classmethod
    def fit_observations(
        cls,
        observations: Sequence[Observation],
        source: WordFeatureSource,
        strength: float | None = None,
        strengths: tuple[float, ...] = DEFAULT_LATENT_STRENGTHS,
        seed: int = 0,
    ) -> LearnerModel:
        """Fit to all vocabulary answers; `strength` None means choose it by cross-validation."""
        data = build_latent_data(observations, source)
        if strength is None:
            strength, _ = choose_strength(data, WITH_DIFFICULTY_RATES, strengths, seed=seed)
        return cls.from_fit(fit_latent(data, strength, *WITH_DIFFICULTY_RATES), data, source)

    @classmethod
    def from_parameters(
        cls,
        source: WordFeatureSource,
        intercept: float,
        log_rank_coefficient: float,
        posterior_by_word: dict[str, float] | None = None,
    ) -> LearnerModel:
        """A model with given parameters instead of a fit, for tests and examples.

        P(known) = sigmoid(intercept + log_rank_coefficient * ln rank) for every word, or the
        given probability for the words in `posterior_by_word`. It has no observations, so it
        cannot be bootstrapped (`estimate_known_words`).
        """
        encoder = FeatureEncoder(with_facts=False).fit([])
        scaler = ContinuousScaler().fit(np.zeros((1, 1)))  # mean 0, scale 1: coefficients as given
        fit = LatentFit(
            with_facts=False,
            difficulty_dependent=False,
            strength=1.0,
            encoder=encoder,
            scaler=scaler,
            intercept=intercept,
            coefficients=np.array([log_rank_coefficient]),
            dont_know_given_known=0.05,
            know_split_intercept=1.0,
            know_split_slope=0.0,
            answer_given_unknown=np.array([0.05, 0.1, 0.85]),
            slip=0.1,
            guess=np.array([]),
            check_versions=(),
            iterations=0,
            log_likelihood=float("nan"),
            converged=True,
        )
        return cls(fit, dict(posterior_by_word or {}), source, empty_latent_data())

    def probability_known(self, word: str) -> float | None:
        """P(known): the posterior if the word was answered, else the prior; None if the lexicon
        gives the word no frequency rank."""
        if word in self.posterior_by_word:
            return self.posterior_by_word[word]
        features = self.source.features(word)
        return None if features is None else float(self.fit.prior([features])[0])

    def probabilities(self, lemmas: Sequence[str], features: Sequence[WordFeatures]) -> np.ndarray:
        """P(known) for many words at once (features given, e.g. from a Population)."""
        probability = self.fit.prior(features)
        for i, lemma in enumerate(lemmas):
            if lemma in self.posterior_by_word:
                probability[i] = self.posterior_by_word[lemma]
        return probability


@dataclass(frozen=True)
class Population:
    """The most frequent lemmas, each with its features and whether KRDict has an entry."""

    lemmas: tuple[str, ...]
    features: tuple[WordFeatures, ...]
    in_krdict: np.ndarray  # a KRDict noun, verb, adjective or adverb entry of its own
    derived: np.ndarray  # no entry, but a noun stem with one (see features.py)


def top_population(source: WordFeatureSource, top: int = TOP_WORDS) -> Population:
    """Lemmas whose best frequency rank is at most `top`, in rank order."""
    ranked = []
    for lemma, entries in source.lexicon.by_lemma.items():
        ranks = [e.rank for e in entries if e.rank is not None]
        if ranks and min(ranks) <= top:
            ranked.append((min(ranks), lemma))
    ranked.sort()
    lemmas = tuple(lemma for _, lemma in ranked)
    features = tuple(word_features(rank, lemma, source.facts) for rank, lemma in ranked)
    in_krdict = np.array([lemma in source.facts for lemma in lemmas])
    no_entry_but_stem = np.array(
        [lemma not in source.facts and feature.facts[1] != NO_ENTRY
         for lemma, feature in zip(lemmas, features, strict=True)]
    )  # fmt: skip
    return Population(lemmas, features, in_krdict, no_entry_but_stem)


def expected_known_words(
    model: LearnerModel, population: Population, include_derived: bool = False
) -> float:
    """Expected number of known KRDict nouns, verbs, adjectives and adverbs in the population:
    the sum of P(known) over those words, each from its own features (no frequency bins).
    `include_derived` also counts derived words that have no KRDict entry themselves."""
    probability = model.probabilities(population.lemmas, population.features)
    counted = population.in_krdict | population.derived if include_derived else population.in_krdict
    return float(probability[counted].sum())


@dataclass(frozen=True)
class KnownWordsEstimate:
    estimate: float
    low: float  # 5th percentile of the bootstrap
    high: float  # 95th percentile
    bootstrap_repetitions: int
    seconds: float


def estimate_known_words(
    model: LearnerModel,
    population: Population,
    bootstrap_repetitions: int = 50,
    seed: int = 0,
) -> KnownWordsEstimate:
    """The total-known estimate with a 90% range.

    The range comes from resampling the real-word and made-up answers with replacement and
    refitting the whole model (at the strength chosen for the full data, to keep it fast).
    """
    started = time.perf_counter()
    point = expected_known_words(model, population)
    generator = np.random.default_rng(seed)
    replicates = []
    for _ in range(bootstrap_repetitions):
        data = model.data.resample(generator)
        resampled = LearnerModel.from_fit(
            fit_latent(data, model.fit.strength, True, model.fit.difficulty_dependent),
            data,
            model.source,
        )
        replicates.append(expected_known_words(resampled, population))
    low, high = np.percentile(replicates, [5, 95]) if replicates else (point, point)
    return KnownWordsEstimate(
        point, float(low), float(high), bootstrap_repetitions, time.perf_counter() - started
    )


def level_size(model: LearnerModel, population: Population | None = None) -> int:
    """Roughly how many of the most frequent words the reader knows: the rank where the average
    P(known) over words of similar rank (equal-width bins of ln rank) first drops below 0.5."""
    population = population or top_population(model.source)
    probability = model.probabilities(population.lemmas, population.features)
    ranks = np.array([f.frequency_rank for f in population.features])
    edges = np.exp(np.linspace(0, np.log(ranks.max() + 1), 41))
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (ranks >= low) & (ranks < high)
        if in_bin.sum() >= 5 and probability[in_bin].mean() < 0.5:
            return round(float(np.sqrt(low * high)))
    return int(ranks.max())
