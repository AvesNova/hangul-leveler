"""The learner model's public face, built on the three-class model (class_model.py).

Every word is in one of three classes: unknown, learning or known. For a word that was answered
the class distribution is the posterior given its answers; for any other word it comes from the
word's features alone (frequency rank and dictionary facts). The quantity everything else uses is
theta_w = P(Know then Match on a self-test) = sum over classes of
P(class) * P(Know | class) * P(Match | Know, class). The headline is the sum of theta
over the most frequent KRDict content words, with a bootstrap range.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from joblib import Parallel, delayed

from leveler.learner.class_model import ClassFit, Readout, fit_class_model
from leveler.learner.features import WordFeatures, WordFeatureSource, word_features
from leveler.learner.observations import Observation
from leveler.learner.occasions import OccasionData, build_occasion_data
from leveler.learner.strength_selection import choose_strength

if TYPE_CHECKING:
    from leveler.learner.current_strength import StrengthLearner

TOP_WORDS = 100_000


@dataclass
class LearnerModel:
    """A fitted three-class model with the data it was fitted to (for refits and checks)."""

    fit: ClassFit
    source: WordFeatureSource
    data: OccasionData

    @classmethod
    def fit_observations(
        cls,
        observations: Sequence[Observation],
        source: WordFeatureSource,
        strength: float | None = None,
        seed: int = 0,
        jobs: int = 1,
    ) -> LearnerModel:
        """Fit to all vocabulary answers; `strength` None means choose it by cross-validation."""
        data = build_occasion_data(observations, source)
        if strength is None:
            strength, _ = choose_strength(data, seed=seed, jobs=jobs)
        return cls(fit_class_model(data, strength), source, data)

    def class_probabilities(
        self, lemmas: Sequence[str], features: Sequence[WordFeatures]
    ) -> np.ndarray:
        """P(unknown), P(learning), P(known) per word, shape (words, 3)."""
        return self.fit.class_weights(lemmas, features)

    def readout(self, lemmas: Sequence[str], features: Sequence[WordFeatures]) -> Readout:
        """theta, Var[theta] across the class posterior, and P(first tap = know), per word."""
        return self.fit.readout(lemmas, features)

    def recall(self, lemmas: Sequence[str], features: Sequence[WordFeatures]) -> np.ndarray:
        """theta per word (features given, e.g. from a Population)."""
        return self.readout(lemmas, features).recall

    def spelling_readout(self, spellings: Sequence[tuple[str, str]]) -> Readout:
        """`readout` of each (spelling, word class): this model is per spelling."""
        words = [spelling for spelling, _ in spellings]
        return self.readout(words, [self.source.features(word) for word in words])

    def word_recall(self, word: str) -> float | None:
        """theta of one word; None if the lexicon gives it no frequency rank."""
        features = self.source.features(word)
        return None if features is None else float(self.recall([word], [features])[0])


@dataclass(frozen=True)
class Population:
    """The most frequent lemmas, each with its features and whether KRDict has an entry."""

    lemmas: tuple[str, ...]
    features: tuple[WordFeatures, ...]
    in_krdict: np.ndarray  # a KRDict noun, verb, adjective or adverb entry of its own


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
    return Population(lemmas, features, in_krdict)


def expected_known_words(model: LearnerModel, population: Population) -> float:
    """Sum of theta over the population's KRDict nouns, verbs, adjectives and adverbs: the
    expected number of them recalled (each word from its own features, no frequency bins)."""
    return float(model.recall(population.lemmas, population.features)[population.in_krdict].sum())


@dataclass(frozen=True)
class KnownWordsEstimate:
    estimate: float
    low: float  # 5th percentile of the bootstrap
    high: float  # 95th percentile
    bootstrap_repetitions: int
    seconds: float


def _bootstrap_replicate(model: LearnerModel, population: Population, seed: int) -> float:
    sample = model.data.resample_words(np.random.default_rng(seed))
    refit = fit_class_model(sample, model.fit.strength, start=model.fit)
    return expected_known_words(LearnerModel(refit, model.source, sample), population)


def estimate_known_words(
    model: LearnerModel,
    population: Population,
    bootstrap_repetitions: int = 50,
    seed: int = 0,
    jobs: int = 1,
) -> KnownWordsEstimate:
    """The headline sum of theta with a 90% range.

    The range is the 5th to 95th percentile of the same sum over refits to bootstrap samples of
    the words (real words drawn with replacement with all their answers), at the strength chosen
    for the full data. It ignores the uncertainty of the strength choice, so it is slightly narrow.
    """
    started = time.perf_counter()
    point = expected_known_words(model, population)
    replicates = Parallel(n_jobs=jobs)(
        delayed(_bootstrap_replicate)(model, population, seed + k)
        for k in range(bootstrap_repetitions)
    )
    low, high = np.percentile(replicates, [5, 95]) if replicates else (point, point)
    return KnownWordsEstimate(
        point, float(low), float(high), bootstrap_repetitions, time.perf_counter() - started
    )


def level_size(model: LearnerModel | StrengthLearner, population: Population | None = None) -> int:
    """Roughly how many of the most frequent words the reader knows: the rank where theta,
    averaged over words of similar rank (equal-width bins of ln rank), first drops below 0.5."""
    population = population or top_population(model.source)
    recall = model.recall(population.lemmas, population.features)
    ranks = np.array([f.frequency_rank for f in population.features])
    edges = np.exp(np.linspace(0, np.log(ranks.max() + 1), 41))
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (ranks >= low) & (ranks < high)
        if in_bin.sum() >= 5 and recall[in_bin].mean() < 0.5:
            return round(float(np.sqrt(low * high)))
    return int(ranks.max())
