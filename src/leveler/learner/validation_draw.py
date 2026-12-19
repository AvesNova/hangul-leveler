"""The validation draw: old-scale retests, reading probes, focus bands and a broad draw, mixed.

Each slot first picks a component, then a word from it (`MixtureShares`):
  retest   words whose last answer was given on the old three buttons, balanced over
           (that answer, whether the meaning was ever shown) strata: the same word answered on
           both scales ties the four buttons to the three;
  reading  words read earlier and not quizzed since, balanced over (outcome, delay) strata;
  focus    never-answered words, uniform within rank bands where the learner's answers are most
           mixed (`FocusBand.share` each);
  broad    never-answered words by the smooth rank target, with what the others leave.
A component, or a focus band, with no available word is dropped and the remaining shares are
scaled up in proportion. A word can be in several components; the recorded slot probability is
the exact mixture sum, so words can be reweighted later.
"""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from leveler.learner.observations import THREE_BUTTON_SCALE, Observation, quiz_window
from leveler.learner.quiz_history import WordHistory
from leveler.learner.reading_evidence import ReadingEvidence

DESIGN = "validation_four_part_mixture"
RETEST, READING, FOCUS, BROAD = "retest", "reading", "focus", "broad"
HOURS_PER_DAY = 24


@dataclass(frozen=True)
class FocusBand:
    """Never-answered words of ranks `lowest`..`highest` (inclusive) get `share` of the slots."""

    lowest: int
    highest: int
    share: float


@dataclass(frozen=True)
class MixtureShares:
    """The share of the real-word slots each component gets; the broad draw takes the rest."""

    retest: float
    reading: float
    focus_bands: tuple[FocusBand, ...]

    def __post_init__(self) -> None:
        if min(self.retest, self.reading, self.broad) < 0:
            raise ValueError("a share of the validation mixture is below 0, or they exceed 1")

    @property
    def broad(self) -> float:
        return 1 - self.retest - self.reading - sum(band.share for band in self.focus_bands)


def probe_candidates(
    reading: Sequence[ReadingEvidence], quizzes: Sequence[Observation], now: datetime
) -> dict[str, ReadingEvidence]:
    """Use the latest completed outcome, until a subsequent quiz probes that word."""
    last_quiz = {}
    for quiz in quizzes:
        if quiz.is_real_word:
            time, _ = quiz_window(quiz)
            if time <= now and (quiz.word not in last_quiz or time > last_quiz[quiz.word]):
                last_quiz[quiz.word] = time
    latest = {}
    for item in reading:
        if item.outcome == "gloss" or item.available_at > now:
            continue
        previous = latest.get(item.word)
        if previous is None or item.time > previous.time:
            latest[item.word] = item
    return {
        word: item
        for word, item in latest.items()
        if word not in last_quiz or last_quiz[word] < item.time
    }


def retest_candidates(histories: Mapping[str, WordHistory]) -> dict[str, WordHistory]:
    """The words whose last answer is on the three buttons: asked again, they link the scales."""
    return {
        word: history
        for word, history in histories.items()
        if history.last_answer_scale == THREE_BUTTON_SCALE
    }


def delay_band(hours: float) -> str:
    """Delay strata shared by targeted sampling and evaluation."""
    if hours < HOURS_PER_DAY:
        return "under_day"
    if hours < 7 * HOURS_PER_DAY:
        return "one_to_seven_days"
    return "seven_days_or_more"


def _strata(words: Sequence[str], stratum_of: Mapping[str, Hashable]) -> tuple[np.ndarray, ...]:
    """The pool indices of each stratum's words."""
    groups: dict[Hashable, list[int]] = {}
    for index, word in enumerate(words):
        if word in stratum_of:
            groups.setdefault(stratum_of[word], []).append(index)
    return tuple(np.array(indices) for indices in groups.values())


def _balanced(strata: Sequence[np.ndarray], available: np.ndarray) -> tuple[np.ndarray, int]:
    """Uniform over each populated stratum, strata equally weighted; and the populated count."""
    distribution = np.zeros(len(available))
    populated = [indices[available[indices]] for indices in strata]
    populated = [indices for indices in populated if indices.size]
    for indices in populated:
        distribution[indices] = 1 / (len(populated) * len(indices))
    return distribution, len(populated)


class ValidationDraw:
    """Mix the four components over one pool of words (see the module docstring).

    `fresh` marks the pool's never-answered words, `probes` and `retests` hold the words of the
    reading and retest components (probe_candidates, retest_candidates).
    """

    def __init__(
        self,
        words: Sequence[str],
        fresh: np.ndarray,
        ranks: np.ndarray,
        probes: Mapping[str, ReadingEvidence],
        retests: Mapping[str, WordHistory],
        now: datetime,
        shares: MixtureShares,
    ) -> None:
        self.fresh = fresh
        self.ranks = ranks
        self.probes = probes
        self.now = now
        self.shares = shares
        self.reading_strata = _strata(
            words,
            {word: (item.outcome, delay_band(self.hours(item))) for word, item in probes.items()},
        )
        self.retest_strata = _strata(
            words,
            {
                word: (history.last_answer, history.meaning_shown)
                for word, history in retests.items()
            },
        )

    def hours(self, item: ReadingEvidence) -> float:
        return max(0.0, (self.now - item.time).total_seconds() / 3600)

    def focus_distribution(self, available: np.ndarray) -> tuple[np.ndarray, float]:
        """Mixture of per-band uniform draws over fresh words, and the populated bands' share."""
        focus = np.zeros(len(available))
        total = 0.0
        for band in self.shares.focus_bands:
            in_band = (
                available & self.fresh & (self.ranks >= band.lowest) & (self.ranks <= band.highest)
            )
            if in_band.any():
                focus[in_band] += band.share / in_band.sum()
                total += band.share
        return (focus / total if total else focus), total

    def draw(
        self, available: np.ndarray, rank_weights: np.ndarray, generator: np.random.Generator
    ) -> tuple[int, float, dict]:
        """Return a word index, its slot probability, and the record of the draw."""
        broad = np.where(available & self.fresh, rank_weights, 0.0)
        broad_total = float(broad.sum())
        if broad_total:
            broad /= broad_total
        retest, retest_strata = _balanced(self.retest_strata, available)
        reading, reading_strata = _balanced(self.reading_strata, available)
        focus, focus_share = self.focus_distribution(available)
        distributions = {RETEST: retest, READING: reading, FOCUS: focus, BROAD: broad}
        nominal = {
            RETEST: self.shares.retest if retest_strata else 0.0,
            READING: self.shares.reading if reading_strata else 0.0,
            FOCUS: focus_share,
            BROAD: self.shares.broad if broad_total else 0.0,
        }
        total = sum(nominal.values())
        if not total:
            raise ValueError("no available word to draw")
        shares = {name: share / total for name, share in nominal.items()}
        branch = str(generator.choice(list(shares), p=list(shares.values())))
        index = int(generator.choice(len(available), p=distributions[branch]))
        probability = sum(shares[name] * distributions[name][index] for name in shares)
        record: dict = {"branch": branch}
        for name in shares:
            record[f"{name}_share"] = shares[name]
            record[f"{name}_probability"] = float(distributions[name][index])
        record |= {
            "retest_strata": retest_strata,
            "reading_strata": reading_strata,
            "focus_bands": [[b.lowest, b.highest, b.share] for b in self.shares.focus_bands],
        }
        return index, float(probability), record

    def metadata(self, word: str) -> dict:
        """Record the source outcome and delay for the sampled lemma, if it was read."""
        item = self.probes.get(word)
        if item is None:
            return {}
        hours = self.hours(item)
        return {
            "reading_book": item.book,
            "reading_chapter": item.chapter,
            "reading_outcome": item.outcome,
            "reading_time": item.time.isoformat(),
            "hours_since_reading": hours,
            "delay_band": delay_band(hours),
        }
