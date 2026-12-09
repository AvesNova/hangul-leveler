"""The validation draw: a three-part mixture of reading probes, focus rank bands and a broad draw.

Each slot first picks a component, then a word from it:
  focus    words uniform within rank bands where the learner model needs information
           (`FocusBand.share` each, taken off the top), so a band's words are over-represented
           without the session looking like a test of that band;
  reading  of the rest, `READING_SHARE` goes to words read earlier, balanced over
           (outcome, delay) strata;
  broad    and the remainder follows the smooth rank target over unanswered words.
A component with no available word is dropped (its share goes to the others: focus to the rest,
reading to broad and vice versa).
The recorded slot probability is the exact mixture sum, so words can be reweighted later.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from leveler.learner.observations import Observation, quiz_window
from leveler.learner.reading_evidence import ReadingEvidence

READING_SHARE = 0.75
DESIGN = "validation_mixture"
HOURS_PER_DAY = 24


@dataclass(frozen=True)
class FocusBand:
    """Ranks `lowest`..`highest` (inclusive) get `share` of the slots, before rescaling."""

    lowest: int
    highest: int
    share: float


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


def delay_band(hours: float) -> str:
    """Delay strata shared by targeted sampling and evaluation."""
    if hours < HOURS_PER_DAY:
        return "under_day"
    if hours < 7 * HOURS_PER_DAY:
        return "one_to_seven_days"
    return "seven_days_or_more"


class ValidationDraw:
    """Mix reading probes, focus-band words and a smooth rank draw (see the module docstring)."""

    def __init__(
        self,
        words: Sequence[str],
        broad: np.ndarray,
        probes: dict[str, ReadingEvidence],
        now: datetime,
        ranks: np.ndarray,
        focus_bands: Sequence[FocusBand] = (),
    ) -> None:
        self.broad = broad
        self.probes = probes
        self.now = now
        self.ranks = ranks
        self.focus_bands = tuple(focus_bands)
        if sum(band.share for band in self.focus_bands) > 1:
            raise ValueError("the focus shares exceed 1")
        groups = {}
        for index, word in enumerate(words):
            item = probes.get(word)
            if item is not None:
                key = (item.outcome, delay_band(self.hours(item)))
                groups.setdefault(key, []).append(index)
        self.groups = tuple(np.array(indices) for indices in groups.values())

    def hours(self, item: ReadingEvidence) -> float:
        return max(0.0, (self.now - item.time).total_seconds() / 3600)

    def reading_distribution(self, available: np.ndarray) -> tuple[np.ndarray, int]:
        """Uniform over each populated stratum, strata equally weighted; and the stratum count."""
        targeted = np.zeros(len(available))
        active = [indices[available[indices]] for indices in self.groups]
        active = [indices for indices in active if indices.size]
        for indices in active:
            targeted[indices] = 1 / (len(active) * len(indices))
        return targeted, len(active)

    def focus_distribution(self, available: np.ndarray) -> tuple[np.ndarray, float]:
        """Mixture of per-band uniform draws over unanswered words, and the bands' total share."""
        focus = np.zeros(len(available))
        total = 0.0
        for band in self.focus_bands:
            in_band = (
                available & self.broad & (self.ranks >= band.lowest) & (self.ranks <= band.highest)
            )
            if in_band.any():
                focus[in_band] += band.share / in_band.sum()
                total += band.share
        return (focus / total if total else focus), total

    def draw(
        self, available: np.ndarray, rank_weights: np.ndarray, generator: np.random.Generator
    ) -> tuple[int, float, dict]:
        """Return a word index, its slot probability, and the sampled component."""
        broad = np.where(available & self.broad, rank_weights, 0.0)
        broad_total = float(broad.sum())
        if broad_total:
            broad /= broad_total
        reading, strata = self.reading_distribution(available)
        focus, focus_share = self.focus_distribution(available)
        if not (broad_total or strata):
            raise ValueError("no available word to draw")
        reading_part = (READING_SHARE if broad_total else 1.0) if strata else 0.0
        shares = {
            "reading": (1 - focus_share) * reading_part,
            "focus": focus_share,
            "broad": (1 - focus_share) * (1 - reading_part),
        }
        distributions = {"reading": reading, "focus": focus, "broad": broad}
        branch = str(generator.choice(list(shares), p=list(shares.values())))
        index = int(generator.choice(len(available), p=distributions[branch]))
        probability = sum(shares[name] * distributions[name][index] for name in shares)
        return (
            index,
            float(probability),
            {
                "branch": branch,
                "reading_share": shares["reading"],
                "focus_share": shares["focus"],
                "broad_share": shares["broad"],
                "reading_probability": float(reading[index]),
                "focus_probability": float(focus[index]),
                "broad_probability": float(broad[index]),
                "reading_strata": strata,
                "focus_bands": [[b.lowest, b.highest, b.share] for b in self.focus_bands],
            },
        )

    def metadata(self, word: str) -> dict:
        """Record the source outcome and delay for the sampled lemma, if eligible."""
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
