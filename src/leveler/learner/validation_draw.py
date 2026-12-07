"""Oversample previously read words, balancing reading outcomes and delays."""

from collections.abc import Sequence
from datetime import datetime

import numpy as np

from leveler.learner.observations import Observation, quiz_window
from leveler.learner.reading_evidence import ReadingEvidence

READING_SHARE = 0.75
DESIGN = "validation_reading_mixture"
HOURS_PER_DAY = 24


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
    """Mix a smooth rank draw with a uniform draw over populated reading strata."""

    def __init__(
        self,
        words: Sequence[str],
        broad: np.ndarray,
        probes: dict[str, ReadingEvidence],
        now: datetime,
    ) -> None:
        self.broad = broad
        self.probes = probes
        self.now = now
        groups = {}
        for index, word in enumerate(words):
            item = probes.get(word)
            if item is not None:
                key = (item.outcome, delay_band(self.hours(item)))
                groups.setdefault(key, []).append(index)
        self.groups = tuple(np.array(indices) for indices in groups.values())

    def hours(self, item: ReadingEvidence) -> float:
        return max(0.0, (self.now - item.time).total_seconds() / 3600)

    def draw(
        self, available: np.ndarray, rank_weights: np.ndarray, generator: np.random.Generator
    ) -> tuple[int, float, dict]:
        """Return a word index, its slot probability, and the sampled branch."""
        broad = np.where(available & self.broad, rank_weights, 0.0)
        targeted = np.zeros_like(broad)
        active_groups = [indices[available[indices]] for indices in self.groups]
        active_groups = [indices for indices in active_groups if indices.size]
        for indices in active_groups:
            targeted[indices] = 1 / (len(active_groups) * len(indices))
        broad_total = float(broad.sum())
        if broad_total:
            broad /= broad_total
        share = (READING_SHARE if broad_total else 1.0) if active_groups else 0.0
        is_probe = generator.random() < share
        branch = targeted if is_probe else broad
        index = int(generator.choice(len(branch), p=branch))
        return (
            index,
            float((1 - share) * broad[index] + share * targeted[index]),
            {
                "branch": "reading" if is_probe else "broad",
                "reading_share": share,
                "reading_probability": float(targeted[index]),
                "broad_probability": float(broad[index]),
                "reading_strata": len(active_groups),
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
