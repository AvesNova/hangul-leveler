"""The repeat batch of the general quiz: asking some words a second time, to measure how much a
word's recognition probability varies from one answer to the next (SPEC §4).

Repeat pool (`repeat_candidates`): real words answered before, whose every answer so far had the
follow-up path "none" (the meaning was never shown or checked, so nothing could have been learned
from the quiz itself), and whose last answer is at least `minimum_gap_hours` old. The last answer
is the effective one (corrections applied). A word already asked by this design (a repeat) is no
longer in the pool, so the batch repeats each word at most once, across sessions. A word is drawn
with probability proportional to the weight of its last answer (unsure counts most: that is where
the answer is least settled), without replacement within a session.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from leveler.learner.observations import PATH_NONE, Observation

REPEAT_DESIGN = "repeat_unrevealed_by_last_answer"
SECONDS_PER_HOUR = 3600


@dataclass(frozen=True)
class RepeatSetting:
    """How a quiz type repeats words.

    share                chance that a slot (not made-up) is a repeat, while the pool has words
    minimum_gap_hours    a word is repeatable only this long after its last answer
    answer_weights       (answer, weight) of the word's last answer; an answer not listed weighs 0
    """

    share: float = 0.5
    minimum_gap_hours: float = 12.0
    answer_weights: tuple[tuple[str, float], ...] = (
        ("unsure", 4.0),
        ("know", 1.0),
        ("dont_know", 1.0),
        ("looks_made_up", 1.0),
    )

    def weight_of(self, answer: str) -> float:
        return dict(self.answer_weights).get(answer, 0.0)


@dataclass(frozen=True)
class RepeatCandidate:
    """A word that may be repeated, with its last answer."""

    word: str
    previous_observation_id: str
    previous_answer: str
    previous_time: datetime


def repeat_candidates(
    history: Iterable[Observation], setting: RepeatSetting, now: datetime
) -> list[RepeatCandidate]:
    """The repeat pool as of `now`, in order of first appearance in `history`."""
    answers: dict[str, list[Observation]] = defaultdict(list)
    for observation in history:
        answers[observation.word].append(observation)
    candidates = []
    for word, word_answers in answers.items():
        last = max(word_answers, key=lambda o: datetime.fromisoformat(o.time))  # ties: file order
        gap_hours = (now - datetime.fromisoformat(last.time)).total_seconds() / SECONDS_PER_HOUR
        eligible = (
            not any(_is_repeat(o) for o in word_answers)
            and all(o.is_real_word and o.follow_up.path == PATH_NONE for o in word_answers)
            and gap_hours >= setting.minimum_gap_hours
            and setting.weight_of(last.answer) > 0
        )
        if eligible:
            candidates.append(
                RepeatCandidate(word, last.id, last.answer, datetime.fromisoformat(last.time))
            )
    return candidates


def _is_repeat(observation: Observation) -> bool:
    return observation.selection is not None and observation.selection.design == REPEAT_DESIGN


def repeat_probabilities(candidates: list[RepeatCandidate], setting: RepeatSetting) -> np.ndarray:
    """Draw probability of each candidate within the pool (sums to 1)."""
    weights = np.array([setting.weight_of(c.previous_answer) for c in candidates])
    return weights / weights.sum()


def gap_hours(candidate: RepeatCandidate, now: datetime) -> float:
    return (now - candidate.previous_time).total_seconds() / SECONDS_PER_HOUR
