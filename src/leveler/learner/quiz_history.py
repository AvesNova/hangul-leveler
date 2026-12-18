"""What the observation log says about each real word before a quiz session is drawn.

The general quiz draws from all words and records, per draw, whether the word's meaning was ever
shown, how often it was answered and when. The last answer is the effective one (corrections
applied by the reader), kept with the scale it was given on: "familiar" on three buttons and on
four are different answers.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from leveler.learner.observations import KIND_VOCABULARY_ANSWER, Observation, meaning_was_shown

SECONDS_PER_HOUR = 3600


@dataclass(frozen=True)
class WordHistory:
    """All earlier answers to one real word."""

    answer_count: int
    last_answer: str
    last_answer_scale: str  # the scale `last_answer` is on (observations.ANSWERS_OF_SCALE)
    last_time: datetime
    meaning_shown: (
        bool  # any earlier answer showed the meaning (a self-test; old records: multiple choice)
    )

    def hours_since_last_answer(self, now: datetime) -> float:
        return (now - self.last_time).total_seconds() / SECONDS_PER_HOUR


def word_histories(observations: Iterable[Observation]) -> dict[str, WordHistory]:
    """The history of every real word with at least one vocabulary answer."""
    histories: dict[str, WordHistory] = {}
    for observation in observations:
        if observation.kind != KIND_VOCABULARY_ANSWER or not observation.is_real_word:
            continue
        time = datetime.fromisoformat(observation.time)
        earlier = histories.get(observation.word)
        if earlier is None:
            histories[observation.word] = WordHistory(
                1,
                observation.answer,
                observation.answer_scale,
                time,
                meaning_was_shown(observation),
            )
            continue
        latest = time >= earlier.last_time  # ties: the later line in the log
        histories[observation.word] = WordHistory(
            earlier.answer_count + 1,
            observation.answer if latest else earlier.last_answer,
            observation.answer_scale if latest else earlier.last_answer_scale,
            time if latest else earlier.last_time,
            earlier.meaning_shown or meaning_was_shown(observation),
        )
    return histories
