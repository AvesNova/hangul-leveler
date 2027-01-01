"""Hand-made quiz answers, and a stand-in for the learner model (synthetic data only)."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from leveler.learner.observations import (
    THREE_BUTTON_SCALE,
    FollowUp,
    MultipleChoice,
    Observation,
)
from leveler.learner.strength_models import Readout


def observation(
    index: int, word: str, tap: str, real: bool, grade=None, check=None, scale=THREE_BUTTON_SCALE
):
    """`check`: an old multiple-choice record, for tests of reading old logs. `scale`: the
    buttons `tap` and `grade` were given on."""
    path = "self_test" if grade else "multiple_choice" if check else "none"
    return Observation(
        id=f"o{index}",
        time="2026-01-01T00:00:00+00:00",
        source="simulation",
        kind="vocabulary_answer",
        word=word,
        part_of_speech=None,
        is_real_word=real,
        answer_scale=scale,
        answer=tap,
        response_ms=None,
        purpose="general",
        selection=None,
        follow_up=FollowUp(path, 0.3, True, check, grade),
        screen_times=None,
    )


def old_choice(version: int, right: bool) -> MultipleChoice:
    """A multiple-choice record as early logs hold it (nothing asks one any more)."""
    options = tuple("abcde"[: 4 if version == 1 else 5])
    return MultipleChoice(version, options, "a", "a" if right else "b", right)


@dataclass(frozen=True)
class RankModel:
    """Stands in for the learner model where a test chooses the chances: a spelling of rank r is
    known with the chance sigmoid(intercept + slope * ln r)."""

    frequency_rank: Callable[[str], int | None]
    intercept: float
    slope: float

    def word_recall(self, spelling: str) -> float | None:
        """None for a spelling without a rank."""
        rank = self.frequency_rank(spelling)
        if rank is None:
            return None
        return 1 / (1 + math.exp(-np.clip(self.intercept + self.slope * math.log(rank), -700, 700)))

    def spelling_readout(self, spellings: Sequence[tuple[str, str]]) -> Readout:
        """Of each (spelling, word class). Known or not is all the evidence leaves open."""
        chances = np.array([self.word_recall(spelling) for spelling, _ in spellings])
        return Readout(chances, chances * (1 - chances))
