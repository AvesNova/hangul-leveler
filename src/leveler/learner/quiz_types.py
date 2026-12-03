"""Quiz types as settings: how words are drawn and what is asked after the first answer.

A quiz type is plain data. To change what a quiz does (say, let the general quiz use the
self-test instead of the multiple choice) edit its entry in `QUIZ_TYPES`; the session builder,
the observation records and the phone's screens all follow from it.

Follow-up paths (what comes after the know / not sure / don't know answer):
  none             nothing more
  multiple_choice  pick the meaning among options, then see the answer
  self_test        see the meaning, then rate how well you knew it
A path is drawn per word before the answer, with a probability that may depend on the model's
P(known) of the word; the recorded probability is that of the path taken (SPEC §4).
"""

from __future__ import annotations

from dataclasses import dataclass

from leveler.learner.item_bank import CHECK_VERSION, FORCED_CHOICE_CHECK_VERSION
from leveler.learner.observations import (
    PATH_MULTIPLE_CHOICE,
    PATH_NONE,
    PATH_SELF_TEST,
    PURPOSE_GENERAL,
    PURPOSE_VALIDATION,
)
from leveler.learner.quiz_design import MIXTURE_DESIGN, SMOOTH_DESIGN
from leveler.learner.quiz_repeats import RepeatSetting

# Screens a phone shows for one word, in order (one component each).
SCREEN_ANSWER = "answer"
SCREEN_MULTIPLE_CHOICE = "multiple_choice"
SCREEN_REVEAL = "reveal"
SCREEN_SELF_GRADE = "self_grade"
SCREEN_MADE_UP = "made_up"


@dataclass(frozen=True)
class Draw:
    """How words are drawn: a design from quiz_design.py and its parameters."""

    design: str  # MIXTURE_DESIGN or SMOOTH_DESIGN
    uncertainty_share: float = 0.0  # mixture only: share of probability following p(1 - p)
    checkable_only: bool = False  # draw only words a multiple choice can be built for


@dataclass(frozen=True)
class PathChance:
    """Probability of a follow-up path: base + slope * 4p(1 - p), p = the word's P(known).

    With a slope of 0 it is a plain probability. Whatever the chances leave over is PATH_NONE.
    """

    path: str
    base: float
    slope: float = 0.0

    def probability(self, probability_known: float) -> float:
        return self.base + self.slope * 4 * probability_known * (1 - probability_known)


@dataclass(frozen=True)
class QuizType:
    """One kind of quiz. `purpose` is recorded on every answer (and decides whether the answers
    may be fitted)."""

    purpose: str
    title: str
    draw: Draw
    follow_ups: tuple[PathChance, ...]
    offers_dont_know: bool  # multiple choice has an "I don't know" button (False: forced choice)
    self_grade_after_multiple_choice: bool
    show_made_up_card: bool = False  # tell the learner "that was a made-up word" after the answer
    offers_flag: bool = False  # a flag button on every screen: "this item seems odd"
    offers_learn_later: bool = False  # a star button on every screen: "learn this word later"
    repeats: RepeatSetting | None = None  # ask some words a second time (quiz_repeats.py)
    made_up_share: float = 0.06  # chance that a slot is a made-up word (lowered from 0.17: at equal
    # sample size made-up answers added no precision over real ones; 6% keeps the anchor)
    length_presets: tuple[int, ...] = (20, 40, 80)
    default_length: int = 40

    @property
    def needs_model(self) -> bool:
        """Whether the draw or a follow-up chance depends on the learner model's P(known)."""
        return self.draw.design == MIXTURE_DESIGN or any(c.slope for c in self.follow_ups)

    @property
    def multiple_choice_version(self) -> int:
        return CHECK_VERSION if self.offers_dont_know else FORCED_CHOICE_CHECK_VERSION

    def path_chances(self, probability_known: float, available_paths: frozenset[str]) -> dict:
        """Path -> probability, summing to 1. A path the word cannot take (no multiple choice
        can be built for it, or it has no meaning to show) gets 0; its share goes to PATH_NONE."""
        chances = {
            chance.path: chance.probability(probability_known)
            for chance in self.follow_ups
            if chance.path in available_paths
        }
        chances[PATH_NONE] = max(0.0, 1.0 - sum(chances.values()))
        return chances

    def screens(self, path: str, is_real_word: bool) -> tuple[str, ...]:
        """The screens shown for a word that drew `path`."""
        if not is_real_word:
            return (SCREEN_ANSWER, SCREEN_MADE_UP) if self.show_made_up_card else (SCREEN_ANSWER,)
        if path == PATH_SELF_TEST:
            return (SCREEN_ANSWER, SCREEN_REVEAL, SCREEN_SELF_GRADE)
        if path == PATH_MULTIPLE_CHOICE:
            after = (SCREEN_SELF_GRADE,) if self.self_grade_after_multiple_choice else ()
            return (SCREEN_ANSWER, SCREEN_MULTIPLE_CHOICE, SCREEN_REVEAL, *after)
        return (SCREEN_ANSWER,)


QUIZ_TYPES = {
    PURPOSE_GENERAL: QuizType(
        purpose=PURPOSE_GENERAL,
        title="Quiz",
        draw=Draw(MIXTURE_DESIGN, uncertainty_share=0.75),
        follow_ups=(PathChance(PATH_SELF_TEST, base=0.50), PathChance(PATH_MULTIPLE_CHOICE, 0.10)),
        offers_dont_know=True,
        self_grade_after_multiple_choice=False,
        offers_learn_later=True,
        repeats=RepeatSetting(),
    ),
    PURPOSE_VALIDATION: QuizType(
        purpose=PURPOSE_VALIDATION,
        title="Validation quiz",
        draw=Draw(SMOOTH_DESIGN, checkable_only=True),
        follow_ups=(
            PathChance(PATH_SELF_TEST, base=0.5),
            PathChance(PATH_MULTIPLE_CHOICE, base=0.5),
        ),
        offers_dont_know=False,
        self_grade_after_multiple_choice=False,
        show_made_up_card=True,
        offers_flag=True,
        offers_learn_later=True,
    ),
}
