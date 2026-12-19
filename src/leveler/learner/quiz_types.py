"""Quiz types as settings: how words are drawn and what is asked after the first answer.

A quiz type is plain data. To change what a quiz does (say, let the general quiz use the
self-test instead of no follow-up) edit its entry in `QUIZ_TYPES`; the session builder,
the observation records and the phone's screens all follow from it.

Every item is the one pattern of the app: the word with the four answers (unknown / familiar /
guess / known), and for some items the meaning with a second tap (unknown / known).

Follow-up paths (what comes after the first tap):
  none             nothing more
  self_test        the reveal: see the meaning and tap unknown or known
A path is drawn per word before the answer, with a probability that may depend on the model's
theta of the word; the recorded probability is that of the path taken (SPEC §4).
"""

from __future__ import annotations

from dataclasses import dataclass

from leveler.learner.observations import (
    PATH_NONE,
    PATH_SELF_TEST,
    PURPOSE_GENERAL,
    PURPOSE_VALIDATION,
)
from leveler.learner.quiz_design import (
    FLAT_RANK_TARGET,
    SMOOTH_DESIGN,
    SMOOTH_TARGET,
    UNCERTAINTY_FLOOR_DESIGN,
    SmoothRankTarget,
)
from leveler.learner.validation_draw import FocusBand, MixtureShares

# Screens a phone shows for one word, in order (one component each).
SCREEN_ANSWER = "answer"  # the word and the four answers: the first tap
SCREEN_REVEAL = "reveal"  # the meaning and unknown / known: the second tap
SCREEN_MADE_UP = "made_up"
# The screens of an item, by whether it has a reveal. The reader's word block shows the same.
SCREENS_WITH_REVEAL = (SCREEN_ANSWER, SCREEN_REVEAL)
SCREENS_WITHOUT_REVEAL = (SCREEN_ANSWER,)


@dataclass(frozen=True)
class Draw:
    """How words are drawn: a design from quiz_design.py and its parameters."""

    design: str  # UNCERTAINTY_FLOOR_DESIGN or SMOOTH_DESIGN
    rank_target: SmoothRankTarget = SMOOTH_TARGET  # the smooth design's target; the floor's
    uncertainty_share: float = 0.0  # uncertainty design only: share following the sd of theta
    pool_includes_answered: bool = False  # words answered before stay in the pool
    mixture: MixtureShares | None = None  # the validation mixture's shares (validation_draw.py)


@dataclass(frozen=True)
class PathChance:
    """Probability of a follow-up path: base + slope * 4p(1 - p), p = the word's theta.

    With a slope of 0 it is a plain probability. Whatever the chances leave over is PATH_NONE.
    """

    path: str
    base: float
    slope: float = 0.0

    def probability(self, recall: float) -> float:
        return self.base + self.slope * 4 * recall * (1 - recall)


@dataclass(frozen=True)
class QuizType:
    """One kind of quiz. `purpose` is recorded on every answer (and decides whether the answers
    may be fitted)."""

    purpose: str
    title: str
    draw: Draw
    follow_ups: tuple[PathChance, ...]
    show_made_up_card: bool = False  # tell the learner "that was a made-up word" after the answer
    offers_flag: bool = False  # a flag button on every screen: "this item seems odd"
    offers_learn_later: bool = False  # a star button on every screen: "learn this word later"
    made_up_share: float = 0.06  # chance that a slot is a made-up word (lowered from 0.17: at equal
    # sample size made-up answers added no precision over real ones; 6% keeps the anchor)
    length_presets: tuple[int, ...] = (20, 40, 80)
    default_length: int = 40

    @property
    def needs_model(self) -> bool:
        """Whether the draw or a follow-up chance depends on the learner model's theta."""
        return self.draw.design == UNCERTAINTY_FLOOR_DESIGN or any(c.slope for c in self.follow_ups)

    def path_chances(self, recall: float, available_paths: frozenset[str]) -> dict:
        """Path -> probability, summing to 1. A path the word cannot take (it has no meaning to
        show) gets 0; its share goes to PATH_NONE."""
        chances = {
            chance.path: chance.probability(recall)
            for chance in self.follow_ups
            if chance.path in available_paths
        }
        chances[PATH_NONE] = max(0.0, 1.0 - sum(chances.values()))
        return chances

    def screens(self, path: str, is_real_word: bool) -> tuple[str, ...]:
        """The screens shown for a word that drew `path`."""
        if not is_real_word:
            return (SCREEN_ANSWER, SCREEN_MADE_UP) if self.show_made_up_card else (SCREEN_ANSWER,)
        return SCREENS_WITH_REVEAL if path == PATH_SELF_TEST else SCREENS_WITHOUT_REVEAL


QUIZ_TYPES = {
    PURPOSE_GENERAL: QuizType(
        purpose=PURPOSE_GENERAL,
        title="Quiz",
        draw=Draw(
            UNCERTAINTY_FLOOR_DESIGN,
            rank_target=FLAT_RANK_TARGET,
            uncertainty_share=0.75,
            pool_includes_answered=True,
        ),
        follow_ups=(PathChance(PATH_SELF_TEST, base=0.50),),
        offers_learn_later=True,
    ),
    PURPOSE_VALIDATION: QuizType(
        purpose=PURPOSE_VALIDATION,
        title="Validation quiz",
        draw=Draw(
            SMOOTH_DESIGN,
            # docs/validation_plan.md. Half to words read: what a reading outcome says about
            # a later quiz answer, by outcome and delay, is what the answers so far say least
            # about. A tenth to words answered on the old buttons (the first batch tied the two
            # scales; a retest still retires an old answer). The focus bands are the ranks
            # where this learner's answers are most mixed: the middle answers (familiar, guess)
            # are the rarest and are given there most.
            mixture=MixtureShares(
                retest=0.10,
                reading=0.50,
                focus_bands=(FocusBand(500, 1_999, 0.12), FocusBand(2_000, 4_999, 0.08)),
            ),
        ),
        follow_ups=(PathChance(PATH_SELF_TEST, base=1.0),),
        offers_flag=True,
        offers_learn_later=True,
    ),
}
