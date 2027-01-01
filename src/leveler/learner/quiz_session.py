"""Building a quiz session: draw every word and its follow-up path up front.

`build_session` draws each word with a recorded selection probability (quiz_design.py), then the
word's follow-up path with a recorded path probability (quiz_types.py), and lists the screens the
phone shows. The app only displays the plan and posts the answers back (quiz_answers.py); all
model-side logic lives in these modules, not in the app.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from leveler.learner import quiz_design as design
from leveler.learner import validation_draw
from leveler.learner.class_model import Readout
from leveler.learner.current_strength import StrengthLearner
from leveler.learner.item_bank import Bank, Item
from leveler.learner.model import LearnerModel
from leveler.learner.observations import (
    PATH_NONE,
    PATH_SELF_TEST,
    Observation,
    Selection,
)
from leveler.learner.quiz_history import WordHistory, word_histories
from leveler.learner.quiz_plan import (
    PlannedFollowUp,
    PlannedItem,
    SessionPlan,
)
from leveler.learner.quiz_types import QuizType
from leveler.learner.reading_evidence import ReadingEvidence
from leveler.text.lexicon.words import WordIndex

QUIZ_SOURCE = "quiz_app_v1"
MADE_UP_PROBABILITY_KNOWN = 0.0  # made-up words are never known
# What the logged `recall` of a draw is a forecast of. Draws logged as "shared_continuous_strength"
# are of the three buttons' Know then Match; these of the top one of the four buttons.
PREDICTION_MODEL = "shared_continuous_strength_four_buttons"


@dataclass(frozen=True)
class QuizBank:
    """Everything the session builder draws from."""

    # real words of the quiz pool: rank <= 100,000, and a spelling that only one word has
    items: list[Item]
    made_up: list[dict]  # word, pos, base, base_rank

    @classmethod
    def from_bank(cls, bank: Bank, words: WordIndex) -> QuizBank:
        """The quiz shows a spelling alone, so one that several words share is not in its pool: an
        answer to it would be about no word in particular."""
        items = [
            item
            for item in bank.items
            if design.band_of(item.rank) >= 0 and not words.is_shared(item.word)
        ]
        return cls(items, bank.pseudos)


def build_session(
    quiz_type: QuizType,
    quiz_bank: QuizBank,
    history: Sequence[Observation],
    model: LearnerModel | StrengthLearner | None,
    generator: np.random.Generator,
    length: int | None = None,
    now: datetime | None = None,
    reading: Sequence[ReadingEvidence] = (),
    kept_out: Collection[str] = frozenset(),
) -> SessionPlan:
    """Plan a session of `length` items (default: the type's usual size).

    `history` is the whole observation log (any purpose): its words leave the pool of a type
    whose draw does not include answered words (the validation mixture brings back those of its
    retest and reading components), and every real word's selection records its history.
    `model` is needed when the type's draw or follow-up chances depend on theta.
    `kept_out` are words that are in no quiz type's pool (the words the study blocks have in hand:
    a quiz showing of one would be an exposure that its card's schedule knows nothing of).

    Each slot is, in turn: a made-up word with probability `made_up_share`, else a real word drawn
    without replacement from the pool. Every recorded selection probability multiplies the chance
    of the slot being a real word.
    """
    if quiz_type.needs_model and model is None:
        raise ValueError(f"the {quiz_type.purpose} quiz needs a learner model")
    length = quiz_type.default_length if length is None else length
    now = now or datetime.now(UTC)
    histories = word_histories(history)
    answered = {o.word for o in history}
    draw_setting = quiz_type.draw
    bank_items = [item for item in quiz_bank.items if item.word not in kept_out]
    validation = None
    if draw_setting.mixture is not None:
        probes = validation_draw.probe_candidates(reading, history, now)
        retests = validation_draw.retest_candidates(histories)
        items = [
            item
            for item in bank_items
            if item.gloss
            and (item.word not in answered or item.word in probes or item.word in retests)
        ]
        validation = validation_draw.ValidationDraw(
            [item.word for item in items],
            np.array([item.word not in answered for item in items], dtype=bool),
            np.array([item.rank for item in items]),
            probes,
            retests,
            now,
            draw_setting.mixture,
        )
    else:
        items = [
            item
            for item in bank_items
            if draw_setting.pool_includes_answered or item.word not in answered
        ]
    made_up = [m for m in quiz_bank.made_up if m["word"] not in answered]
    available = np.ones(len(items), dtype=bool)
    rank_weights = design.smooth_rank_weights(
        np.array([i.rank for i in items]), draw_setting.rank_target
    )
    recall = recall_sd = None
    if model is not None:
        readout = _readout(model, items)
        recall, recall_sd = readout.recall, np.sqrt(readout.recall_variance)
    planned: list[PlannedItem] = []
    for _ in range(length):
        made_up_share = quiz_type.made_up_share if made_up else 0.0
        if made_up_share and generator.random() < made_up_share:
            planned.append(_made_up_item(quiz_type, made_up, generator))
            continue
        if not available.any():
            raise ValueError("the pool has too few words left for this session")
        remaining = int(available.sum())
        extra_parameters = {}
        if validation is not None:
            index, weight, extra_parameters = validation.draw(available, rank_weights, generator)
            extra_parameters.update(validation.metadata(items[index].word))
        elif draw_setting.design == design.UNCERTAINTY_FLOOR_DESIGN:
            weights = design.uncertainty_floor_weights(
                recall_sd, rank_weights, available, draw_setting.uncertainty_share
            )
            index, weight = design.draw(weights, generator)
        else:
            weights = design.normalised_weights(rank_weights, available)
            index, weight = design.draw(weights, generator)
        available[index] = False
        word_recall = None if recall is None else float(recall[index])
        parameters = _drawn_parameters(
            quiz_type,
            remaining,
            histories.get(items[index].word),
            now,
            word_recall,
            None if recall_sd is None else float(recall_sd[index]),
        )
        if isinstance(model, StrengthLearner):
            parameters["prediction_model"] = PREDICTION_MODEL
        selection = Selection(
            validation_draw.DESIGN if validation else draw_setting.design,
            parameters | extra_parameters | {"made_up_share": made_up_share},
            (1 - made_up_share) * weight,
        )
        planned.append(_real_item(quiz_type, items[index], selection, word_recall, generator))
    suffix = f"{int(generator.integers(16**4)):04x}"
    return SessionPlan(
        session_id=f"s{now:%Y%m%dT%H%M%S}-{suffix}",
        purpose=quiz_type.purpose,
        created=now.isoformat(timespec="milliseconds"),
        items=tuple(planned),
    )


def _draw_path(chances: dict[str, float], generator: np.random.Generator) -> tuple[str, float]:
    """A path drawn with the given probabilities, and the probability it had."""
    paths = list(chances)
    path = paths[int(generator.choice(len(paths), p=[chances[p] for p in paths]))]
    return path, chances[path]


def _made_up_item(
    quiz_type: QuizType, made_up: list[dict], generator: np.random.Generator
) -> PlannedItem:
    """Draw a made-up word uniformly from those left, and remove it from the list.

    It draws a follow-up path like any word (theta = 0) but gets no follow-up screen: it has
    no meaning to show, and the quiz never says which words were made up.
    """
    remaining = len(made_up)
    chosen = made_up.pop(int(generator.integers(remaining)))
    selection = Selection(
        design.MADE_UP_DESIGN,
        {"made_up_share": quiz_type.made_up_share, "remaining_made_up": remaining},
        quiz_type.made_up_share / remaining,
    )
    every_path = frozenset({PATH_SELF_TEST})
    path, probability = _draw_path(
        quiz_type.path_chances(MADE_UP_PROBABILITY_KNOWN, every_path), generator
    )
    follow_up = PlannedFollowUp(path, probability, quiz_type.screens(path, False), None)
    return PlannedItem(chosen["word"], False, None, chosen["base"], selection, follow_up)


def _readout(model: LearnerModel | StrengthLearner, items: list[Item]) -> Readout:
    return model.spelling_readout([(item.word, item.pos) for item in items])


def _drawn_parameters(
    quiz_type: QuizType,
    remaining: int,
    history: WordHistory | None,
    now: datetime,
    recall: float | None,
    recall_sd: float | None,
) -> dict:
    """The settings of a real word's draw, recorded in its selection, with what the log said of
    the word's earlier answers. The uncertainty design adds the word's theta and sd."""
    setting = quiz_type.draw
    parameters: dict = {
        "meaning_shown_before": history is not None and history.meaning_shown,
        "earlier_answer_count": 0 if history is None else history.answer_count,
        "hours_since_last_answer": None
        if history is None
        else history.hours_since_last_answer(now),
        "last_answer": None if history is None else history.last_answer,
        "last_answer_scale": None if history is None else history.last_answer_scale,
    }
    if setting.design == design.UNCERTAINTY_FLOOR_DESIGN:
        parameters |= {
            "recall": recall,
            "recall_sd": recall_sd,
            "uncertainty_share": setting.uncertainty_share,
            "floor_design": design.SMOOTH_DESIGN,
            "floor": setting.rank_target.parameters(),
        }
    else:
        parameters |= setting.rank_target.parameters()
    return parameters | {"made_up_share": quiz_type.made_up_share, "remaining_pool": remaining}


def _real_item(
    quiz_type: QuizType,
    item: Item,
    selection: Selection,
    recall: float | None,
    generator: np.random.Generator,
) -> PlannedItem:
    available_paths = frozenset([PATH_SELF_TEST] if item.gloss else [])
    chances = quiz_type.path_chances(recall or 0.0, available_paths)
    path, probability = _draw_path(chances, generator)
    meaning = item.gloss if path != PATH_NONE else None
    follow_up = PlannedFollowUp(path, probability, quiz_type.screens(path, True), meaning)
    return PlannedItem(item.word, True, item.pos, None, selection, follow_up)


def load_quiz_bank(lexicon_path: Path, data_dir: Path, cache_path: Path) -> QuizBank:
    """The item bank (built once, cached) from the lexicon and the private data directory."""
    from leveler.learner.item_bank import load_or_build

    bank = load_or_build(lexicon_path, data_dir, cache_path)
    return QuizBank.from_bank(bank, WordIndex.load(data_dir))
