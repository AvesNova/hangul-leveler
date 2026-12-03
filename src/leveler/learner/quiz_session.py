"""Building a quiz session: draw every word and its follow-up path up front.

`build_session` draws each word with a recorded selection probability (quiz_design.py), then the
word's follow-up path with a recorded path probability (quiz_types.py), and lists the screens the
phone shows. The app only displays the plan and posts the answers back (quiz_answers.py); all
model-side logic lives in these modules, not in the app.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from leveler.learner import quiz_design as design
from leveler.learner.item_bank import Bank, Item, MeaningOptions
from leveler.learner.model import LearnerModel
from leveler.learner.observations import (
    PATH_MULTIPLE_CHOICE,
    PATH_NONE,
    PATH_SELF_TEST,
    Selection,
)
from leveler.learner.quiz_plan import (
    PlannedFollowUp,
    PlannedItem,
    PlannedMultipleChoice,
    SessionPlan,
)
from leveler.learner.quiz_repeats import (
    REPEAT_DESIGN,
    RepeatCandidate,
    RepeatSetting,
    gap_hours,
    repeat_probabilities,
)
from leveler.learner.quiz_types import QuizType

QUIZ_SOURCE = "quiz_app_v1"
MADE_UP_PROBABILITY_KNOWN = 0.0  # made-up words are never known


@dataclass(frozen=True)
class QuizBank:
    """Everything the session builder draws from."""

    items: list[Item]  # real words of the quiz pool (rank <= 100,000)
    made_up: list[dict]  # word, pos, base, base_rank
    options: MeaningOptions
    checkable: frozenset[str]  # words a multiple choice can be built for

    @classmethod
    def from_bank(cls, bank: Bank, options: MeaningOptions) -> QuizBank:
        items = [i for i in bank.items if design.band_of(i.rank) >= 0]
        return cls(items, bank.pseudos, options, design.checkable_words(items, options))


def build_session(
    quiz_type: QuizType,
    quiz_bank: QuizBank,
    answered_words: Iterable[str],
    model: LearnerModel | None,
    generator: np.random.Generator,
    length: int | None = None,
    now: datetime | None = None,
    repeat_candidates: Sequence[RepeatCandidate] = (),
) -> SessionPlan:
    """Plan a session of `length` items (default: the type's usual size).

    `answered_words`: every word ever answered (any purpose); none is asked again by the normal
    draw. `repeat_candidates` (quiz_repeats.py) are the words a type with `repeats` may ask a
    second time. `model` is needed when the type's draw or follow-up chances depend on P(known).

    Each slot is, in turn: a made-up word with probability `made_up_share`; else, if the type
    repeats and the repeat pool has words, a repeat with probability `repeats.share`; else a normal
    draw. Every recorded selection probability multiplies the chances of the slot types it passed.
    """
    if quiz_type.needs_model and model is None:
        raise ValueError(f"the {quiz_type.purpose} quiz needs a learner model")
    length = quiz_type.default_length if length is None else length
    answered = set(answered_words)
    items = [
        i
        for i in quiz_bank.items
        if i.word not in answered
        and (not quiz_type.draw.checkable_only or i.word in quiz_bank.checkable)
    ]
    made_up = [m for m in quiz_bank.made_up if m["word"] not in answered]
    item_of = {i.word: i for i in quiz_bank.items}
    pool = [c for c in repeat_candidates if c.word in item_of] if quiz_type.repeats else []
    band_index = np.array([design.band_of(i.rank) for i in items], dtype=int)
    available = np.ones(len(items), dtype=bool)
    smooth_weights = None
    if quiz_type.draw.design == design.SMOOTH_DESIGN:
        smooth_weights = design.smooth_rank_weights(np.array([i.rank for i in items]))
    probability_known = None if model is None else _probabilities(model, items)
    now = now or datetime.now(UTC)
    planned: list[PlannedItem] = []
    for _ in range(length):
        if made_up and generator.random() < quiz_type.made_up_share:
            planned.append(_made_up_item(quiz_type, made_up, generator))
            continue
        repeat_share = quiz_type.repeats.share if pool else 0.0
        if repeat_share and generator.random() < repeat_share:
            planned.append(_repeat_item(quiz_type, pool, item_of, model, quiz_bank, now, generator))
            continue
        if not available.any():
            raise ValueError("the pool has too few words left for this session")
        if quiz_type.draw.design == design.MIXTURE_DESIGN:
            weights = design.mixture_weights(
                probability_known, band_index, available, quiz_type.draw.uncertainty_share
            )
        else:
            weights = design.normalised_weights(smooth_weights, available)
        remaining = int(available.sum())
        index, weight = design.draw(weights, generator)
        available[index] = False
        known = None if probability_known is None else float(probability_known[index])
        selection = _drawn_selection(quiz_type, weight, remaining, known, repeat_share)
        planned.append(_real_item(quiz_type, items[index], selection, known, quiz_bank, generator))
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

    It draws a follow-up path like any word (P(known) = 0) but gets no follow-up screens, only
    the "that was a made-up word" card when the quiz type shows it.
    """
    remaining = len(made_up)
    chosen = made_up.pop(int(generator.integers(remaining)))
    selection = Selection(
        design.MADE_UP_DESIGN,
        {"made_up_share": quiz_type.made_up_share, "remaining_made_up": remaining},
        quiz_type.made_up_share / remaining,
    )
    every_path = frozenset({PATH_MULTIPLE_CHOICE, PATH_SELF_TEST})
    path, probability = _draw_path(
        quiz_type.path_chances(MADE_UP_PROBABILITY_KNOWN, every_path), generator
    )
    follow_up = PlannedFollowUp(path, probability, quiz_type.screens(path, False), None, None)
    return PlannedItem(chosen["word"], False, None, chosen["base"], selection, follow_up)


def _probabilities(model: LearnerModel, items: list[Item]) -> np.ndarray:
    return model.probabilities(
        [i.word for i in items], [model.source.features(i.word) for i in items]
    )


def _drawn_selection(
    quiz_type: QuizType,
    weight: float,
    remaining: int,
    probability_known: float | None,
    repeat_share: float,
) -> Selection:
    """The selection of a normal (never answered) real word. `repeat_share` is the chance the
    slot had of being a repeat: 0 when the pool was empty (or the type has no repeats), so the
    probability stays exact; it is recorded only for types that repeat."""
    if quiz_type.draw.design == design.SMOOTH_DESIGN:
        parameters = design.SMOOTH_TARGET.parameters()
    else:
        parameters = {"rank_bands": design.RANK_BANDS}
    if quiz_type.draw.design == design.MIXTURE_DESIGN:
        share = quiz_type.draw.uncertainty_share
        parameters |= {
            "uncertainty_share": share,
            "band_share": 1 - share,
            "probability_known": probability_known,
        }
    parameters |= {"made_up_share": quiz_type.made_up_share, "remaining_pool": remaining}
    slot_chance = 1 - quiz_type.made_up_share
    if quiz_type.repeats:
        parameters["repeat_share"] = repeat_share
        slot_chance *= 1 - repeat_share
    return Selection(quiz_type.draw.design, parameters, slot_chance * weight)


def _repeat_item(
    quiz_type: QuizType,
    pool: list[RepeatCandidate],
    item_of: dict[str, Item],
    model: LearnerModel | None,
    quiz_bank: QuizBank,
    now: datetime,
    generator: np.random.Generator,
) -> PlannedItem:
    """Draw a repeat from the pool by the weight of its last answer, and remove it from the pool.

    Probability = (1 - made_up_share) * repeat share * the word's weight over the pool's total.
    """
    setting: RepeatSetting = quiz_type.repeats
    probabilities = repeat_probabilities(pool, setting)
    index, within_pool = design.draw(probabilities, generator)
    remaining = len(pool)
    candidate = pool.pop(index)
    item = item_of[candidate.word]
    known = None if model is None else float(_probabilities(model, [item])[0])
    parameters = {
        "answer_weights": dict(setting.answer_weights),
        "repeat_share": setting.share,
        "made_up_share": quiz_type.made_up_share,
        "minimum_gap_hours": setting.minimum_gap_hours,
        "remaining_repeat_pool": remaining,
        "previous_observation_id": candidate.previous_observation_id,
        "previous_answer": candidate.previous_answer,
        "gap_hours": gap_hours(candidate, now),
        "probability_known": known,
    }
    probability = (1 - quiz_type.made_up_share) * setting.share * within_pool
    selection = Selection(REPEAT_DESIGN, parameters, probability)
    return _real_item(quiz_type, item, selection, known, quiz_bank, generator)


def _real_item(
    quiz_type: QuizType,
    item: Item,
    selection: Selection,
    probability_known: float | None,
    quiz_bank: QuizBank,
    generator: np.random.Generator,
) -> PlannedItem:
    available_paths = frozenset(
        ([PATH_MULTIPLE_CHOICE] if item.word in quiz_bank.checkable else [])
        + ([PATH_SELF_TEST] if item.gloss else [])
    )
    chances = quiz_type.path_chances(probability_known or 0.0, available_paths)
    path, probability = _draw_path(chances, generator)
    choice = None
    if path == PATH_MULTIPLE_CHOICE:
        options = quiz_bank.options.build(item)
        if options is None:
            raise RuntimeError(f"no multiple choice could be built for {item.word!r}")
        choice = PlannedMultipleChoice(
            quiz_type.multiple_choice_version,
            tuple(options),
            item.gloss,
            quiz_type.offers_dont_know,
        )
    meaning = item.gloss if path != PATH_NONE else None
    follow_up = PlannedFollowUp(path, probability, quiz_type.screens(path, True), choice, meaning)
    return PlannedItem(item.word, True, item.pos, None, selection, follow_up)


def load_quiz_bank(lexicon_path: Path, data_dir: Path, cache_path: Path, seed: int = 0) -> QuizBank:
    """The item bank (built once, cached), with multiple-choice options from the KRDict facts and
    relations in the private data directory. `seed` fixes which words count as checkable."""
    from leveler.learner.current import DEFAULT_FACTS
    from leveler.learner.item_bank import load_or_build, load_relations, topics_from_facts

    bank = load_or_build(lexicon_path, data_dir, cache_path)
    facts = json.loads(DEFAULT_FACTS.read_text(encoding="utf-8")) if DEFAULT_FACTS.exists() else {}
    options = MeaningOptions(
        bank.items, random.Random(seed), topics_from_facts(facts), load_relations(data_dir)
    )
    return QuizBank.from_bank(bank, options)
