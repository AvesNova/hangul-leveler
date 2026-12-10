"""Forecast occasions and time-ordered evidence shared by comparison models."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from leveler.learner.observations import (
    ANSWERS,
    MATCH_GRADES,
    PURPOSE_VALIDATION,
    Observation,
    meaning_was_shown,
    quiz_window,
)
from leveler.learner.quiz_types import SCREEN_REVEAL
from leveler.learner.reading_evidence import ReadingEvidence
from leveler.learner.validation_draw import delay_band

READING = "reading"
QUIZ = "quiz"
CHANNELS = (READING, QUIZ)
HISTORY_MODES = {"joint": CHANNELS, "reading-only": (READING,), "quiz-only": (QUIZ,)}
# Each group is one categorical emission. The after_* groups are the reveal question asked after
# that first answer: match or miss after know, recognized or not after familiar or new.
# Reading outcomes are split by the word's appearance number in its scoring window (a chapter, see
# reading_evidence): a chapter is scored before any taps in it, so the outcomes of the word's
# earlier appearances there are unknown. The readouts of later appearances are tied to the first
# one through a fitted curve (see strength_models), so the data decides how much easier a repeat
# is, averaged over the unknown earlier outcomes. Appearances past the last group use its readout.
MAX_APPEARANCE = 32
READING_GROUPS = tuple(f"reading_{number}" for number in range(1, MAX_APPEARANCE + 1))
READING_FIRST = READING_GROUPS[0]
GROUPS = {
    **{group: ("tap", "no_tap") for group in READING_GROUPS},
    "first": ANSWERS,
    "after_know": ("miss", "match"),
    "after_familiar": ("unrecognized", "recognized"),
    "after_new": ("unrecognized", "recognized"),
}
EMISSIONS = tuple((group, value) for group, values in GROUPS.items() for value in values)
EMISSION_INDEX = {key: index for index, key in enumerate(EMISSIONS)}
READING_FEATURES = tuple(
    (READING, group, outcome) for group in READING_GROUPS for outcome in GROUPS[group]
) + ((READING, "exposure", "gloss"),)
QUIZ_FEATURES = tuple((QUIZ, group, value) for group, value in EMISSIONS if group != READING) + (
    (QUIZ, "exposure", "reveal"),
)


@dataclass(frozen=True)
class Occasion:
    word: str
    channel: str
    at: datetime
    available_at: datetime
    result: bool | None
    emissions: tuple[tuple[str, str], ...]
    passage: str | None = None
    validation_branch: str | None = None
    book: str | None = None  # the book of a reading occasion


@dataclass(frozen=True)
class ReplayRow:
    occasion: Occasion
    counts: Counter
    history: str
    observations: int
    delay: str


def _quiz_occasion(observation: Observation) -> Occasion:
    screens = observation.screen_times.screens if observation.screen_times else ()
    at, available_at = quiz_window(observation)
    grade = observation.follow_up.self_grade
    answer = observation.answer
    emissions = [("first", answer)]
    if grade in MATCH_GRADES and answer == "know":
        emissions.append(("after_know", grade))
    elif grade in GROUPS["after_familiar"] and answer in {"familiar", "new"}:
        emissions.append((f"after_{answer}", grade))
    if any(screen.screen == SCREEN_REVEAL for screen in screens) or (
        not screens and meaning_was_shown(observation)
    ):
        emissions.append(("exposure", "reveal"))
    result = grade == "match" if grade in MATCH_GRADES else None
    validation_branch = None
    if observation.purpose == PURPOSE_VALIDATION and observation.selection is not None:
        validation_branch = observation.selection.parameters.get("branch")
    return Occasion(
        observation.word,
        QUIZ,
        at,
        available_at,
        result if answer == "know" else False,
        tuple(emissions),
        validation_branch=validation_branch,
    )


def occasions(reading: Sequence[ReadingEvidence], quizzes: Sequence[Observation]) -> list[Occasion]:
    """Build real-word prediction occasions, including evidence with an unknown target."""
    result = [_quiz_occasion(quiz) for quiz in quizzes if quiz.is_real_word]
    for item in reading:
        group = reading_group(item.appearance)
        is_gloss = item.outcome == "gloss"
        # A check (tapped to confirm a guess) is read as a no-tap: with its slope tied to the
        # no-tap readout's, a separate check category would carry the same evidence about the
        # word, its intercept only absorbing how often the reader checks. The log keeps checks
        # apart, so they can get their own readout once there are enough of them.
        outcome = "no_tap" if item.outcome == "check" else item.outcome
        result.append(
            Occasion(
                item.word,
                READING,
                item.window_start or item.time,  # a chapter is scored when it starts
                item.available_at,
                None if is_gloss else outcome == "no_tap",
                (("exposure", "gloss"),) if is_gloss else ((group, outcome),),
                f"{item.book}/{item.chapter}",
                book=item.book,
            )
        )
    return sorted(result, key=lambda occasion: occasion.at)


def reading_group(appearance: int) -> str:
    """The reading group of an occurrence with `appearance` earlier ones in its window."""
    return READING_GROUPS[min(appearance, len(READING_GROUPS) - 1)]


def reading_group_index(occasion: Occasion) -> int:
    """For a reading occasion, its index in READING_GROUPS; 0 for anything else."""
    if occasion.channel != READING:
        return 0
    return READING_GROUPS.index(occasion.emissions[0][0])


def evidence_books(events: Sequence[Occasion]) -> tuple[str, ...]:
    """The books with reading evidence, least recently read first: book slot b is index b - 1."""
    last: dict[str, datetime] = {}
    for event in events:
        if event.book is not None:
            last[event.book] = max(last.get(event.book, event.at), event.at)
    return tuple(sorted(last, key=lambda book: (last[book], book)))


def word_emission_counts(
    events: Sequence[Occasion], books: Sequence[str] = ()
) -> dict[str, np.ndarray]:
    """Each word's evidence as (slots, emissions) counts, the same for offline and live fits:
    slot 0 holds evidence with no book (quiz answers), slot b the reading outcomes in
    books[b - 1]. With no books every reading outcome is pooled into slot 0."""
    slots = {book: number for number, book in enumerate(books, start=1)}
    counts: dict[str, np.ndarray] = {}
    for event in events:
        word = counts.setdefault(event.word, np.zeros((len(books) + 1, len(EMISSIONS))))
        slot = slots.get(event.book, 0) if event.book is not None else 0
        for emission in event.emissions:
            if (index := EMISSION_INDEX.get(emission)) is not None:
                word[slot, index] += 1
    return counts


def replay(events: Sequence[Occasion], mode: str = "joint") -> list[ReplayRow]:
    """Make features from completed events strictly before the forecast time."""
    allowed = HISTORY_MODES[mode]
    pending = iter(sorted(events, key=lambda event: event.available_at))
    earlier = next(pending, None)
    by_word: dict[str, Counter] = {}
    delays: dict[str, datetime] = {}
    rows = []
    for event in events:
        while earlier is not None and earlier.available_at < event.at:
            counts = by_word.setdefault(earlier.word, Counter())
            counts[(earlier.channel,)] += 1
            if earlier.channel in allowed:
                for group, outcome in earlier.emissions:
                    counts[(earlier.channel, group, outcome)] += 1
            delays[earlier.word] = earlier.available_at
            earlier = next(pending, None)
        if event.result is None:
            continue
        counts = by_word.get(event.word, Counter())
        reading_count, quiz_count = (counts[(channel,)] for channel in CHANNELS)
        history = (
            "both"
            if reading_count and quiz_count
            else "reading-only"
            if reading_count
            else "quiz-only"
            if quiz_count
            else "unseen"
        )
        previous = delays.get(event.word)
        delay = delay_band((event.at - previous).total_seconds() / 3600) if previous else "unseen"
        rows.append(ReplayRow(event, counts.copy(), history, reading_count + quiz_count, delay))
    return rows


def history_features(rows: Sequence[ReplayRow]) -> np.ndarray:
    """Shrink the leverage of large raw counts with log(1 + count)."""
    return np.log1p(
        [[row.counts[key] for key in (*READING_FEATURES, *QUIZ_FEATURES)] for row in rows]
    )


def emission_counts(rows: Sequence[ReplayRow]) -> np.ndarray:
    """Count the categorical observations used by the shared latent model."""
    return np.array(
        [
            [
                row.counts[(READING if group in READING_GROUPS else QUIZ, group, outcome)]
                for group, outcome in EMISSIONS
            ]
            for row in rows
        ]
    )
