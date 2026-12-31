"""Dated evidence about words (occasions) and its counts per emission, for the strength model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from leveler.learner.observations import (
    FOUR_BUTTON_ANSWERS,
    FOUR_BUTTON_SCALE,
    MATCH_GRADES,
    SECOND_TAPS,
    THREE_BUTTON_ANSWERS,
    Observation,
    meaning_was_shown,
    quiz_window,
)
from leveler.learner.ordered_readout import READING_OUTCOMES
from leveler.learner.quiz_types import SCREEN_REVEAL
from leveler.learner.reading_evidence import ReadingEvidence
from leveler.learner.repeat_curve import REPEAT_COUNT_CAP
from leveler.text.lexicon.words import WordIndex

READING = "reading"
QUIZ = "quiz"
CHANNELS = (READING, QUIZ)
# Each group is one categorical emission. A quiz answer was given on three buttons or on four
# (observations.py), and each scale has its own groups: no category of one is tied to a category
# of the other, they only share the word's strength.
# Three buttons: "first" is the first tap, and the after_* groups are the reveal question asked
# after that first answer: match or miss after know, recognized or not after familiar or new.
# Four buttons: "first_of_four" is the first tap, and second_after_* the second tap (unknown or
# known, given once the meaning was shown) after that first tap.
# A reading outcome is one draw of the word's static (constant-learner) readout: every outcome
# before a forecast's present is evidence about the word, wherever in a book it appeared. What
# the repeats between the present and an occurrence do to its outcome is the repeat curve
# (learner/repeat_curve.py), fitted apart on (present, later occurrence) pairs.
# The reading outcomes are ordered, weakest knowledge first: a tap (looked up), a check (tapped,
# then marked "just checking": not totally sure), no tap. The strength model reads them on one
# scale with two thresholds (learner/strength_models.py).
READING_GROUP = "reading"
FOUR_BUTTON_FIRST_GROUP = "first_of_four"
FOUR_BUTTON_KNOWN = "known"  # the top button: a claim to know the meaning


def second_tap_group(first_tap: str) -> str:
    """The group of the four-button second tap given after `first_tap`."""
    return f"second_after_{first_tap}"


GROUPS = {
    READING_GROUP: READING_OUTCOMES,
    "first": THREE_BUTTON_ANSWERS,
    "after_know": ("miss", "match"),
    "after_familiar": ("unrecognized", "recognized"),
    "after_new": ("unrecognized", "recognized"),
    FOUR_BUTTON_FIRST_GROUP: FOUR_BUTTON_ANSWERS,
    **{second_tap_group(first_tap): SECOND_TAPS for first_tap in FOUR_BUTTON_ANSWERS},
}
EMISSIONS = tuple((group, value) for group, values in GROUPS.items() for value in values)
EMISSION_INDEX = {key: index for index, key in enumerate(EMISSIONS)}


@dataclass(frozen=True)
class Occasion:
    """One dated piece of evidence about a word. `result` is the yes/no target a forecast of the
    occasion is scored on, None for evidence that has none: for a quiz answer it is whether the
    first tap was the top one of the four buttons (`FOUR_BUTTON_KNOWN`), what the strength
    model forecasts as the chance known. An answer on the three buttons, a scale no longer
    shown, is evidence only."""

    word: str
    channel: str
    at: datetime
    available_at: datetime
    result: bool | None
    emissions: tuple[tuple[str, str], ...]
    book: str | None = None  # the book of a reading occasion
    # a reading outcome's repeat count k (repeat_curve.repeat_counts): uses of the lemma within
    # one section's length of text before the occurrence
    repeat_count: int | None = None
    observation: str | None = None  # the id of the answer a quiz occasion is


def _answer_emissions(observation: Observation) -> tuple[list[tuple[str, str]], bool | None]:
    """The emissions of a quiz answer's taps on its own scale, and whether its
    first tap was the top one of the four buttons (None on the three buttons)."""
    grade = observation.follow_up.self_grade
    answer = observation.answer
    if observation.answer_scale == FOUR_BUTTON_SCALE:
        emissions = [(FOUR_BUTTON_FIRST_GROUP, answer)]
        if grade is not None:
            emissions.append((second_tap_group(answer), grade))
        return emissions, answer == FOUR_BUTTON_KNOWN
    emissions = [("first", answer)]
    if grade in MATCH_GRADES and answer == "know":
        emissions.append(("after_know", grade))
    elif grade in GROUPS["after_familiar"] and answer in {"familiar", "new"}:
        emissions.append((f"after_{answer}", grade))
    return emissions, None


def observed_word(observation: Observation, words: WordIndex) -> str:
    """The distinct word a real-word answer is evidence about: the one it was asked about when
    the asker knew (a card of a word of a text), else the word of the tested spelling's most
    basic entry in its word class (`WordIndex.default`)."""
    if observation.distinct_word is not None:
        return words.canonical(observation.distinct_word)
    return words.default(observation.word, observation.part_of_speech or "")


def answer_was_seen(observation: Observation) -> bool:
    """Whether the word's meaning was on screen: by the screens logged, or by the path of an old
    answer without them."""
    if observation.screen_times is None or not observation.screen_times.screens:
        return meaning_was_shown(observation)
    return any(screen.screen == SCREEN_REVEAL for screen in observation.screen_times.screens)


def _quiz_occasion(observation: Observation, words: WordIndex) -> Occasion:
    at, available_at = quiz_window(observation)
    emissions, result = _answer_emissions(observation)
    if answer_was_seen(observation):
        emissions.append(("exposure", "reveal"))
    word = observed_word(observation, words)
    return Occasion(
        word, QUIZ, at, available_at, result, tuple(emissions), observation=observation.id
    )


def occasions(
    reading: Sequence[ReadingEvidence], quizzes: Sequence[Observation], words: WordIndex
) -> list[Occasion]:
    """Build real-word prediction occasions, including evidence with an unknown target. Every
    occasion is about a distinct word (`words` names the one a quiz answer is about)."""
    result = [_quiz_occasion(quiz, words) for quiz in quizzes if quiz.is_real_word]
    for item in reading:
        is_gloss = item.outcome == "gloss"
        result.append(
            Occasion(
                item.word,
                READING,
                item.time,
                item.available_at,
                # the yes/no target of a reading occasion: read without opening the gloss
                None if is_gloss else item.outcome == "no_tap",
                (("exposure", "gloss"),) if is_gloss else ((READING_GROUP, item.outcome),),
                book=item.book,
            )
        )
    return sorted(result, key=lambda occasion: occasion.at)


def evidence_books(events: Sequence[Occasion]) -> tuple[str, ...]:
    """The books with reading evidence, least recently read first: book slot b is index b - 1."""
    last: dict[str, datetime] = {}
    for event in events:
        if event.book is not None:
            last[event.book] = max(last.get(event.book, event.at), event.at)
    return tuple(sorted(last, key=lambda book: (last[book], book)))


def is_reading_outcome(event: Occasion) -> bool:
    return event.channel == READING and event.result is not None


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


def word_reading_counts(
    events: Sequence[Occasion], books: Sequence[str] = ()
) -> dict[str, np.ndarray]:
    """Each word's reading outcomes as (slots, REPEAT_COUNT_CAP + 1, outcomes) counts: slot b the
    outcomes in books[b - 1] (slot 0 with no books), at the outcome's repeat count k (counts
    above the cap at the cap), outcomes in `READING_OUTCOMES` order. Only reading outcomes are
    counted (`is_reading_outcome`); one without a repeat count is an error."""
    slots = {book: number for number, book in enumerate(books, start=1)}
    counts: dict[str, np.ndarray] = {}
    for event in events:
        if not is_reading_outcome(event):
            continue
        if event.repeat_count is None:
            raise ValueError(f"reading outcome of {event.word!r} has no repeat count")
        word = counts.setdefault(
            event.word, np.zeros((len(books) + 1, REPEAT_COUNT_CAP + 1, len(READING_OUTCOMES)))
        )
        slot = slots.get(event.book, 0) if event.book is not None else 0
        for group, outcome in event.emissions:
            if group == READING_GROUP:
                word[slot, min(event.repeat_count, REPEAT_COUNT_CAP)] += np.equal(
                    READING_OUTCOMES, outcome
                )
    return counts
