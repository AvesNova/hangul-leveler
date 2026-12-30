"""Running checks of the study blocks: does what the blocks assume come true?

Each check compares a forecast that was logged when an item was chosen with what happened since:

    tests       the share of tests failed, against 1 minus the chance known forecast. The words
                picked as the best and those drawn at random apart: the best are picked by the
                forecast, so its errors gather there; the random ones show it for any word.
    teaching    the seconds a taught word took in the seven days from its first card, against the
                seconds the value of teaching counted for it. Only words followed that long.
    meetings    how often the chosen words came in the pages read since, against how often the text
                ahead had them in as many eojeol of the same book. A section that was written
                after the choice, or not read in order, makes the difference.
    recall      the share of cards passed at a review, over the last seven days, against the
                desired retention and FSRS's own forecast. A review is the first answer of a card on
                a study day after its first one. Outside `USUAL_RECALL` it is flagged, once there
                are `LEAST_REVIEWS`.

A card answer that a repair left out is no review. Answers carried over from the earlier log have no
forecast and take part in the recall alone."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from leveler.study.answer_times import FIRST_WEEK_DAYS
from leveler.study.state import ACTION_REVIEW, ACTION_TEACH, ACTION_TEST, Card, Item, StudyState
from leveler.study.word_memory import Step

MEETINGS_LOGGED = 20  # of a chosen word's next meetings in the book
RECALL_DAYS = 7.0
USUAL_RECALL = (0.65, 0.90)
LEAST_REVIEWS = 20


@dataclass(frozen=True)
class Comparison:
    """`count` cases (tests, words or reviews), the mean of what was forecast for each and of what
    happened, and the standard error of the second; NaN without cases."""

    count: int
    forecast: float
    happened: float
    standard_error: float

    @classmethod
    def of(cls, forecast: Sequence[float], happened: Sequence[float]) -> Comparison:
        count = len(happened)
        if len(forecast) != count:
            raise ValueError("a forecast for each case is needed")
        if not count:
            return cls(0, math.nan, math.nan, math.nan)
        mean = sum(happened) / count
        spread = sum((value - mean) ** 2 for value in happened) / max(count - 1, 1)
        error = math.sqrt(spread / count) if count > 1 else math.nan
        return cls(count, sum(forecast) / count, mean, error)


@dataclass(frozen=True)
class PageRead:
    """A page read for the first time."""

    book: str
    completed_at: datetime
    eojeol: int
    words: tuple[str, ...]  # the word at each place it was met


@dataclass(frozen=True)
class RecallCheck:
    reviews: Comparison
    outside_usual: bool  # the recall is not where it should be


def forecast_items(state: StudyState, action: str) -> list[Item]:
    """The answered items of an action that were chosen with a forecast, by time."""
    return [
        item
        for item in state.answered()
        if item.action == action and item.shown["forecast"] is not None
    ]


def tests_failed(state: StudyState, random_part: bool) -> Comparison:
    """The share failed of the tests picked by the random part, or of all others."""
    tests = [
        item
        for item in forecast_items(state, ACTION_TEST)
        if item.shown["by_random_part"] == random_part
    ]
    return Comparison.of(
        [1 - item.shown["forecast"]["chance_known"] for item in tests],
        [float(not item.passed) for item in tests],
    )


def seconds_per_taught_word(state: StudyState, now: datetime) -> Comparison:
    """The counted seconds of a taught word's first seven days, its test not included."""
    week = timedelta(days=FIRST_WEEK_DAYS)
    first_cards = [
        item for item in forecast_items(state, ACTION_TEACH) if now - item.answered_at >= week
    ]
    spent = {item.id: 0.0 for item in first_cards}
    by_word = {item.word: [i for i in first_cards if i.word == item.word] for item in first_cards}
    for answer in state.answered():
        if answer.action == ACTION_TEST:
            continue
        for first in by_word.get(answer.word, ()):
            if first.answered_at <= answer.answered_at < first.answered_at + week:
                spent[first.id] += answer.counted_seconds
    return Comparison.of(
        [item.shown["forecast"]["seconds"] for item in first_cards],
        [spent[item.id] for item in first_cards],
    )


def meetings_of_chosen_words(state: StudyState, pages: Sequence[PageRead]) -> Comparison:
    """How often each chosen word was expected in the pages read since it was first chosen, and how
    often it came. Reading beyond the last meeting that was logged with the choice is not counted.
    `pages`: by time."""
    first_choice: dict[str, Item] = {}
    chosen = forecast_items(state, ACTION_TEST) + forecast_items(state, ACTION_TEACH)
    for item in sorted(chosen, key=lambda item: item.shown_at):
        first_choice.setdefault(item.word, item)
    expected, came = [], []
    for word, item in first_choice.items():
        ahead = item.shown["forecast"]["next_meetings"]
        known_until = ahead[-1] if len(ahead) >= MEETINGS_LOGGED else math.inf
        book = state.blocks[item.block].book
        eojeol = met = 0
        for page in pages:
            if page.book != book or page.completed_at <= item.shown_at:
                continue
            if eojeol + page.eojeol > known_until:
                break
            eojeol += page.eojeol
            met += page.words.count(word)
        if eojeol:
            expected.append(float(sum(distance < eojeol for distance in ahead)))
            came.append(float(met))
    return Comparison.of(expected, came)


def reviews_of(card: Card) -> list[Item]:
    """The first answer of each study day after the card's first one."""
    first_of_day = {answer.study_day: answer for answer in reversed(card.answers)}
    del first_of_day[card.answers[0].study_day]
    return [answer for answer in first_of_day.values() if answer.action == ACTION_REVIEW]


def recall_at_review(state: StudyState, steps: Mapping[str, Step], now: datetime) -> RecallCheck:
    """The share of reviews passed over the last `RECALL_DAYS`, dropped cards included. `steps`:
    what each event did to its word's memory, by its id."""
    since = now - timedelta(days=RECALL_DAYS)
    cards = [*state.cards.values(), *(card for card, _ in state.dropped.values())]
    reviews = [
        answer for card in cards for answer in reviews_of(card) if since < answer.answered_at <= now
    ]
    recall = Comparison.of(
        [steps[answer.event_id].recall for answer in reviews],
        [float(answer.passed) for answer in reviews],
    )
    low, high = USUAL_RECALL
    outside = recall.count >= LEAST_REVIEWS and not low <= recall.happened <= high
    return RecallCheck(recall, outside)
