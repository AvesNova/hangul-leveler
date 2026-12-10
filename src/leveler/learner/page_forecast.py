"""Chronological check of the level scorer against the reading log.

Every chapter is forecast whole when its first page is shown, as the rewriter must score a
chapter before any taps in it: the shared continuous model is refitted on the quiz answers and
reading outcomes completed before that moment, and a word's later appearances in the chapter use
the repeat readouts (their earlier outcomes are unknown). Each completed page (its first completed
view) is then compared with its part of that forecast. The page's stored text is re-resolved with
the current analysis and each content occurrence is scored the way the reader and the rewriter
score it
(`unit_reading_probability`: a compound is the product of its parts, an unmatched word counts as
unknown). The forecast P(tap) of an occurrence is 1 minus that no-tap probability.

Alongside the chronological forecast each occurrence carries the in-sample forecast (the model
fitted on everything, including this page) and the forecast logged when the page was shown (an
older model and analysis), so the report can show how much fitting on the page flatters it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from leveler.learner.current_strength import StrengthLearner, fit_strength_learner
from leveler.learner.event_replay import occasions
from leveler.learner.features import WordFeatureSource
from leveler.learner.observations import Observation
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import (
    PageResolver,
    ResolvedSpan,
    ScoringWindow,
    align_occurrences,
    chapter_window,
    page_views,
    reading_evidence,
    unit_outcomes,
)
from leveler.text.scorer import unit_reading_probability

UNALIGNED = "unaligned"  # the current analysis has no unit there: the logged lemma is used


@dataclass(frozen=True)
class OccurrenceForecast:
    """One current content unit of a completed page: what was forecast and what happened."""

    word_id: str  # the first stored occurrence in the unit
    surface: str  # the unit's text in the current analysis
    lemma: str
    match: str  # the resolver's match kind, or UNALIGNED
    rank: int | None  # frequency rank of the lemma (None: unranked or not in the lexicon)
    forecast_tap: float  # chronological: fitted on evidence completed before the page was shown
    in_sample_tap: float  # fitted on all evidence, this page included
    logged_tap: float | None  # 1 - the baseline logged when the page was shown, if any
    tapped: bool
    rating: str | None  # the learner's rating of a tapped word, if given


@dataclass(frozen=True)
class PageForecast:
    shown_at: datetime
    chapter: int
    start: int  # first and past-the-end page group in the chapter
    end: int
    training_reading: int  # reading outcomes the chronological fit had
    training_quiz: int  # quiz answers the chronological fit had
    occurrences: list[OccurrenceForecast]


def forecast_pages(
    events: Sequence[ReadingEvent],
    quizzes: Sequence[Observation],
    resolve_page: PageResolver,
    source: WordFeatureSource,
) -> list[PageForecast]:
    """Forecast every completed page from the evidence available when it was shown."""
    all_occasions = occasions(reading_evidence(events, resolve_page), quizzes)
    in_sample = fit_strength_learner(source, all_occasions)
    # The training set only grows with the cutoff, so its size identifies it.
    fits: dict[int, StrengthLearner] = {}
    windows: dict[tuple[str, int], ScoringWindow] = {}
    pages = []
    for view in page_views(events):
        window = chapter_window(windows, view)
        if window is None:
            continue
        shown = view.shown
        # The whole chapter is forecast when it starts, from evidence completed before then.
        training = [
            occasion
            for occasion in all_occasions
            if occasion.at < window.start and occasion.available_at < window.start
        ]
        if len(training) not in fits:
            fits[len(training)] = fit_strength_learner(source, training)
        learner = fits[len(training)]
        alignment = align_occurrences(shown, resolve_page(shown.book, shown.context_text))
        ratings = view.ratings()
        occurrences = []
        for outcome in sorted(unit_outcomes(view, alignment), key=lambda item: item.unit.start):
            unit = outcome.unit
            appearance = window.next_appearance(unit.lemma)
            logged = [shown.baseline.get(word_id) for word_id in outcome.word_ids]
            rated = [ratings[word_id] for word_id in outcome.word_ids if word_id in ratings]
            occurrences.append(
                OccurrenceForecast(
                    outcome.word_ids[0],
                    shown.context_text[unit.start : unit.end],
                    unit.lemma,
                    unit.resolved.match if unit.resolved else UNALIGNED,
                    unit.resolved.rank if unit.resolved else source.frequency_rank(unit.lemma),
                    1 - _no_tap(unit, learner, appearance),
                    1 - _no_tap(unit, in_sample, appearance),
                    # Several stored occurrences: P(any of them tapped), as if independent.
                    None if None in logged else 1 - math.prod(logged),
                    outcome.tapped,
                    rated[-1] if rated and outcome.tapped else None,
                )
            )
        pages.append(
            PageForecast(
                shown.time,
                shown.chapter,
                shown.start,
                shown.end,
                learner.reading_count,
                learner.quiz_count,
                occurrences,
            )
        )
    return pages


def _no_tap(unit: ResolvedSpan, learner: StrengthLearner, appearance: int) -> float:
    """The level scorer's no-tap probability of one occurrence with `appearance` earlier ones
    of its unit in the chapter."""
    if unit.resolved is None:
        return learner.word_reading(unit.lemma, appearance)
    return unit_reading_probability(unit.resolved, learner.word_reading, appearance)
