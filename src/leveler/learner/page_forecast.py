"""Chronological check of the level scorer against the reading log.

Every completed page (its first completed view) is forecast at its own page turn, by the
rolling-origin replay (`rolling_origin.py`): the static model refitted on the quiz answers and
reading outcomes known before the page was shown, the repeat curve fitted on the pairs known
before then, and each occurrence's repeat count over one section's length of text before it
(`repeat_curve.repeat_counts`). The page's stored
text is re-resolved with the current analysis and each content occurrence is scored the way the
reader and the rewriter score it (`StrengthLearner.unit_no_tap`: a compound is the product of
its parts, an unmatched word counts as unknown). The forecast P(tap) of an occurrence is 1 minus
that no-tap probability.

Alongside the chronological forecast each occurrence carries the in-sample forecast (the model
and curve fitted on everything, including this page) and the forecast logged when the page was
shown (an older model and analysis), so the report can show how much fitting on the page
flatters it.

The fits use every book's reading, as the reader and the rewriter do; only one book's pages are
forecast, with that book's tap-rate offset.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby

from leveler.learner.current_strength import fit_strength_learner
from leveler.learner.event_replay import READING, occasions
from leveler.learner.features import WordFeatureSource
from leveler.learner.observations import Observation
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import PageResolver, reading_evidence
from leveler.learner.rolling_origin import causal_forecasts, repeat_curve_pairs

UNALIGNED = "unaligned"  # the current analysis has no unit there: the logged lemma is used


@dataclass(frozen=True)
class OccurrenceForecast:
    """One current content unit of a completed page: what was forecast and what happened."""

    word_id: str  # the first stored occurrence in the unit
    surface: str  # the unit's text in the current analysis
    lemma: str
    match: str  # the resolver's match kind, or UNALIGNED
    rank: int | None  # frequency rank of the lemma (None: unranked or not in the lexicon)
    forecast_tap: float  # chronological: fitted on evidence known before the page was shown
    in_sample_tap: float  # fitted on all evidence, this page included
    logged_tap: float | None  # 1 - the baseline logged when the page was shown, if any
    outcome: str  # tap | check | no_tap

    @property
    def tapped(self) -> bool:
        """A check (the reader confirmed a guess) is not a tap: the forecast is of taps."""
        return self.outcome == "tap"


@dataclass(frozen=True)
class PageForecast:
    shown_at: datetime
    chapter: int
    start: int  # first and past-the-end page group in the chapter
    end: int
    book_reading: int  # reading outcomes of this page's book the chronological fit had
    training_quiz: int  # quiz answers the chronological fit had
    occurrences: list[OccurrenceForecast]


def forecast_pages(
    events: Sequence[ReadingEvent],
    quizzes: Sequence[Observation],
    resolve_page: PageResolver,
    source: WordFeatureSource,
    book: str,
) -> list[PageForecast]:
    """Forecast every completed page of `book` at its own page turn from the evidence (of every
    book in `events`) known then."""
    all_occasions = occasions(reading_evidence(events, resolve_page), quizzes)
    pairs = repeat_curve_pairs(
        events,
        resolve_page,
        all_occasions,
        lambda training, warm: fit_strength_learner(source, training, warm),
    )
    in_sample = fit_strength_learner(source, all_occasions, pairs.last_fit).with_curve(
        pairs.fit_curve()
    )
    learners = dict(zip(pairs.presents, pairs.learners, strict=True))
    own_page = [
        forecast
        for forecast in causal_forecasts(pairs)
        if forecast.present.book == book and forecast.pages_ahead == 0
    ]
    pages = []
    for present, forecasts in groupby(own_page, key=lambda forecast: forecast.present):
        forecasts = list(forecasts)
        in_sample_no_tap = in_sample.unit_no_tap(
            [f.occurrence.unit.resolved or f.occurrence.unit.lemma for f in forecasts],
            [f.repeat_count for f in forecasts],
            book,
        )
        occurrences = []
        for forecast, no_tap in zip(forecasts, in_sample_no_tap, strict=True):
            occurrence = forecast.occurrence
            unit = occurrence.unit
            occurrences.append(
                OccurrenceForecast(
                    occurrence.word_ids[0],
                    occurrence.surface,
                    unit.lemma,
                    unit.resolved.match if unit.resolved else UNALIGNED,
                    unit.resolved.rank if unit.resolved else source.frequency_rank(unit.lemma),
                    forecast.tap,
                    1 - no_tap,
                    occurrence.logged_tap,
                    occurrence.outcome,
                )
            )
        learner = learners[present]
        pages.append(
            PageForecast(
                present.at,
                present.section,
                *present.groups,
                sum(
                    occasion.channel == READING
                    and occasion.book == book
                    and occasion.result is not None
                    and occasion.available_at < present.at
                    for occasion in all_occasions
                ),
                learner.quiz_count,
                occurrences,
            )
        )
    return pages
