"""Chronological check of the level scorer against the reading log.

Every view that read text for the first time is forecast at the moment it was shown, by the
rolling-origin replay (`rolling_origin.py`): the static model refitted on the quiz answers and
reading outcomes known before the page was shown (each reading outcome at its own counts of earlier
uses), and each occurrence's repeat count over one section's length of text before it
(`repeat_curve.repeat_counts`) and lasting count (`lasting_count.passed_counts`). The page's stored
text is re-resolved with the current analysis and each content word and name is scored the way the
reader and the rewriter score it (`StrengthLearner.unit_outcomes`: a compound is the product of
its parts, an unmatched word counts as unknown). The forecast is three-way: P(tap) (looked up),
P(check) (tapped, then marked "just checking") and P(no tap). The gloss is opened on a tap or a
check, so P(gloss opened) = P(tap) + P(check) = 1 - P(no tap): what the retelling's budget
counts.

Alongside the chronological forecast each occurrence carries the in-sample forecast (the model
fitted on everything, including this page) and the forecast logged when the page was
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
from leveler.learner.ordered_readout import CHECK_INDEX, TAP_INDEX
from leveler.learner.own_words import is_own
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import PageResolver
from leveler.learner.rolling_origin import (
    book_texts,
    causal_forecasts,
    fits_at_presents,
    reading_occasions,
)

UNALIGNED = "unaligned"  # the current analysis has no unit there: the logged lemma is used
OWN_WORD = "own word"  # a name or an invented word of the book (own_words.py): no lexicon match


@dataclass(frozen=True)
class OccurrenceForecast:
    """One current content unit of a completed page: what was forecast and what happened."""

    word_id: str  # the first stored occurrence in the unit
    surface: str  # the unit's text in the current analysis
    lemma: str
    match: str  # the resolver's match kind, UNALIGNED or OWN_WORD
    rank: int | None  # frequency rank of the lemma (None: unranked or not in the lexicon)
    # chronological: fitted on evidence known before the page was shown
    forecast_tap: float
    forecast_check: float
    # in-sample: fitted on all evidence, this page included
    in_sample_tap: float
    in_sample_check: float
    # 1 - the no-tap baseline logged when the page was shown, if any: the model of that time
    # (before the three-way readout a check was read as a no-tap, so it forecast lookups only)
    logged_tap: float | None
    outcome: str  # tap | check | no_tap

    @property
    def tapped(self) -> bool:
        """Looked up: a tap kept as a tap."""
        return self.outcome == "tap"

    @property
    def checked(self) -> bool:
        """Tapped, then marked "just checking"."""
        return self.outcome == "check"

    @property
    def gloss_opened(self) -> bool:
        return self.tapped or self.checked

    @property
    def forecast_gloss_opened(self) -> float:
        return self.forecast_tap + self.forecast_check

    @property
    def in_sample_gloss_opened(self) -> float:
        return self.in_sample_tap + self.in_sample_check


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
    texts = book_texts(events, resolve_page)
    all_occasions = [
        *occasions([], quizzes, source.lexicon.words),
        *reading_occasions(texts),
    ]
    fits = fits_at_presents(
        texts, all_occasions, lambda training, warm: fit_strength_learner(source, training, warm)
    )
    in_sample = fit_strength_learner(source, all_occasions, fits.last_fit)
    learners = dict(zip(fits.presents, fits.learners, strict=True))
    own_page = [
        forecast
        for forecast in causal_forecasts(fits)
        if forecast.present.book == book and forecast.pages_ahead == 0
    ]
    pages = []
    for present, forecasts in groupby(own_page, key=lambda forecast: forecast.present):
        forecasts = list(forecasts)
        in_sample_outcomes = in_sample.unit_outcomes(
            [f.occurrence.unit.resolved or f.occurrence.unit.word for f in forecasts],
            [f.repeat_count for f in forecasts],
            [f.passed_meetings for f in forecasts],
            book,
        )
        occurrences = []
        for forecast, fitted in zip(forecasts, in_sample_outcomes, strict=True):
            occurrence = forecast.occurrence
            unit = occurrence.unit
            match, rank = UNALIGNED, None
            if is_own(unit.word):
                match = OWN_WORD
            elif unit.resolved:
                match, rank = unit.resolved.match, unit.resolved.rank
            else:
                rank = source.rank_of_word(unit.word)
            occurrences.append(
                OccurrenceForecast(
                    occurrence.word_ids[0],
                    occurrence.surface,
                    unit.lemma,
                    match,
                    rank,
                    forecast.tap,
                    forecast.check,
                    float(fitted[TAP_INDEX]),
                    float(fitted[CHECK_INDEX]),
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
