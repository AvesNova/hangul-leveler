"""Rolling-origin replay of the reading log: the static fit at every page turn and the causal
forecasts it is checked with.

Every view of the reading log that read text for the first time (`reading_evidence.PageView`)
is a present, at the moment it was shown. At each present the static model is fitted on the
evidence of every source known before it (quiz answers, reading outcomes of any book, ordered by
when they became known, never by book position); evidence from before a book was opened is
there from that book's first page. Each reading outcome is evidence at its own repeat count
(`reading_occasions`), so the fit carries the repeat terms of the reading scale itself
(strength_models.py).

For a present n, each later occurrence m of the book's text, from the page shown at n to the end
of the section `SECTIONS_AHEAD` sections past n's (as far ahead as the rewriter writes), is a
pair: m's lemma, its repeat count k (`repeat_curve.repeat_counts`: the uses of the lemma within
one section's length of text before m, read or not, section and chapter breaks ignored) and m's
outcome: tap, check or no tap. The book's text here is what the log shows of it: the pages read,
in book order (reader chapter, first page group), each occurrence placed on the page group it
starts in, counted through the chapters read (a chapter's length is the furthest page group read
in it). An occurrence on a page first shown before n was read before n and is not ahead of it.
`causal_forecasts` forecasts each present's pairs with the fit at that present, so nothing after
a present reaches its forecast.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import groupby

import numpy as np

from leveler.app.write_ahead import SECTIONS_AHEAD
from leveler.books.blocks import PAGE_GROUP
from leveler.learner.current import NoObservations
from leveler.learner.current_strength import StrengthLearner
from leveler.learner.event_replay import READING, READING_GROUP, Occasion
from leveler.learner.ordered_readout import CHECK_INDEX, TAP_INDEX
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import (
    CHECK,
    GLOSSED,
    NO_TAP,
    TAP,
    PageResolver,
    ResolvedSpan,
    align_occurrences,
    evidence_outcome,
    outcomes_available_at,
    page_views,
    unit_outcomes,
)
from leveler.learner.repeat_curve import repeat_counts

# (training evidence, the fit at the previous present or None) -> the static fit on it
StaticFit = Callable[[Sequence[Occasion], StrengthLearner | None], StrengthLearner]


@dataclass(frozen=True)
class BookOccurrence:
    """One content unit of a page read, in the book's text as the log shows it."""

    book: str
    section: int  # the reader chapter: a section of a rewritten book
    page: int  # index of its page among the book's pages read, in book order
    shown_at: datetime  # when the view that read it first was shown
    available_at: datetime  # when its outcome was known
    outcome_at: datetime  # the first tap or check, or the page's completion when neither
    unit: ResolvedSpan
    outcome: str  # tap | check | no_tap | glossed (an occurrence, but no evidence)
    word_ids: tuple[str, ...]  # the stored occurrences in the unit
    surface: str
    logged_tap: float | None  # 1 - the baseline logged when the page was shown, if any
    groups: tuple[int, int]  # the page's first and past-the-end page group
    eojeol: int  # the page group it starts in, counted through the chapters read

    @property
    def tapped(self) -> bool:
        """Looked up (a tap kept as a tap): not a check."""
        return self.outcome == TAP

    @property
    def checked(self) -> bool:
        return self.outcome == CHECK


@dataclass(frozen=True)
class Present:
    """A page turn: the page `page` of `book` was shown at `at`. `position` is the index of the
    page's first occurrence in the book's text."""

    book: str
    at: datetime
    section: int
    page: int
    position: int
    groups: tuple[int, int]  # the page's first and past-the-end page group


def book_texts(
    events: Sequence[ReadingEvent], resolve_page: PageResolver
) -> dict[str, list[BookOccurrence]]:
    """Each book's occurrences in the views that read text for the first time (the words each
    counts, `PageView`), in book order: reader chapter, then first page group; one occurrence
    per current content unit."""
    read = [view for view in page_views(events) if view.first_reading]
    texts = {}
    by_book = sorted(read, key=lambda view: view.shown.book)
    for book, views in groupby(by_book, key=lambda view: view.shown.book):
        ordered = sorted(views, key=lambda v: (v.shown.chapter, v.shown.start, v.shown.time))
        chapter_starts = _chapter_starts(ordered)
        text = []
        last_eojeol = 0
        for page, view in enumerate(ordered):
            shown = view.shown
            alignment = align_occurrences(shown, resolve_page(book, shown.context_text))
            available = outcomes_available_at(view)
            window_start = shown.page_window[0] if shown.page_window else 0
            for outcome in sorted(unit_outcomes(view, alignment), key=lambda o: o.unit.start):
                unit = outcome.unit
                logged = [shown.baseline.get(word_id) for word_id in outcome.word_ids]
                # the groups starting up to the unit's first character, the unit's own included
                within = len(PAGE_GROUP.findall(shown.context_text[window_start : unit.start + 1]))
                start = chapter_starts[shown.chapter] + shown.start + max(within - 1, 0)
                last_eojeol = max(last_eojeol, start)  # pages may overlap: keep book order
                text.append(
                    BookOccurrence(
                        book,
                        shown.chapter,
                        page,
                        shown.time,
                        available,
                        outcome.at,
                        unit,
                        outcome.outcome,
                        outcome.word_ids,
                        shown.context_text[unit.start : unit.end],
                        # several stored occurrences: P(any of them tapped), as if independent
                        None if None in logged else 1 - math.prod(logged),
                        (shown.start, shown.end),
                        last_eojeol,
                    )
                )
        texts[book] = text
    return texts


def _chapter_starts(ordered: Sequence) -> dict[int, int]:
    """The page group each reader chapter starts at, counted through the chapters read: a
    chapter is as long as the furthest page group read in it."""
    lengths: dict[int, int] = {}
    for view in ordered:
        lengths[view.shown.chapter] = max(lengths.get(view.shown.chapter, 0), view.shown.end)
    starts, total = {}, 0
    for chapter in sorted(lengths):
        starts[chapter] = total
        total += lengths[chapter]
    return starts


def window_counts(text: Sequence[BookOccurrence]) -> list[int]:
    """The repeat count k of every occurrence of a book's text (`repeat_counts`)."""
    return repeat_counts(
        [occurrence.unit.lemma for occurrence in text],
        [occurrence.eojeol for occurrence in text],
    )


def presents(texts: dict[str, list[BookOccurrence]]) -> list[Present]:
    """Every page turn with text, in time order."""
    found = []
    for book, text in texts.items():
        first: dict[int, int] = {}
        for index, occurrence in enumerate(text):
            first.setdefault(occurrence.page, index)
        for page, position in first.items():
            occurrence = text[position]
            found.append(
                Present(
                    book,
                    occurrence.shown_at,
                    occurrence.section,
                    page,
                    position,
                    occurrence.groups,
                )
            )
    return sorted(found, key=lambda present: (present.at, present.book, present.page))


def pairs_ahead(text: Sequence[BookOccurrence], present: Present) -> list[int]:
    """The index in the text of each occurrence ahead of the present with an outcome: up to
    the end of the section `SECTIONS_AHEAD` past the present's, on pages first shown at the
    present or later."""
    end = present.position
    while end < len(text) and text[end].section <= present.section + SECTIONS_AHEAD:
        end += 1
    return [
        index
        for index in range(present.position, end)
        if text[index].outcome != GLOSSED and text[index].shown_at >= present.at
    ]


def reading_occasions(texts: dict[str, list[BookOccurrence]]) -> list[Occasion]:
    """Every reading outcome of the books' texts as evidence at its repeat count (`window_counts`);
    an occurrence shown with an inline gloss is no evidence, and a tap made while checks could
    not be recorded is an opening of unknown kind (`evidence_outcome`)."""
    found = []
    for book, text in texts.items():
        for occurrence, count in zip(text, window_counts(text), strict=True):
            if occurrence.outcome == GLOSSED:
                continue
            found.append(
                Occasion(
                    occurrence.unit.lemma,
                    READING,
                    occurrence.outcome_at,
                    occurrence.available_at,
                    occurrence.outcome == NO_TAP,
                    (
                        (
                            READING_GROUP,
                            evidence_outcome(occurrence.outcome, occurrence.outcome_at),
                        ),
                    ),
                    f"{book}/{occurrence.section}",
                    book=book,
                    repeat_count=count,
                )
            )
    return sorted(found, key=lambda occasion: occasion.at)


@dataclass
class PresentFits:
    """The static fit at every present of a reading log and the (present, occurrence) pairs
    ahead of each."""

    texts: dict[str, list[BookOccurrence]]
    presents: list[Present] = field(default_factory=list)  # those with a static fit
    learners: list[StrengthLearner] = field(default_factory=list)  # the fit at each present
    fit_seconds: list[tuple[float, bool]] = field(default_factory=list)  # (seconds, warm start)
    # one row per pair
    present_index: list[int] = field(default_factory=list)
    occurrence_index: list[int] = field(default_factory=list)
    counts: list[int] = field(default_factory=list)

    @property
    def last_fit(self) -> StrengthLearner | None:
        return self.learners[-1] if self.learners else None

    def occurrence(self, row: int) -> BookOccurrence:
        present = self.presents[self.present_index[row]]
        return self.texts[present.book][self.occurrence_index[row]]


def fits_at_presents(
    texts: dict[str, list[BookOccurrence]],
    all_occasions: Sequence[Occasion],
    fit_static: StaticFit,
) -> PresentFits:
    """Fit the static model at every present on the evidence known before it (each fit warm-
    started from the previous one) and collect the pairs ahead of it."""
    counts = {book: window_counts(text) for book, text in texts.items()}
    by_availability = sorted(all_occasions, key=lambda occasion: occasion.available_at)
    available = [occasion.available_at for occasion in by_availability]
    result = PresentFits(texts)
    learner: StrengthLearner | None = None
    known = -1
    for present in presents(texts):
        training = bisect_left(available, present.at)  # evidence known strictly before
        if training != known:
            started = time.perf_counter()
            try:
                learner = fit_static(by_availability[:training], learner)
            except NoObservations:
                continue
            result.fit_seconds.append((time.perf_counter() - started, result.last_fit is not None))
            known = training
        if learner is None:
            continue
        result.presents.append(present)
        result.learners.append(learner)
        number = len(result.presents) - 1
        for index in pairs_ahead(texts[present.book], present):
            result.present_index.append(number)
            result.occurrence_index.append(index)
            result.counts.append(counts[present.book][index])
    return result


@dataclass(frozen=True)
class PairForecast:
    """A pair forecast causally: by the static fit made before the present."""

    present: Present
    occurrence: BookOccurrence
    repeat_count: int
    pages_ahead: int  # pages read between the present's page and the occurrence's
    sections_ahead: int
    tap: float  # forecast P(tap): looked up
    check: float  # forecast P(check): tapped, then marked "just checking"

    @property
    def gloss_opened(self) -> float:
        """Forecast P(tap or check): what the retelling's budget counts."""
        return self.tap + self.check

    @property
    def tapped(self) -> bool:
        return self.occurrence.tapped

    @property
    def checked(self) -> bool:
        return self.occurrence.checked


def causal_forecasts(fits: PresentFits) -> list[PairForecast]:
    """Forecast each present's pairs with the static fit at that present, each occurrence at
    its repeat count, the way the level scorer does (`StrengthLearner.unit_outcomes`)."""
    rows_of = np.asarray(fits.present_index)
    forecasts = []
    for number, present in enumerate(fits.presents):
        rows = np.flatnonzero(rows_of == number)
        if not len(rows):
            continue
        occurrences = [fits.occurrence(row) for row in rows]
        forecast = fits.learners[number].unit_outcomes(
            [o.unit.resolved or o.unit.lemma for o in occurrences],
            [fits.counts[row] for row in rows],
            present.book,
        )
        for row, occurrence, probabilities in zip(rows, occurrences, forecast, strict=True):
            forecasts.append(
                PairForecast(
                    present,
                    occurrence,
                    fits.counts[row],
                    occurrence.page - present.page,
                    occurrence.section - present.section,
                    float(probabilities[TAP_INDEX]),
                    float(probabilities[CHECK_INDEX]),
                )
            )
    return forecasts
