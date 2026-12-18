"""Readings of words as scheduler reviews (lane C), with a time for every occurrence.

The reading log has a time for each page shown, each page turned and each tap on a word
occurrence, and nothing in between. Those are the anchors of where the reader was when:

  - the page shown, at the start of the page's text;
  - each tap made while the page was open, if its word lies further on in the text than the
    anchor kept before it and its time is later (a tap out of reading order is left out as an
    anchor only);
  - the page turned, at the end of the page's text.

An occurrence nobody tapped is one review, graded Good, at a time interpolated between the
two anchors around it in proportion to its place in the text: an estimate, marked as one.
Every tap is a review of its own at its real time: Again when it led to the meaning, Hard
when the reader then marked it "just checking"; a tap undone as a misclick is no review. A tap
that takes a "just checking" mark back turns that review into Again instead of adding one.

Only a page's first completed view yields reviews (`reading_evidence.PageView`), as for the
learner model. Occurrences shown with an inline English gloss, and content words looked up
only as part of a grammar point, yield none.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from leveler.books.rewritten import glossed_word_spans
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import CHECK, NO_TAP, TAP, PageView
from leveler.text.tags import KIND_CONTENT


@dataclass(frozen=True)
class ReadingReview:
    """One review a reading gives the scheduler."""

    word: str  # the lemma the occurrence had when shown
    occurrence: str  # its word id on the page
    page_view: str
    book: str
    chapter: int
    outcome: str  # no_tap, check or tap
    time: datetime
    estimated: bool  # True: interpolated between anchors; False: the tap's own time
    position: float  # the occurrence's place in the page's text, from 0 to 1
    page_shown: datetime
    page_turned: datetime
    tap_event: str | None = None  # the id of the tap event, for a tap

    @property
    def id(self) -> str:
        return f"{self.page_view}/{self.occurrence}/{self.tap_event or 'read'}"


def _positions(shown: ReadingEvent) -> dict[str, float]:
    """word id -> where its span starts in the page window, from 0 (start) to 1 (end)."""
    window_start, window_end = shown.page_window
    length = window_end - window_start
    return {
        word: min(max((start - window_start) / length, 0.0), 1.0)
        for word, (start, _end) in shown.spans.items()
    }


def page_anchors(view: PageView) -> list[tuple[float, datetime]]:
    """(position, time) anchors of a completed page view, increasing in both."""
    shown = view.shown
    positions = _positions(shown)
    turned = max(view.advance.time, shown.time)
    anchors = [(0.0, shown.time)]
    taps = sorted(
        (event for event in view.events if event.kind == "tap" and event.word in positions),
        key=lambda event: event.time,
    )
    for tap in taps:
        position, time = anchors[-1]
        if positions[tap.word] > position and time < tap.time < turned:
            anchors.append((positions[tap.word], tap.time))
    anchors.append((1.0, turned))
    return anchors


def interpolated_time(anchors: Sequence[tuple[float, datetime]], position: float) -> datetime:
    """The time at `position`, on the straight line between the anchors around it."""
    for (before, start), (after, end) in zip(anchors, anchors[1:], strict=False):
        if position <= after:
            share = (position - before) / (after - before) if after > before else 0.0
            return start + (end - start) * share
    return anchors[-1][1]


def _tap_reviews(marks: Sequence[ReadingEvent]) -> list[tuple[ReadingEvent, str]] | None:
    """(tap event, outcome) for the taps on one occurrence that stand as reviews, in time
    order; None when the occurrence is no evidence (a converted old tap on attached grammar)."""
    reviews: list[tuple[ReadingEvent, str]] = []
    previous_kind = None
    for mark in marks:
        if mark.attachment_tap:
            return None
        if mark.kind == "tap":
            if previous_kind == "check" and reviews:
                reviews[-1] = (reviews[-1][0], TAP)  # the check was taken back
            else:
                reviews.append((mark, TAP))
        elif mark.kind == "check" and reviews:
            reviews[-1] = (reviews[-1][0], CHECK)
        elif mark.kind == "undo" and reviews:
            reviews.pop()
        previous_kind = mark.kind
    return reviews


def page_reading_reviews(view: PageView) -> list[ReadingReview]:
    """Every review the first completed view of a page gives, in time order."""
    if not view.first_completion or view.advance is None:
        return []
    shown = view.shown
    positions = _positions(shown)
    anchors = page_anchors(view)
    glossed = glossed_word_spans(shown.context_text)
    in_grammar_point = {
        word for mark in view.marks_events for word in mark.construction or () if word != mark.word
    }
    reviews = []
    for occurrence, (start, _end) in shown.spans.items():
        if shown.kinds[occurrence] != KIND_CONTENT:
            continue
        if any(gloss_start <= start < gloss_end for gloss_start, gloss_end in glossed):
            continue
        marks = [mark for mark in view.marks_events if mark.word == occurrence]
        if not marks and occurrence in in_grammar_point:
            continue
        taps = _tap_reviews(marks)
        if taps is None:
            continue
        base = ReadingReview(
            shown.lemmas[occurrence],
            occurrence,
            str(shown.page_view),
            shown.book,
            shown.chapter,
            NO_TAP,
            interpolated_time(anchors, positions[occurrence]),
            True,
            positions[occurrence],
            shown.time,
            view.advance.time,
        )
        if not taps:
            reviews.append(base)
        for tap, outcome in taps:
            real = replace(base, outcome=outcome, time=tap.time, estimated=False)
            reviews.append(replace(real, tap_event=str(tap.id)))
    return sorted(reviews, key=lambda review: review.time)


def section_eojeol_read(views: Sequence[PageView], book: str, chapter: int) -> int:
    """How many eojeol of a section were read: the groups of its pages' first completed views,
    the pages whose time `section_reading_seconds` counts."""
    return sum(
        view.shown.end - view.shown.start
        for view in views
        if view.first_completion and (view.shown.book, view.shown.chapter) == (book, chapter)
    )


def section_reading_seconds(
    views: Sequence[PageView], book: str, chapter: int, longest_page_seconds: float
) -> float:
    """The measured reading time of a section: the time from shown to turned of each of its
    pages' first completed views (on the page's reading clock, which stops while the menu or
    a word block is over the page), a page counting at most `longest_page_seconds`."""
    total = 0.0
    for view in views:
        shown = view.shown
        if view.first_completion and (shown.book, shown.chapter) == (book, chapter):
            seconds = (view.advance.elapsed_ms - shown.elapsed_ms) / 1000.0
            total += min(max(seconds, 0.0), longest_page_seconds)
    return total
