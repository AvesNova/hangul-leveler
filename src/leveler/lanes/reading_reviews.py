"""Readings of words as scheduler reviews (lane C), with a time for every occurrence.

The reading log has a time for each page shown, each page turned and each tap on a word
occurrence, and nothing in between. Those are the anchors of where the reader was when:

  - the page shown, at the start of the page's text;
  - each tap made while the page was open, if its word lies further on in the text than the
    anchor kept before it and its time is later (a tap out of reading order is left out as an
    anchor only);
  - the page turned, at the end of the page's text.

One meeting is one review. A meeting is one content unit of the page's text, as its units are
now, read for the first time. The meetings and their outcomes are the learner model's own
(`reading_evidence.unit_outcomes`): several stored occurrences that lie in one unit now (an
older analysis cut a word in two) are one meeting, and the reader's last mark on an occurrence,
in any view of the section until another chapter is opened, says how it went, however often the
word was opened:

  no tap, or the last mark an undo (a misclick)   Good
  the last mark "just checking"                   Hard: thought about, and known
  the last mark a tap                             Again: the meaning was needed

So tap, close, tap again, "just checking" is one Hard, and tap, "just checking", tap (the
check taken back, or the word looked up after all) is one Again. A review of an occurrence
that was opened is timed at the first tap after the last undo: the reader tried to recall the
word then, and what they saw after it is no second try. One nobody tapped, or whose taps were
undone, has a time interpolated between the two anchors around it in proportion to its place
in the text: an estimate, marked as one.

A meeting is reviewed once, with its marks as they are when a block takes the readings in
(`WordBlocks.take_readings`). A mark made on it after that, by going back in the section after
the block, reaches the learner model and not the scheduler. A block opened from the menu in
the middle of a page leaves that page for a later block while it has not been turned forward
yet. When it was (the reader flipped past it, or came back to it) and its text counts as read,
every untapped word on it is taken in as not tapped, and a tap made on one of them after the
block reaches the learner model but not the scheduler.

Only the words a view counts, text read for the first time, yield reviews
(`reading_evidence.PageView`). Words shown with an inline English gloss, and content words
looked up only as part of a grammar point, yield none.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import (
    GLOSSED,
    NO_TAP,
    Alignment,
    PageView,
    seconds_on_screen,
    unit_outcomes,
)


@dataclass(frozen=True)
class ReadingReview:
    """One review a reading gives the scheduler."""

    word: str  # the distinct word the unit is
    occurrence: str  # its word id on the page: the first of the stored occurrences in the unit
    page_view: str
    book: str
    chapter: int
    outcome: str  # no_tap, check or tap
    time: datetime
    estimated: bool  # True: interpolated between anchors; False: the tap's own time
    position: float  # the occurrence's place in the page's text, from 0 to 1
    page_shown: datetime
    page_turned: datetime
    occurrences: tuple[str, ...]  # every stored occurrence in the unit
    tap_event: str | None = None  # the id of the tap event that opened it, for a check or tap

    @property
    def meetings(self) -> set[tuple[str, str]]:
        """What is reviewed once: the page view that read the unit with each stored occurrence
        in it. One of them is in the log when the meeting was reviewed, also when the units
        were cut otherwise then."""
        return {(self.page_view, occurrence) for occurrence in self.occurrences}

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
    """(position, time) anchors of a view that counts words, increasing in both."""
    shown = view.shown
    positions = _positions(shown)
    turned = max(view.completed_at, shown.time)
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


def _opening_mark(marks: Sequence[ReadingEvent]) -> ReadingEvent:
    """The first mark after the last undo, of the marks on an occurrence in time order, the
    last of which is no undo: the tap that opened it."""
    undone = max((index for index, mark in enumerate(marks) if mark.kind == "undo"), default=-1)
    return marks[undone + 1]


def page_reading_reviews(view: PageView, alignment: Alignment) -> list[ReadingReview]:
    """The reviews the words a view counts give (`PageView.counted_words`), one per content unit
    at most, in time order. `alignment`: how the page's stored occurrences map onto its units
    (`reading_evidence.page_alignment`)."""
    if not view.first_reading:
        return []
    shown = view.shown
    positions = _positions(shown)
    anchors = page_anchors(view)
    reviews = []
    for meeting in unit_outcomes(view, alignment):
        if meeting.outcome == GLOSSED:
            continue
        first = meeting.word_ids[0]
        review = ReadingReview(
            meeting.unit.word,
            first,
            str(shown.page_view),
            shown.book,
            shown.chapter,
            meeting.outcome,
            interpolated_time(anchors, positions[first]),
            True,
            positions[first],
            shown.time,
            view.completed_at,
            meeting.word_ids,
        )
        if meeting.outcome != NO_TAP:
            opened = (
                _opening_mark([mark for mark in view.marks_events if mark.word == occurrence])
                for occurrence in meeting.word_ids
                if view.outcome(occurrence) == meeting.outcome
            )
            tap = min(opened, key=lambda mark: mark.time)
            review = replace(review, time=tap.time, estimated=False, tap_event=str(tap.id))
        reviews.append(review)
    return sorted(reviews, key=lambda review: review.time)


def section_eojeol_read(views: Sequence[PageView], book: str, chapter: int) -> int:
    """How many eojeol of a section were read: the page groups its views read first, the
    views whose time `section_reading_seconds` counts."""
    return sum(
        view.counted_groups
        for view in views
        if (view.shown.book, view.shown.chapter) == (book, chapter)
    )


def section_reading_seconds(
    views: Sequence[PageView], book: str, chapter: int, longest_page_seconds: float
) -> float:
    """The measured reading time of a section: the time every view of it was on screen
    (`seconds_on_screen`, on the page's reading clock, which stops while the menu or a word
    block is over the page), a view counting at most `longest_page_seconds`."""
    return sum(
        min(seconds_on_screen(view.events), longest_page_seconds)
        for view in views
        if (view.shown.book, view.shown.chapter) == (book, chapter)
    )
