"""What a page read tells the memories of its words, with a time for every occurrence.

The reading log has a time for each page shown, each page turned and each tap on a word
occurrence, and nothing in between. Those are the anchors of where the reader was when:

  - the page shown, at the start of the page's text;
  - each tap made while the page was open, if its word lies further on in the text than the
    anchor kept before it and its time is later (a tap out of reading order is left out as an
    anchor only);
  - the page turned, at the end of the page's text.

One meeting is one event of the word (`word_memory.WordEvent`). A meeting is one content unit of the
page's text, as its units are now, read for the first time. The meetings and their outcomes are the
learner model's own (`reading_evidence.unit_outcomes`): several stored occurrences that lie in one
unit now (an older analysis cut a word in two) are one meeting, and the reader's last mark on an
occurrence, in any view of the section, says how it went, however often the word was opened:

  no tap, or none that was not undone             read without a tap
  the last mark "just checking"                   Hard: thought about, and known
  the last mark a tap                             Again: the meaning was needed

So tap, close, tap again, "just checking" is one Hard, and tap, "just checking", tap (the
check taken back, or the word looked up after all) is one Again. An occurrence that was marked is
timed at that last mark, as in the learner model. One nobody tapped, or whose taps were undone, has
a time interpolated between the two anchors around it in proportion to its place in the text.

A page is evidence once it counts as read (`reading_evidence.PageView`), for the memories as for
the learner model. Words shown with an inline English gloss, and content words looked up only as
part of a grammar point, give no event. Nor do a book's own words (its names, learner/own_words.py):
they are evidence for the learner model but never a card, so they have no memory.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from leveler.learner.own_words import is_own
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import (
    GLOSSED,
    NO_TAP,
    Alignment,
    PageView,
    unit_outcomes,
)
from leveler.scheduling.card_memory import READING_GRADES
from leveler.study.word_memory import FROM_READING, WordEvent


def _positions(shown: ReadingEvent) -> dict[str, float]:
    """word id -> where its span starts in the page window, from 0 (start) to 1 (end)."""
    window_start, window_end = shown.page_window or (0, len(shown.context_text))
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


def page_events(view: PageView, alignment: Alignment) -> list[WordEvent]:
    """The events of the words a view counts (`PageView.counted_words`), one per content unit at
    most, none for a name. `alignment`: how the page's stored occurrences map onto its units
    (`reading_evidence.page_alignment`)."""
    if not view.first_reading:
        return []
    positions, anchors = _positions(view.shown), page_anchors(view)
    events = []
    for meeting in unit_outcomes(view, alignment):
        if meeting.outcome == GLOSSED or is_own(meeting.unit.word):
            continue
        first = meeting.word_ids[0]
        if meeting.outcome == NO_TAP:
            id_ = f"{view.shown.page_view}/{first}"
            at = interpolated_time(anchors, positions[first])
        else:
            # Under the id of its first mark: a later mark on the word is no new event of it.
            marks = [mark for word in meeting.word_ids for mark in view.marks_on(word)]
            opened = min(marks, key=lambda mark: mark.time)
            id_, at = str(opened.id), meeting.at
        grade = READING_GRADES[meeting.outcome]
        events.append(WordEvent(meeting.unit.word, id_, at, grade, FROM_READING))
    return events
