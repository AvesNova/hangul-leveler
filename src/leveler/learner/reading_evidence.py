"""Derive completed-page outcomes and gloss exposures from the raw reader log.

The log records what a page showed (the whole paragraphs it was cut from, its window in them and
the word spans). Which lemma each occurrence is evidence about is derived here by re-resolving
that context with the current analysis. Only occurrences that are content words in the current
analysis are vocabulary evidence; taps on grammar, titles and names stay in the raw log. A word
shown with an inline English gloss (가운(gown), in rewritten books) is no evidence either way:
not tapping it says nothing about knowing it.
"""

import logging
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from itertools import groupby
from typing import NamedTuple

from leveler.books.rewritten import glossed_word_spans
from leveler.learner.reading_events import ReadingEvent
from leveler.text.lexicon.table import Resolved
from leveler.text.tags import KIND_CONTENT

logger = logging.getLogger(__name__)


class ResolvedSpan(NamedTuple):
    """A tappable unit found in a page context: character span, lemma, kind and (when the
    analysis provides it) the full resolution the level scorer reads."""

    start: int
    end: int
    lemma: str
    kind: str = KIND_CONTENT
    resolved: Resolved | None = None


# (book, page context) -> the tappable units of that context, with their character spans.
PageResolver = Callable[[str, str], list[ResolvedSpan]]


@dataclass(frozen=True)
class ReadingEvidence:
    """One occurrence outcome or gloss exposure. A gloss has no binary score."""

    word: str
    book: str
    chapter: int
    time: datetime
    available_at: datetime
    outcome: str
    page_shown_at: datetime | None = None
    # The scoring window is the chapter: it is scored once, when its first page is shown, before
    # any of its taps. `window_start` is that moment; `appearance` counts the word's earlier
    # outcomes in the chapter, in reading order, which are unknown when the chapter is scored.
    window_start: datetime | None = None
    appearance: int = 0


class Alignment(NamedTuple):
    """How a page's stored occurrences map onto the current analysis."""

    # word id -> current unit, for occurrences that are content words now. An unaligned
    # occurrence gets a unit made from its stored span and lemma, without a resolution.
    units: dict[str, ResolvedSpan]
    unaligned: list[str]  # no current unit overlaps: the stored lemma is used
    excluded: dict[str, str]  # word id -> current kind, for occurrences that are not content

    @property
    def lemmas(self) -> dict[str, str]:
        """word id -> lemma, for occurrences that are content words now."""
        return {word: unit.lemma for word, unit in self.units.items()}


def align_occurrences(shown: ReadingEvent, resolved: list[ResolvedSpan]) -> Alignment:
    """Map each stored occurrence to the current unit it belongs to.

    For each stored span, in order of preference: the resolved unit with exactly that span; else
    the overlapping unit that contains the span's first character (a stored span that now covers
    several units belongs to the one it starts in); else the earliest overlapping unit. A span
    that aligns to a unit that is not content now is excluded (never mapped to a content word).
    With no overlapping unit at all the stored lemma is kept and the occurrence is unaligned.
    """
    units = {}
    unaligned = []
    excluded = {}
    for word_id, (start, end) in shown.spans.items():
        overlapping = [unit for unit in resolved if unit.start < end and unit.end > start]
        exact = [unit for unit in overlapping if (unit.start, unit.end) == (start, end)]
        first = [unit for unit in overlapping if unit.start <= start < unit.end]
        chosen = next(iter(exact or first or overlapping), None)
        if chosen is None:
            unaligned.append(word_id)
            units[word_id] = ResolvedSpan(start, end, shown.lemmas[word_id])
        elif chosen.kind == KIND_CONTENT:
            units[word_id] = chosen
        else:
            excluded[word_id] = chosen.kind
    return Alignment(units, unaligned, excluded)


# Outcomes of an occurrence, from the reader's last action on it (see PageView.outcome).
TAP = "tap"
CHECK = "check"  # tapped to confirm a guess, then marked "just checking": the reader knew it
NO_TAP = "no_tap"
GLOSSED = "glossed"  # shown with an inline English gloss: no evidence, whatever the reader did
MARK_KINDS = frozenset({"tap", "undo", "check"})


@dataclass(frozen=True)
class PageView:
    """One view of a page: its "shown" event and the events from then until it was left.

    `advance` is the event that completed the page (None if it was never completed). Only the
    first completed view of a page (book, chapter, version, start, end) yields outcomes: later
    views of text the reader already knows are not fresh evidence. Its outcomes count every tap
    on the page's occurrences, in any view of the page, from its first view until the reader
    starts another chapter of the book (`marks_events`): going back to check a word after
    reading on is part of reading the section."""

    shown: ReadingEvent
    events: list[ReadingEvent]  # from the shown event on, in order, up to and including advance
    advance: ReadingEvent | None
    first_completion: bool
    marks_events: list[ReadingEvent] = field(default_factory=list)  # tap, undo, check, by time

    def marks(self) -> dict[str, ReadingEvent]:
        """word id -> the reader's last tap, undo or check on it."""
        return {event.word: event for event in self.marks_events}

    def outcome(self, word_id: str) -> str | None:
        """tap, check or no_tap from the last action on the occurrence; an undo is a misclick,
        the same as no tap. None for an attachment tap (from converted old logs: a tap on the
        grammar attached to the word, neither a tap on it nor a sign it was known) and for a word
        marked only as part of a grammar point it belongs to."""
        mark = self.marks().get(word_id)
        if mark is None and any(word_id in (e.construction or ()) for e in self.marks_events):
            return None  # only looked up as part of a grammar point
        if mark is None or mark.kind == "undo":
            return NO_TAP
        if mark.attachment_tap:
            return None
        return TAP if mark.kind == "tap" else CHECK


class UnitOutcome(NamedTuple):
    """The outcome of one current content unit of a completed page."""

    word_ids: tuple[str, ...]  # the stored occurrences that lie in it, in page order
    unit: ResolvedSpan
    outcome: str  # tap | check | no_tap | glossed
    at: datetime  # the first tap or check, or the page's completion when neither

    @property
    def tapped(self) -> bool:
        return self.outcome == TAP


def unit_outcomes(view: PageView, alignment: Alignment) -> list[UnitOutcome]:
    """One outcome per current content unit of a completed page view.

    Several stored occurrences can lie in one current unit (an older analysis split 이병 into
    이 and 병): together they are one sighting of it. It was tapped if any of them was, else
    checked if any was; an attachment tap on any of them leaves it without evidence. A unit in
    a glossed word is `GLOSSED` (callers count its appearance but take no evidence from it)."""
    groups: dict[tuple[int, int], list[str]] = {}
    for word_id, unit in alignment.units.items():
        groups.setdefault((unit.start, unit.end), []).append(word_id)
    marks = view.marks()
    glossed = glossed_word_spans(view.shown.context_text)
    result = []
    for word_ids in groups.values():
        outcomes = [view.outcome(word_id) for word_id in word_ids]
        unit = alignment.units[word_ids[0]]
        if any(start <= unit.start < end for start, end in glossed):
            result.append(UnitOutcome(tuple(word_ids), unit, GLOSSED, view.advance.time))
            continue
        for kind in (TAP, CHECK):
            if kind in outcomes:
                pairs = zip(word_ids, outcomes, strict=True)
                first = min(marks[w].time for w, o in pairs if o == kind)
                result.append(UnitOutcome(tuple(word_ids), unit, kind, first))
                break
        else:
            if None not in outcomes:
                result.append(UnitOutcome(tuple(word_ids), unit, NO_TAP, view.advance.time))
    return result


def page_views(events: Iterable[ReadingEvent]) -> list[PageView]:
    """Every page view in the log that has a "shown" event, in the order the pages were shown."""
    pages = sorted({event.id: event for event in events}.values(), key=lambda e: e.page_view)
    views = []
    for _, page in groupby(pages, key=lambda event: event.page_view):
        ordered = sorted(page, key=lambda event: event.elapsed_ms)
        shown = next((event for event in ordered if event.kind == "shown"), None)
        if shown is None:
            continue
        after = [event for event in ordered if event.elapsed_ms >= shown.elapsed_ms]
        advance = next((event for event in after if event.kind == "advance"), None)
        if advance is not None:
            after = after[: after.index(advance) + 1]
        views.append((shown, after, advance))
    views.sort(key=lambda view: view[0].time)

    def page_of(shown: ReadingEvent) -> tuple:
        return (shown.book, shown.chapter, shown.version, shown.start, shown.end)

    marks_by_page: dict[tuple, list[ReadingEvent]] = {}
    for shown, after, _ in views:
        marks_by_page.setdefault(page_of(shown), []).extend(
            event for event in after if event.kind in MARK_KINDS and event.word is not None
        )
    chapter_starts: dict[str, list[tuple[datetime, int]]] = {}
    for shown, _, _ in views:
        chapter_starts.setdefault(shown.book, []).append((shown.time, shown.chapter))

    def window_end(shown: ReadingEvent, completed: datetime) -> datetime | None:
        """When the reader first showed another chapter of the book after `completed`."""
        return next(
            (
                time
                for time, chapter in chapter_starts[shown.book]
                if time > completed and chapter != shown.chapter
            ),
            None,
        )

    completed_pages = set()
    result = []
    for shown, after, advance in views:
        page = page_of(shown)
        first = advance is not None and page not in completed_pages
        marks_events: list[ReadingEvent] = []
        if first:
            completed_pages.add(page)
            end = window_end(shown, advance.time)
            marks_events = sorted(
                (e for e in marks_by_page[page] if end is None or e.time < end),
                key=lambda event: event.time,
            )
        result.append(PageView(shown, after, advance, first, marks_events))
    return result


def reading_evidence(
    events: Iterable[ReadingEvent], resolve_page: PageResolver
) -> list[ReadingEvidence]:
    """Re-resolve every shown page's stored text with `resolve_page`; log unaligned occurrences.

    Outcomes come from each page's first completed view (see `PageView`); gloss exposures of
    every view are kept."""
    evidence = []
    unaligned_count = 0
    windows: dict[tuple[str, int], ScoringWindow] = {}
    for view in page_views(events):
        alignment = align_occurrences(
            view.shown, resolve_page(view.shown.book, view.shown.context_text)
        )
        unaligned_count += len(alignment.unaligned)
        window = chapter_window(windows, view)
        evidence.extend(_page_evidence(view, alignment, window))
    if unaligned_count:
        logger.warning("%d stored occurrences used their logged lemma (unaligned)", unaligned_count)
    return sorted(evidence, key=lambda item: item.time)


@dataclass
class ScoringWindow:
    """A chapter as the level scorer sees it: scored at `start` (its first completed page was
    shown), with the appearances of each word so far, whose outcomes are unknown at `start`."""

    start: datetime
    appearances: Counter = field(default_factory=Counter)

    def next_appearance(self, lemma: str) -> int:
        """The number of earlier appearances of `lemma`, counting this one from now on."""
        number = self.appearances[lemma]
        self.appearances[lemma] += 1
        return number


def chapter_window(
    windows: dict[tuple[str, int], ScoringWindow], view: PageView
) -> ScoringWindow | None:
    """The scoring window of a page view's outcomes, opened by the chapter's first completed
    page (views must come in the order shown); None for a view without outcomes."""
    if not view.first_completion:
        return None
    key = (view.shown.book, view.shown.chapter)
    if key not in windows:
        windows[key] = ScoringWindow(view.shown.time)
    return windows[key]


def _page_evidence(
    view: PageView, alignment: Alignment, window: ScoringWindow | None
) -> Iterable[ReadingEvidence]:
    """Gloss exposures of one page view and, on its first completion, its tap, check or no-tap
    outcomes (one per current unit, see `unit_outcomes`)."""
    shown = view.shown
    lemmas = alignment.lemmas
    for event in view.events:
        word = lemmas.get(event.word)
        if event.kind == "gloss" and word and event.meaning_shown:
            yield ReadingEvidence(word, shown.book, shown.chapter, event.time, event.time, "gloss")
    if window is None:
        return
    # Known once the page is completed, or at the last tap or check counted on it, if later.
    available = max([view.advance.time, *(event.time for event in view.marks_events)])
    for outcome in sorted(unit_outcomes(view, alignment), key=lambda item: item.unit.start):
        lemma = outcome.unit.lemma
        appearance = window.next_appearance(lemma)  # a glossed use is still an appearance
        if outcome.outcome == GLOSSED:
            continue
        yield ReadingEvidence(
            lemma,
            shown.book,
            shown.chapter,
            outcome.at,
            available,
            outcome.outcome,
            shown.time,
            window.start,
            appearance,
        )


@dataclass(frozen=True)
class AlignmentAudit:
    """How the current analysis treats the stored occurrences of a log."""

    pages: int
    occurrences: int
    unaligned: int  # no current unit overlaps: the stored lemma is used
    changed: int  # aligned to a content word, but the current lemma differs from the stored one
    excluded: Counter  # aligned to a unit that is not content now, by its current kind


def alignment_audit(events: Iterable[ReadingEvent], resolve_page: PageResolver) -> AlignmentAudit:
    """Count stored occurrences the current analysis cannot align, reads differently or excludes."""
    pages = occurrences = unaligned = changed = 0
    excluded: Counter = Counter()
    for shown in (event for event in events if event.kind == "shown"):
        alignment = align_occurrences(shown, resolve_page(shown.book, shown.context_text))
        pages += 1
        occurrences += len(shown.spans)
        unaligned += len(alignment.unaligned)
        excluded.update(alignment.excluded.values())
        changed += sum(
            lemma != shown.lemmas[word]
            for word, lemma in alignment.lemmas.items()
            if word not in alignment.unaligned
        )
    return AlignmentAudit(pages, occurrences, unaligned, changed, excluded)
