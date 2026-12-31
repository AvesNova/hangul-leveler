"""Derive the outcomes of text that was read, and gloss exposures, from the raw reader log.

The log records what a page showed (the whole paragraphs it was cut from, its window in them and
the word spans). Which distinct word each occurrence is evidence about is derived here from the
units a `PageResolver` gives for the page: those of the per-word record of the text the page
showed when there is one, else the current analysis of the stored context. Only occurrences
that are content words there are vocabulary evidence; taps on grammar, titles and names stay in
the raw log. A word
shown with an inline English gloss (가운(gown), in rewritten books) is no evidence either way:
not tapping it says nothing about knowing it.
"""

import logging
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime
from itertools import pairwise
from statistics import median
from typing import NamedTuple
from uuid import UUID

from leveler.books.blocks import PAGE_GROUP
from leveler.books.rewritten import glossed_word_spans
from leveler.learner.reading_events import ReadingEvent
from leveler.text.lexicon.table import Resolved
from leveler.text.lexicon.words import spelled
from leveler.text.tags import KIND_CONTENT

logger = logging.getLogger(__name__)


class ResolvedSpan(NamedTuple):
    """A tappable unit found in a page context: character span, dictionary form, kind, (when
    the analysis provides it) the full resolution the level scorer reads, and the distinct word
    evidence about it is booked under."""

    start: int
    end: int
    lemma: str
    kind: str = KIND_CONTENT
    resolved: Resolved | None = None
    word: str = ""  # set for every content unit

    @classmethod
    def unresolved(cls, start: int, end: int, lemma: str) -> "ResolvedSpan":
        """A content unit known only by its stored dictionary form: the word spelled so."""
        return cls(start, end, lemma, KIND_CONTENT, None, spelled(lemma))


# a page's "shown" event -> the tappable units of its context, with their character spans in it.
PageResolver = Callable[[ReadingEvent], list[ResolvedSpan]]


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


class Alignment(NamedTuple):
    """How a page's stored occurrences map onto the current analysis."""

    # word id -> current unit, for occurrences that are content words now. An unaligned
    # occurrence gets a unit made from its stored span and lemma, without a resolution.
    units: dict[str, ResolvedSpan]
    unaligned: list[str]  # no current unit overlaps: the stored lemma is used, as spelled
    excluded: dict[str, str]  # word id -> current kind, for occurrences that are not content

    @property
    def lemmas(self) -> dict[str, str]:
        """word id -> dictionary form, for occurrences that are content words now."""
        return {word: unit.lemma for word, unit in self.units.items()}

    @property
    def words(self) -> dict[str, str]:
        """word id -> distinct word, for occurrences that are content words now."""
        return {word: unit.word for word, unit in self.units.items()}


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
            units[word_id] = ResolvedSpan.unresolved(start, end, shown.lemmas[word_id])
        elif chosen.kind == KIND_CONTENT:
            units[word_id] = chosen
        else:
            excluded[word_id] = chosen.kind
    return Alignment(units, unaligned, excluded)


def page_alignment(shown: ReadingEvent, resolve_page: PageResolver) -> Alignment:
    """How the occurrences a page logged map onto the units `resolve_page` gives for it."""
    return align_occurrences(shown, resolve_page(shown))


# Outcomes of an occurrence, from the reader's last action on it (see PageView.outcome).
TAP = "tap"
CHECK = "check"  # tapped, then marked "just checking": not totally sure, between tap and no tap
NO_TAP = "no_tap"
GLOSSED = "glossed"  # shown with an inline English gloss: no evidence, whatever the reader did
MARK_KINDS = frozenset({"tap", "undo", "check"})


# A page group was read, not flipped past, once it has been on screen for at least this share
# of the reader's usual time per page group (the median over the groups they read last).
READING_PACE_SHARE = 0.25
PACE_GROUPS = 5000  # the page groups read last that the usual pace is taken from
# Until the reader has read this many page groups, the usual pace is that of the readers the
# project is for (intermediate learners): the owner's median over 179 pages was 2.4.
GROUPS_FOR_OWN_PACE = 1000
USUAL_SECONDS_PER_GROUP_AT_FIRST = 2.0


@dataclass(frozen=True)
class PageView:
    """One view of a page: its "shown" event and the page's events from then on.

    A view ends when its page is first turned forward (`advance`), else at the first event of the
    next page view of the same visit, normally its "shown": the app logs nothing at a swipe back,
    nor at a second turn of a page. The last view of a visit ends at its own last event. Time after
    the first turn is left out because the page may then lie under the end of the section (its
    quiz, in old logs on a running clock, or the wait for the next section).

    A page is only a window on a section's text, cut by the screen and the type size of the
    moment, and one page is often seen in several views (the app comes back to the front, the
    layout changes), so nothing is counted per page or per view. Each page group of a section's
    text (a run of non-whitespace characters) collects the time it was on screen, a view's time
    shared equally among its groups. A group is read once the reader has turned a page holding
    it forward (`advance`) and it has been on screen long enough (`READING_PACE_SHARE`); until
    then it is still being read, or was only flipped past. Neither is enough alone: an app that
    lost its memory of turned pages logs their turns again while the reader flips through them.

    A group counts once, in the view at whose end it was first read: `counted_words` are that
    view's stored occurrences in those groups, read at `completed_at`, and only they yield
    outcomes (later views of text the reader already knows are not fresh evidence). Their
    outcomes follow the last tap or check on them that was not undone (`marks_events`), in any
    view of the section, whenever it was. An undo takes back every earlier mark on its word, in
    whatever view: the evidence agrees with the marks the page shows."""

    shown: ReadingEvent
    events: list[ReadingEvent]  # from the shown event on, in order
    advance: ReadingEvent | None
    end: ReadingEvent  # the event the view ended at: its own, or the next view's first
    counted_words: frozenset[str] = frozenset()
    counted_groups: int = 0  # the page groups of the section first read in this view
    completed_at: datetime | None = None  # when they were read: the view's end
    # the taps and checks on the counted words not undone, by time, under this view's word ids
    marks_events: list[ReadingEvent] = field(default_factory=list)
    # word id -> the last tap, check or undo on it, undone or not: its outcome was open until then
    last_marked_at: dict[str, datetime] = field(default_factory=dict)

    @property
    def first_reading(self) -> bool:
        """Whether text of the section was read for the first time in this view."""
        return self.counted_groups > 0

    @property
    def seconds_on_screen(self) -> float:
        """From "shown" to the view's end on the reading clock (`elapsed_ms`), less the stretches
        between "hidden" and "visible"."""
        total = 0.0
        since: float | None = self.shown.elapsed_ms
        for event in self.events:
            if event.elapsed_ms > self.end.elapsed_ms:
                break
            if event.kind == "hidden" and since is not None:
                total += event.elapsed_ms - since
                since = None
            elif event.kind == "visible" and since is None:
                since = event.elapsed_ms
        if since is not None:
            total += self.end.elapsed_ms - since
        return total / 1000.0

    def marks_on(self, word_id: str) -> list[ReadingEvent]:
        """The standing taps and checks made on the occurrence itself, by time."""
        return [
            mark
            for mark in self.marks_events
            if mark.word == word_id and word_id in _marked_words(mark)
        ]

    def outcome(self, word_id: str) -> str | None:
        """tap, check or no_tap from the last mark on the occurrence. None for an attachment tap
        (from converted old logs: a tap on the grammar attached to the word, neither a tap on it
        nor a sign it was known) and for a word marked only as part of a grammar point it belongs
        to."""
        marks = self.marks_on(word_id)
        if not marks and any(word_id in (e.construction or ()) for e in self.marks_events):
            return None  # only looked up as part of a grammar point
        if not marks:
            return NO_TAP
        if marks[-1].attachment_tap:
            return None
        return TAP if marks[-1].kind == "tap" else CHECK


class UnitOutcome(NamedTuple):
    """The outcome of one current content unit of text that was read."""

    word_ids: tuple[str, ...]  # the stored occurrences that lie in it, in page order
    unit: ResolvedSpan
    outcome: str  # tap | check | no_tap | glossed
    at: datetime  # of the tap or check that decided it, or when the word was read without one
    # when it was known: when read, or at the last mark or undo on it, if later
    available_at: datetime

    @property
    def tapped(self) -> bool:
        return self.outcome == TAP


def unit_outcomes(view: PageView, alignment: Alignment) -> list[UnitOutcome]:
    """One outcome per current content unit among the words a view counts (`counted_words`).

    Several stored occurrences can lie in one current unit (an older analysis split 이병 into
    이 and 병): together they are one sighting of it. It was tapped if any of them was, else
    checked if any was; an attachment tap on any of them leaves it without evidence. A unit in
    a glossed word is `GLOSSED` (callers count its appearance but take no evidence from it)."""
    groups: dict[tuple[int, int], list[str]] = {}
    for word_id, unit in alignment.units.items():
        if word_id in view.counted_words:
            groups.setdefault((unit.start, unit.end), []).append(word_id)
    read_at = view.completed_at
    glossed = glossed_word_spans(view.shown.context_text)
    result = []
    for word_ids in groups.values():
        outcomes = [view.outcome(word_id) for word_id in word_ids]
        unit = alignment.units[word_ids[0]]
        if any(start <= unit.start < end for start, end in glossed):
            result.append(UnitOutcome(tuple(word_ids), unit, GLOSSED, read_at, read_at))
            continue
        known = max(read_at, *(view.last_marked_at.get(word, read_at) for word in word_ids))
        for kind in (TAP, CHECK):
            if kind in outcomes:
                pairs = zip(word_ids, outcomes, strict=True)
                decided = max(view.marks_on(w)[-1].time for w, o in pairs if o == kind)
                result.append(UnitOutcome(tuple(word_ids), unit, kind, decided, known))
                break
        else:
            if None not in outcomes:
                result.append(UnitOutcome(tuple(word_ids), unit, NO_TAP, read_at, known))
    return result


def page_views(events: Iterable[ReadingEvent]) -> list[PageView]:
    """Every page view in the log that has a "shown" event, in the order the pages were shown."""
    views = _timed_views(events)
    marks_by_section: dict[tuple, list[ReadingEvent]] = {}
    for view in views:
        marks_by_section.setdefault(_section_of(view.shown), []).extend(
            event for event in view.events if event.kind in MARK_KINDS
        )
    for marks in marks_by_section.values():
        marks.sort(key=lambda event: event.time)

    seconds: dict[tuple, dict[int, float]] = {}  # section -> page group -> time on screen
    turned: dict[tuple, set[int]] = {}  # the groups of pages turned forward
    read: dict[tuple, set[int]] = {}
    paces: list[float] = []  # the time on screen of each group read, when it was read
    result = []
    for view in views:
        shown = view.shown
        section = _section_of(shown)
        groups = range(shown.start, shown.end)
        on_screen = seconds.setdefault(section, {})
        seconds_each = view.seconds_on_screen / len(groups)
        for group in groups:
            on_screen[group] = on_screen.get(group, 0.0) + seconds_each
        if view.advance is not None:
            turned.setdefault(section, set()).update(groups)
        enough = READING_PACE_SHARE * _usual_pace(paces)
        fresh = {
            group
            for group in turned.get(section, set()).intersection(groups)
            if on_screen[group] >= enough and group not in read.get(section, set())
        }
        if not fresh:
            result.append(view)
            continue
        read.setdefault(section, set()).update(fresh)
        paces.extend(on_screen[group] for group in sorted(fresh))
        counted = frozenset(
            word for word, group in _groups_of_words(shown).items() if group in fresh
        )
        moved = (_under_the_words_of(shown, event) for event in marks_by_section[section])
        marks = [event for event in moved if event is not None]
        marks_events = [
            mark for mark in _standing_marks(marks) if not counted.isdisjoint(_marked_words(mark))
        ]
        result.append(
            replace(
                view,
                counted_words=counted,
                counted_groups=len(fresh),
                completed_at=view.end.time,
                marks_events=marks_events,
                last_marked_at={word: e.time for e in marks for word in _marked_words(e)},
            )
        )
    return result


def _timed_views(events: Iterable[ReadingEvent]) -> list[PageView]:
    """The views of a log with their ends, nothing counted yet, in the order they were shown.
    A view without a "shown" event says nothing about its text: it is left out, with a warning."""
    by_view: dict[UUID, list[ReadingEvent]] = {}
    first_events: dict[UUID, list[ReadingEvent]] = {}  # visit -> the first of each of its views
    for event in sorted({event.id: event for event in events}.values(), key=_on_the_clock):
        if event.page_view not in by_view:
            first_events.setdefault(event.visit, []).append(event)
        by_view.setdefault(event.page_view, []).append(event)
    start_of_next = {
        first.page_view: following
        for visit in first_events.values()
        for first, following in pairwise(visit)
    }
    views = []
    for page_view, page in by_view.items():
        first = next((index for index, event in enumerate(page) if event.kind == "shown"), None)
        if first is None:
            continue
        since_shown = page[first:]
        advance = next((event for event in since_shown if event.kind == "advance"), None)
        end = advance or start_of_next.get(page_view) or since_shown[-1]
        views.append(PageView(page[first], since_shown, advance, end))
    if len(views) < len(by_view):
        logger.warning(
            "%d page views without a shown event were left out", len(by_view) - len(views)
        )
    return sorted(views, key=lambda view: view.shown.time)


def _standing_marks(marks: Iterable[ReadingEvent]) -> list[ReadingEvent]:
    """The taps and checks not undone, of a section's marks in time order. An undo takes back
    every earlier mark on its word (or on all units of the grammar point it was tapped as part of;
    a mark on a grammar point stands for the units not undone), not the last tap alone: the page
    keeps its marks from view to view, the undo button is reached by tapping the marked word
    again, and after the undo the page shows it unmarked."""
    standing: list[ReadingEvent] = []
    for event in marks:
        if event.kind == "undo":
            remaining = (_without(mark, _marked_words(event)) for mark in standing)
            standing = [mark for mark in remaining if mark is not None]
        else:
            standing.append(event)
    return standing


def _without(mark: ReadingEvent, undone: set[str]) -> ReadingEvent | None:
    """What is left of a mark once `undone` words are unmarked; None when nothing is."""
    if undone.isdisjoint(_marked_words(mark)):
        return mark
    left = [word for word in mark.construction or [] if word not in undone]
    return mark.model_copy(update={"construction": left}) if left else None


def _marked_words(mark: ReadingEvent) -> set[str]:
    return set(mark.construction or [mark.word])


def _on_the_clock(event: ReadingEvent) -> tuple[float, datetime]:
    """Order within a visit: by its reading clock, and by time while that stands still (a page
    laid out again under the menu)."""
    return event.elapsed_ms, event.time


def _section_of(shown: ReadingEvent) -> tuple:
    """The section text a view is a window on (the version names the text)."""
    return (shown.book, shown.chapter, shown.version)


def _usual_pace(paces: list[float]) -> float:
    """The reader's usual seconds on screen per page group: the median over the groups they
    read last, before this view."""
    if len(paces) < GROUPS_FOR_OWN_PACE:
        return USUAL_SECONDS_PER_GROUP_AT_FIRST
    return median(paces[-PACE_GROUPS:])


def _groups_of_words(shown: ReadingEvent) -> dict[str, int]:
    """word id -> the page group of the section each stored occurrence of a view starts in."""
    window_start = shown.page_window[0] if shown.page_window else 0
    window = shown.context_text[window_start:]
    starts = [window_start + match.start() for match in PAGE_GROUP.finditer(window)]
    return {
        word: shown.start + max(bisect_right(starts, start) - 1, 0)
        for word, (start, _end) in shown.spans.items()
    }


def _under_the_words_of(shown: ReadingEvent, mark: ReadingEvent) -> ReadingEvent | None:
    """A mark of the section as a mark on the stored occurrences of the view `shown`.

    A mark carries the word id of the analysis of its day (paragraph:offset). When that is not
    an occurrence of this view (the analysis changed between the two views), the occurrence
    holding that position takes it; None when there is none. The words of a grammar point
    (`construction`) are moved the same way."""
    if mark.word in shown.spans and all(word in shown.spans for word in mark.construction or ()):
        return mark
    holder = _holders(shown)
    word = holder.get(_position(mark.word))
    if word is None:
        return None
    construction = None
    if mark.construction is not None:
        moved = (holder.get(_position(member)) for member in mark.construction)
        construction = list(dict.fromkeys(member for member in moved if member is not None))
    return mark.model_copy(update={"word": word, "construction": construction})


def _position(word: str) -> tuple[int, int]:
    paragraph, offset = word.split(":")
    return int(paragraph), int(offset)


def _holders(shown: ReadingEvent) -> dict[tuple[int, int], str]:
    """(paragraph, offset) -> the stored occurrence of the view that covers that character."""
    return {
        (paragraph, offset + step): word
        for word, (start, end) in shown.spans.items()
        for paragraph, offset in [_position(word)]
        for step in range(end - start)
    }


def reading_evidence(
    events: Iterable[ReadingEvent], resolve_page: PageResolver
) -> list[ReadingEvidence]:
    """Re-resolve every shown page's stored text with `resolve_page`; log unaligned occurrences.

    Outcomes come from the words each view counts (see `PageView`); gloss exposures of every
    view are kept."""
    evidence = []
    unaligned_count = 0
    for view in page_views(events):
        alignment = align_occurrences(view.shown, resolve_page(view.shown))
        unaligned_count += len(alignment.unaligned)
        evidence.extend(_page_evidence(view, alignment))
    if unaligned_count:
        logger.warning("%d stored occurrences used their logged lemma (unaligned)", unaligned_count)
    return sorted(evidence, key=lambda item: item.time)


def _page_evidence(view: PageView, alignment: Alignment) -> Iterable[ReadingEvidence]:
    """Gloss exposures of one page view and the tap, check or no-tap outcomes of the words it
    counts (one per current unit, see `unit_outcomes`)."""
    shown = view.shown
    words = alignment.words
    for event in view.events:
        word = words.get(event.word)
        if event.kind == "gloss" and word and event.meaning_shown:
            yield ReadingEvidence(word, shown.book, shown.chapter, event.time, event.time, "gloss")
    if not view.first_reading:
        return
    for outcome in sorted(unit_outcomes(view, alignment), key=lambda item: item.unit.start):
        if outcome.outcome == GLOSSED:
            continue
        yield ReadingEvidence(
            outcome.unit.word,
            shown.book,
            shown.chapter,
            outcome.at,
            outcome.available_at,
            outcome.outcome,
            shown.time,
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
        alignment = align_occurrences(shown, resolve_page(shown))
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
