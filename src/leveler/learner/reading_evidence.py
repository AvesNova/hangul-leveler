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
from dataclasses import dataclass, field
from datetime import datetime
from itertools import groupby
from statistics import median
from typing import NamedTuple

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


def page_words(shown: ReadingEvent, resolve_page: PageResolver) -> dict[str, str]:
    """word id -> the distinct word it is, for the occurrences a page logged that are content
    words in the units `resolve_page` gives for it."""
    return align_occurrences(shown, resolve_page(shown)).words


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
    """One view of a page: its "shown" event and the events from then until it was left.

    A page is only a window on a section's text, cut by the screen and the type size of the
    moment, and one page is often seen in several views (the app comes back to the front, the
    layout changes), so nothing is counted per page or per view. Each page group of a section's
    text (a run of non-whitespace characters) collects the time it was on screen, a view's time
    shared equally among its groups. A group is read once the reader has turned a page holding
    it forward (`advance`: the app logs the first forward turn of each page) and it has been on
    screen long enough (`READING_PACE_SHARE`); until then it was only flipped past.

    A group counts once, in the view at whose end it was first read: `counted_words` are that
    view's stored occurrences in those groups, read at `completed_at`, and only they yield
    outcomes (later views of text the reader already knows are not fresh evidence). Their
    outcomes count every tap on them, in any view of the section, until the reader starts
    another chapter of the book (`marks_events`): going back to check a word after reading on
    is part of reading the section."""

    shown: ReadingEvent
    events: list[ReadingEvent]  # from the shown event on, in order, up to and including advance
    advance: ReadingEvent | None
    counted_words: frozenset[str] = frozenset()
    counted_groups: int = 0  # the page groups of the section first read in this view
    completed_at: datetime | None = None  # when they were read: the view's last event
    # tap, undo, check on the counted words, by time, under this view's word ids
    marks_events: list[ReadingEvent] = field(default_factory=list)

    @property
    def first_reading(self) -> bool:
        """Whether text of the section was read for the first time in this view."""
        return self.counted_groups > 0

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
    """The outcome of one current content unit of text that was read."""

    word_ids: tuple[str, ...]  # the stored occurrences that lie in it, in page order
    unit: ResolvedSpan
    outcome: str  # tap | check | no_tap | glossed
    at: datetime  # the first tap or check, or when the word was read when neither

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
    marks = view.marks()
    glossed = glossed_word_spans(view.shown.context_text)
    result = []
    for word_ids in groups.values():
        outcomes = [view.outcome(word_id) for word_id in word_ids]
        unit = alignment.units[word_ids[0]]
        if any(start <= unit.start < end for start, end in glossed):
            result.append(UnitOutcome(tuple(word_ids), unit, GLOSSED, view.completed_at))
            continue
        for kind in (TAP, CHECK):
            if kind in outcomes:
                pairs = zip(word_ids, outcomes, strict=True)
                first = min(marks[w].time for w, o in pairs if o == kind)
                result.append(UnitOutcome(tuple(word_ids), unit, kind, first))
                break
        else:
            if None not in outcomes:
                result.append(UnitOutcome(tuple(word_ids), unit, NO_TAP, view.completed_at))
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

    marks_by_section: dict[tuple, list[ReadingEvent]] = {}
    for shown, after, _ in views:
        marks_by_section.setdefault(_section_of(shown), []).extend(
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

    seconds: dict[tuple, dict[int, float]] = {}  # section -> page group -> time on screen
    turned: dict[tuple, set[int]] = {}  # the groups of pages turned forward
    read: dict[tuple, set[int]] = {}
    paces: list[float] = []  # the time on screen of each group read, when it was read
    result = []
    for shown, after, advance in views:
        section = _section_of(shown)
        groups = range(shown.start, shown.end)
        on_screen = seconds.setdefault(section, {})
        for group in groups:
            on_screen[group] = on_screen.get(group, 0.0) + seconds_on_screen(after) / len(groups)
        if advance is not None:
            turned.setdefault(section, set()).update(groups)
        enough = READING_PACE_SHARE * _usual_pace(paces)
        fresh = {
            group
            for group in turned.get(section, set()).intersection(groups)
            if on_screen[group] >= enough and group not in read.get(section, set())
        }
        if not fresh:
            result.append(PageView(shown, after, advance))
            continue
        read.setdefault(section, set()).update(fresh)
        paces.extend(on_screen[group] for group in sorted(fresh))
        counted = frozenset(
            word for word, group in _groups_of_words(shown).items() if group in fresh
        )
        completed = after[-1].time
        end = window_end(shown, completed)
        marks = (
            _under_the_words_of(shown, event)
            for event in marks_by_section[section]
            if end is None or event.time < end
        )
        marks_events = sorted(
            (
                event
                for event in marks
                if event is not None
                and (event.word in counted or counted.intersection(event.construction or ()))
            ),
            key=lambda event: event.time,
        )
        result.append(PageView(shown, after, advance, counted, len(fresh), completed, marks_events))
    return result


def _section_of(shown: ReadingEvent) -> tuple:
    """The section text a view is a window on (the version names the text)."""
    return (shown.book, shown.chapter, shown.version)


def seconds_on_screen(events: list[ReadingEvent]) -> float:
    """How long a view was on screen: its events from "shown" to the one that ended it, on
    the reading clock (`elapsed_ms`), less the stretches between "hidden" and "visible"."""
    total = 0.0
    since: float | None = events[0].elapsed_ms
    for event in events:
        if event.kind == "hidden" and since is not None:
            total += event.elapsed_ms - since
            since = None
        elif event.kind == "visible" and since is None:
            since = event.elapsed_ms
    if since is not None:
        total += events[-1].elapsed_ms - since
    return total / 1000.0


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


def outcomes_available_at(view: PageView) -> datetime:
    """When the outcomes of the words a view counts are known: when they were read, or at
    the last tap or check counted on them, if later."""
    return max([view.completed_at, *(event.time for event in view.marks_events)])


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
    available = outcomes_available_at(view)
    for outcome in sorted(unit_outcomes(view, alignment), key=lambda item: item.unit.start):
        if outcome.outcome == GLOSSED:
            continue
        yield ReadingEvidence(
            outcome.unit.word,
            shown.book,
            shown.chapter,
            outcome.at,
            available,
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
