"""Derive completed-page outcomes and gloss exposures from the raw reader log.

The log records what a page showed (the whole paragraphs it was cut from, its window in them and
the word spans). Which lemma each occurrence is evidence about is derived here by re-resolving
that context with the current analysis. Only occurrences that are content words in the current
analysis are vocabulary evidence; taps on grammar, titles and names stay in the raw log.
"""

import logging
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby
from typing import NamedTuple

from leveler.learner.reading_events import ReadingEvent
from leveler.text.tags import KIND_CONTENT

logger = logging.getLogger(__name__)


class ResolvedSpan(NamedTuple):
    """A tappable unit found in a page context: character span, lemma and kind."""

    start: int
    end: int
    lemma: str
    kind: str = KIND_CONTENT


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


class Alignment(NamedTuple):
    """How a page's stored occurrences map onto the current analysis."""

    lemmas: dict[str, str]  # word id -> lemma, for occurrences that are content words now
    unaligned: list[str]  # no current unit overlaps: the stored lemma is used
    excluded: dict[str, str]  # word id -> current kind, for occurrences that are not content


def align_occurrences(shown: ReadingEvent, resolved: list[ResolvedSpan]) -> Alignment:
    """Map each stored occurrence to the current unit it belongs to.

    For each stored span, in order of preference: the resolved unit with exactly that span; else
    the overlapping unit that contains the span's first character (a stored span that now covers
    several units belongs to the one it starts in); else the earliest overlapping unit. A span
    that aligns to a unit that is not content now is excluded (never mapped to a content word).
    With no overlapping unit at all the stored lemma is kept and the occurrence is unaligned.
    """
    lemmas = {}
    unaligned = []
    excluded = {}
    for word_id, (start, end) in shown.spans.items():
        overlapping = [unit for unit in resolved if unit.start < end and unit.end > start]
        exact = [unit for unit in overlapping if (unit.start, unit.end) == (start, end)]
        first = [unit for unit in overlapping if unit.start <= start < unit.end]
        chosen = next(iter(exact or first or overlapping), None)
        if chosen is None:
            unaligned.append(word_id)
            lemmas[word_id] = shown.lemmas[word_id]
        elif chosen.kind == KIND_CONTENT:
            lemmas[word_id] = chosen.lemma
        else:
            excluded[word_id] = chosen.kind
    return Alignment(lemmas, unaligned, excluded)


def reading_evidence(
    events: Iterable[ReadingEvent], resolve_page: PageResolver
) -> list[ReadingEvidence]:
    """Re-resolve every shown page's stored text with `resolve_page`; log unaligned occurrences.

    A page (book, chapter, version, start, end) shown and completed more than once yields
    outcomes only for its first completed view: later views of text the reader already knows
    are not fresh evidence. Gloss exposures of every view are kept."""
    pages = sorted({event.id: event for event in events}.values(), key=lambda e: e.page_view)
    views = []
    for _, page in groupby(pages, key=lambda event: event.page_view):
        ordered = sorted(page, key=lambda event: event.elapsed_ms)
        shown = next((event for event in ordered if event.kind == "shown"), None)
        if shown is not None:
            views.append((shown, ordered))
    completed_pages = set()
    evidence = []
    unaligned_count = 0
    for shown, ordered in sorted(views, key=lambda view: view[0].time):
        alignment = align_occurrences(shown, resolve_page(shown.book, shown.context_text))
        unaligned_count += len(alignment.unaligned)
        page = (shown.book, shown.chapter, shown.version, shown.start, shown.end)
        evidence.extend(_page_evidence(shown, ordered, alignment, page not in completed_pages))
        if any(
            event.kind == "advance" for event in ordered if event.elapsed_ms >= shown.elapsed_ms
        ):
            completed_pages.add(page)
    if unaligned_count:
        logger.warning("%d stored occurrences used their logged lemma (unaligned)", unaligned_count)
    return sorted(evidence, key=lambda item: item.time)


def _page_evidence(
    shown: ReadingEvent, events: list[ReadingEvent], alignment: Alignment, outcomes: bool
) -> Iterable[ReadingEvidence]:
    """Gloss exposures of one page view, and (if `outcomes`) its tap / no-tap outcomes."""
    lemmas = alignment.lemmas
    marks = {}
    for event in events:
        if event.elapsed_ms < shown.elapsed_ms:
            continue
        word = lemmas.get(event.word)
        if event.kind == "gloss" and word and event.meaning_shown:
            yield ReadingEvidence(word, shown.book, shown.chapter, event.time, event.time, "gloss")
        if event.kind in {"tap", "undo"}:
            marks[event.word] = event
        if event.kind == "advance":
            break
    else:
        return
    if not outcomes:
        return
    for word_id in shown.baseline or {}:
        word = lemmas.get(word_id)
        mark = marks.get(word_id)
        # An attachment tap is neither a tap on the word nor a sign it was known: no evidence.
        if word and (mark is None or (mark.kind == "tap" and not mark.attachment_tap)):
            yield ReadingEvidence(
                word,
                shown.book,
                shown.chapter,
                mark.time if mark else event.time,
                event.time,
                "tap" if mark else "no_tap",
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
