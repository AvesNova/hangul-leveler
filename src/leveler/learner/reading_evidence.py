"""Derive completed-page outcomes and gloss exposures from the raw reader log.

The log records what a page showed (the whole paragraphs it was cut from, its window in them and
the word spans). Which lemma each occurrence is evidence about is derived here by re-resolving
that context with the current analysis.
"""

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby
from typing import NamedTuple

from leveler.learner.reading_events import ReadingEvent

logger = logging.getLogger(__name__)


class ResolvedSpan(NamedTuple):
    """A content word found in a page context: character span and lemma."""

    start: int
    end: int
    lemma: str


# (book, page context) -> the content words of that context, with their character spans.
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


def align_occurrences(
    shown: ReadingEvent, resolved: list[ResolvedSpan]
) -> tuple[dict[str, str], list[str]]:
    """Map each stored occurrence to the lemma of the current analysis, and list the unaligned.

    For each stored span, in order of preference: the resolved word with exactly that span; else
    the overlapping resolved word that contains the span's first character (a stored span that
    now covers several words belongs to the one it starts in); else the earliest overlapping
    word. With no overlapping word the stored lemma is kept and the occurrence is unaligned.
    """
    lemmas = {}
    unaligned = []
    for word_id, (start, end) in shown.spans.items():
        overlapping = [unit for unit in resolved if unit.start < end and unit.end > start]
        exact = [unit for unit in overlapping if (unit.start, unit.end) == (start, end)]
        first = [unit for unit in overlapping if unit.start <= start < unit.end]
        chosen = next(iter(exact or first or overlapping), None)
        if chosen is None:
            unaligned.append(word_id)
        lemmas[word_id] = chosen.lemma if chosen else shown.lemmas[word_id]
    return lemmas, unaligned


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
        lemmas, unaligned = align_occurrences(shown, resolve_page(shown.book, shown.context_text))
        unaligned_count += len(unaligned)
        page = (shown.book, shown.chapter, shown.version, shown.start, shown.end)
        evidence.extend(_page_evidence(shown, ordered, lemmas, page not in completed_pages))
        if any(
            event.kind == "advance" for event in ordered if event.elapsed_ms >= shown.elapsed_ms
        ):
            completed_pages.add(page)
    if unaligned_count:
        logger.warning("%d stored occurrences used their logged lemma (unaligned)", unaligned_count)
    return sorted(evidence, key=lambda item: item.time)


def _page_evidence(
    shown: ReadingEvent, events: list[ReadingEvent], lemmas: dict[str, str], outcomes: bool
) -> Iterable[ReadingEvidence]:
    """Gloss exposures of one page view, and (if `outcomes`) its tap / no-tap outcomes."""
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
        if word and (mark is None or mark.kind == "tap"):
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
    unaligned: int  # no current content word overlaps: the stored lemma is used
    changed: int  # aligned, but the current lemma differs from the stored one


def alignment_audit(events: Iterable[ReadingEvent], resolve_page: PageResolver) -> AlignmentAudit:
    """Count stored occurrences the current analysis cannot align or reads differently."""
    pages = occurrences = unaligned = changed = 0
    for shown in (event for event in events if event.kind == "shown"):
        lemmas, missing = align_occurrences(shown, resolve_page(shown.book, shown.context_text))
        pages += 1
        occurrences += len(lemmas)
        unaligned += len(missing)
        changed += sum(
            lemma != shown.lemmas[word] for word, lemma in lemmas.items() if word not in missing
        )
    return AlignmentAudit(pages, occurrences, unaligned, changed)
