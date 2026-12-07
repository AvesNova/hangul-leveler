"""Derive completed-page outcomes and gloss exposures from the raw reader log."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby

from leveler.learner.reading_events import ReadingEvent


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


def reading_evidence(
    events: Iterable[ReadingEvent],
    resolve: Callable[[str, int, str], dict[str, str]],
) -> list[ReadingEvidence]:
    """Resolve old logs by chapter version and new logs by their recorded lemma snapshot."""
    pages = sorted({event.id: event for event in events}.values(), key=lambda e: e.page_view)
    chapter_lemmas = {}
    evidence = []
    for _, page in groupby(pages, key=lambda event: event.page_view):
        ordered = sorted(page, key=lambda event: event.elapsed_ms)
        shown = next((event for event in ordered if event.kind == "shown"), None)
        if shown is None:
            continue
        identity = (shown.book, shown.chapter, shown.version)
        lemmas = shown.lemmas
        if lemmas is None:
            if identity not in chapter_lemmas:
                chapter_lemmas[identity] = resolve(*identity)
            lemmas = chapter_lemmas[identity]
        evidence.extend(_page_evidence(shown, ordered, lemmas))
    return sorted(evidence, key=lambda item: item.time)


def _page_evidence(
    shown: ReadingEvent, events: list[ReadingEvent], lemmas: dict[str, str]
) -> Iterable[ReadingEvidence]:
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
