"""Where the reader is in a book, from the reader's logs, and the book's reading run.

A book's reading run (`<private repo>/rewrites/<book>/reading`) is the one run the reader's
book is published from: the preparation adds one section to it at a time
(preparation/work.py), ahead of the section last shown (`last_shown_chapter`).
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from leveler.learner.reading_events import ReadingEvent
from leveler.stored import read_jsonl

# Written with the retelling's defaults: the passes (retelling.DEFAULT_PASSES), the plan's
# settings (plan.PlanSettings), what the rewriter is told of the reader (level.DEFAULT_PARTS)
# and the models as they are set (step_settings.py).
READING_RUN = "reading"

# The closed logs of the quizzes and ratings each section had of its own until data format 20.
SECTION_LOGS = ("section_quizzes.jsonl", "section_ratings.jsonl")


def _shown_events(events_path: Path, book: str | None) -> Iterator[ReadingEvent]:
    """The `shown` events of `book` (None: of every book) in the reader's event log, in log
    order. Only lines that can be `shown` events are parsed."""
    if not events_path.exists():
        return
    with events_path.open(encoding="utf-8") as file:
        for line in file:
            if '"shown"' not in line:
                continue
            event = ReadingEvent.model_validate_json(line)
            if event.kind == "shown" and book in (None, event.book):
                yield event


def last_shown_times(events_path: Path) -> dict[str, datetime]:
    """Each book shown -> the time of its latest `shown` event in the reader's event log."""
    latest: dict[str, datetime] = {}
    for event in _shown_events(events_path, None):
        if event.book not in latest or event.time > latest[event.book]:
            latest[event.book] = event.time
    return latest


def last_shown_chapter(events_path: Path, book: str) -> int | None:
    """The chapter (0-based) of the latest `shown` event of `book` in the reader's event log,
    None when the book was never shown."""
    latest: ReadingEvent | None = None
    for event in _shown_events(events_path, book):
        if latest is None or event.time >= latest.time:
            latest = event
    return None if latest is None else latest.chapter


def sections_shown(events_path: Path, book: str) -> set[int]:
    """The chapters (0-based: the sections of a retold book) of `book` with a `shown` event in the
    reader's event log."""
    return {event.chapter for event in _shown_events(events_path, book)}


def asked_by_section(reader_directory: Path) -> set[tuple[str, str]]:
    """(the book the reader reads, section id) of every section that was asked a quiz question or
    a rating of its own (`SECTION_LOGS` in `reader_directory`): a chapter that ends with such a
    section is asked nothing more."""
    return {
        (line["book"], line["section"])
        for name in SECTION_LOGS
        for line in read_jsonl(reader_directory / name)
    }
