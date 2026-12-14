"""Writing ahead of the reader: which chapter holds the next section to retell.

A book's reading run (`<private repo>/rewrites/<book>/reading`) is the one run the reader's
book is published from: `leveler rewrite next` adds one section to it at a time, and the app
starts that command when the reader opens the last section written (app/write_ahead.py).
"""

from __future__ import annotations

from collections.abc import Callable, Collection

READING_RUN = "reading"
# The retelling as chosen so far (notes/plan-arm-2026-12-13): introduce the words that recur
# most first, and leave alone any word the reader would tap less than three times in ten.
RETELLING_FLAGS = ("--plan", "--most-recurring-first", "--free-tap", "0.3")


def chapter_to_write(
    finished_chapters: Collection[int],
    chapter_count: int,
    section_ids: Callable[[int], list[str]],
    finished_ids: Collection[str],
) -> int | None:
    """The chapter of the next section to retell: the last chapter with a finished section
    while it has sections left, then the one after it; None when the book is done.
    `section_ids(chapter)` are that chapter's sections as planned around the finished ones."""
    if not finished_chapters:
        return 0 if chapter_count else None
    last = max(finished_chapters)
    if any(section_id not in finished_ids for section_id in section_ids(last)):
        return last
    return last + 1 if last + 1 < chapter_count else None
