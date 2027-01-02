"""What to start now for a book (docs/preparation.md): at every check, every piece of work
whose prerequisites are done, within its part's depth (depth.py), by its route.

    - one process per part of a book at a time, with all the pieces of that part that are due
      (the questions of several sections, the records of every section whose text exists): they
      run side by side, so the wall time is that of the longest chain of calls, not their count
    - the retelling is the one series: the next section only (one rewriter per book)
    - each piece takes the route its own distance from the reader gives (depth.route): the
      questions of the next section direct while those of the sections after it are batched
    - a piece is due when it is not started, or failed and is tried again: a free failure once
      the network is back, a failure of other code at once, a possibly paid one on a page view
      of the book only; a stopped piece is not started (a record that stopped is made without a
      model: the reader is never kept from a section whose text exists)
    - the chapter parts (term list, break ratings) are asked of the chapter of the section at
      their depth; a chapter not yet cut counts as many sections as its length makes
    - a chapter's quiz goes by the place of the chapter's last section, which needs it: of an
      already published chapter too, until the reader is past it
    - money: a piece started reserves its ceiling, so the work under way can never pass the
      reader's or the book's ceiling together (`BookStatus.money_left`, after what the work under
      way reserves); the pieces nearest the reader are given the money first, and a piece that
      does not fit waits for the next check (`held` says why)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from leveler.preparation.depth import ahead, route
from leveler.preparation.parts import (
    BREAKS,
    CHAPTER_QUIZ,
    PARTS,
    RECORD,
    RETELLING,
    TERM_LIST,
)
from leveler.preparation.settings import PreparationSettings
from leveler.preparation.states import (
    AT_ONCE,
    FAILED_STATE,
    NOT_STARTED,
    ON_PAGE_VIEW,
    STOPPED,
    BookStatus,
    PartState,
)

WITHOUT_MODEL = "without_model"  # the route of a record made without a model


@dataclass(frozen=True)
class Work:
    part: str
    pieces: tuple  # section ids, or source chapters
    routes: tuple  # each piece's: batch, direct, or WITHOUT_MODEL
    retried: bool = False  # some piece failed before
    page_view: bool = False  # decided at a page view (a possibly paid failure is due)

    def __post_init__(self):
        if len(self.routes) != len(self.pieces):
            raise ValueError("a work item has one route per piece")

    def by_route(self) -> dict[str, tuple]:
        """The pieces of each route, in their order."""
        groups: dict[str, tuple] = {}
        for piece, way in zip(self.pieces, self.routes, strict=True):
            groups[way] = (*groups.get(way, ()), piece)
        return groups

    def describe(self) -> str:
        ways = "; ".join(
            f"{', '.join(str(p) for p in pieces)} by {way}"
            for way, pieces in self.by_route().items()
        )
        again = " (again)" if self.retried else ""
        return f"{self.part} of {ways}{again}"


def is_due(state: PartState, page_view: bool) -> bool:
    """Whether a piece in `state` is started at a check (`page_view`: one of a page view)."""
    if state.state == NOT_STARTED:
        return True
    if state.state == FAILED_STATE:
        return state.retry == AT_ONCE or (state.retry == ON_PAGE_VIEW and page_view)
    return False


def decide(
    status: BookStatus,
    reader: int | None,
    settings: PreparationSettings,
    page_view: bool,
    chapter_sections: list[float],
    held: list[str] | None = None,
) -> list[Work]:
    """The work to start now for the book of `status`, whose reader last opened section
    `reader` (None: never opened). `page_view`: the check is a page view of the book.
    `chapter_sections`: the sections each source chapter is expected to become (its length by
    the section size), for the chapters not yet cut. `held`: given, a line is added to it for
    each piece due that waits for money."""
    position = -1 if reader is None else reader
    work: list[Work] = []
    candidates: list[tuple] = []  # (distance, part, piece, state, route)
    for part in PARTS:
        if part in status.at_work:
            continue  # one process per part
        depth = position + ahead(part, settings)
        if part in (TERM_LIST, BREAKS):
            pieces = [
                (chapter, state)
                for chapter, state in enumerate(status.chapter_states[part])
                if is_due(state, page_view)
                and _first_section(status, chapter_sections, chapter) <= depth
            ]
            if part == TERM_LIST and pieces:
                pieces = pieces[-1:]  # the list is extended through the last chapter due
            distances = [_first_section(status, chapter_sections, c) - position for c, _ in pieces]
        elif part == CHAPTER_QUIZ:
            pieces, distances = [], []
            for chapter, state in enumerate(status.chapter_states[part]):
                last = status.last_section(chapter)
                if last is not None and position <= last <= depth and is_due(state, page_view):
                    pieces.append((chapter, state))
                    distances.append(last - position)
        else:
            rows = [
                (section, section.parts[part])
                for section in status.sections
                if section.number <= depth
            ]
            if part == RETELLING:
                rows = [row for row in rows if not row[0].published][:1]
            if part == RECORD:  # stopped: made without a model, at no cost, before the rest
                stopped = [
                    s.section_id for s, state in rows if state.state == STOPPED and s.published
                ]
                if stopped:
                    ways = (WITHOUT_MODEL,) * len(stopped)
                    work.append(Work(RECORD, tuple(stopped), ways, page_view=page_view))
                    continue
            pieces = [(s.section_id, state) for s, state in rows if is_due(state, page_view)]
            numbers = {s.section_id: s.number for s, _ in rows}
            distances = [numbers[piece] - position for piece, _ in pieces]
        for (piece, state), distance in zip(pieces, distances, strict=True):
            candidates.append((distance, part, piece, state, route(part, distance, settings)))
    left = status.money_left
    ceilings = settings.ceilings(status.reading)
    kept = []
    for candidate in sorted(candidates, key=lambda c: (c[0], PARTS.index(c[1]))):
        distance, part, piece, _, _ = candidate
        ceiling = ceilings[part]
        if ceiling > left:
            if held is not None:
                held.append(
                    f"{part} of {piece} waits for money: its ceiling is ${ceiling:.2f}, "
                    f"${max(left, 0.0):.3f} is left under the reader's and the book's ceilings"
                )
            continue
        left -= ceiling
        kept.append(candidate)
    for part in PARTS:
        mine = [c for c in candidates if c[1] == part and c in kept]  # in the order decided
        if mine:
            retried = any(state.state == FAILED_STATE for _, _, _, state, _ in mine)
            pieces_due = tuple(piece for _, _, piece, _, _ in mine)
            ways = tuple(way for _, _, _, _, way in mine)
            work.append(Work(part, pieces_due, ways, retried, page_view))
    return work


def _first_section(status: BookStatus, chapter_sections: list[float], chapter: int) -> float:
    """The place of the first section of source `chapter` in the reader's book: its first row,
    or, for a chapter not cut yet, after the rows and the expected sections of the chapters
    between."""
    for section in status.sections:
        if section.source_chapter == chapter:
            return section.number
    last = max((s.source_chapter for s in status.sections), default=-1)
    if chapter <= last:
        return math.inf  # before the reading or within it, with no section: never due
    place = len(status.sections)
    for between in range(last + 1, chapter):
        place += chapter_sections[between]
    return place
