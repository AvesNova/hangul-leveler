"""The word block's endpoints: server-rendered screens swapped in with htmx.

Each response is the next screen, chosen by the server (`app/word_block.py`). A screen names
only the opaque id of what is on show; when the block is over the response carries the
`wordBlockDone` trigger and the reader goes on to the next section.
"""

from __future__ import annotations

from urllib.parse import parse_qs

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ValidationError

from leveler.app.reader import PRIVATE
from leveler.app.templating import templates
from leveler.app.word_block import SCREEN_DONE, Step, TapTime, UnknownShowing, WordBlocks
from leveler.learner.reading_events import BookId
from leveler.learner.screen_times import check_local_time

router = APIRouter(prefix="/reader")
DONE_TRIGGER = "wordBlockDone"


class Tap(BaseModel):
    """What every tap in a block posts (form-encoded): the showing and the tap's times."""

    showing: str
    shown_at: str
    answered_at: str
    duration_ms: int
    time_zone: str
    answer: str | None = None
    grade: str | None = None

    def time(self) -> TapTime:
        check_local_time(self.shown_at)
        check_local_time(self.answered_at)
        if self.duration_ms < 0 or not self.time_zone:
            raise ValueError("a tap needs a duration and a time zone")
        return TapTime(self.shown_at, self.answered_at, self.duration_ms, self.time_zone)


def word_blocks_of(request: Request) -> WordBlocks:
    """The dev view (/dev/reader) has word blocks and a log of its own."""
    state = request.app.state
    return state.dev_word_blocks if request.url.path.startswith("/dev/") else state.word_blocks


async def posted_tap(request: Request) -> Tap:
    fields = {key: values[-1] for key, values in parse_qs((await request.body()).decode()).items()}
    try:
        return Tap.model_validate(fields)
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def screen(request: Request, step: Step) -> HTMLResponse:
    base = "/dev/reader" if request.url.path.startswith("/dev/") else "/reader"
    headers = dict(PRIVATE)
    if step.screen == SCREEN_DONE:
        headers["HX-Trigger"] = DONE_TRIGGER
    context = {"step": step, "base": base}
    return templates.TemplateResponse(request, "word_block_step.html", context, headers=headers)


@router.get("/books/{book}/chapters/{chapter}/word-block", response_class=HTMLResponse)
def start_block(request: Request, book: BookId, chapter: int):
    """Open (or take up again) the block after a section: its first screen."""
    return screen(request, word_blocks_of(request).start(book, chapter))


@router.post("/word-block/answer", response_class=HTMLResponse)
async def answer_item(request: Request):
    """The first answer to the word on show (know, familiar or new)."""
    tap = await posted_tap(request)
    try:
        step = word_blocks_of(request).answer(tap.showing, tap.answer or "", tap.time())
    except UnknownShowing as error:
        raise HTTPException(status_code=404, detail="Nothing is on show") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return screen(request, step)


@router.post("/word-block/grade", response_class=HTMLResponse)
async def grade_item(request: Request):
    """The self-grade after the meaning was shown."""
    tap = await posted_tap(request)
    try:
        step = word_blocks_of(request).grade(tap.showing, tap.grade or "", tap.time())
    except UnknownShowing as error:
        raise HTTPException(status_code=404, detail="Nothing is on show") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return screen(request, step)


@router.post("/word-block/later", response_class=HTMLResponse)
async def leave_block(request: Request):
    """Go on reading now: the block ends and what is left stays due."""
    tap = await posted_tap(request)
    try:
        step = word_blocks_of(request).leave(tap.showing)
    except UnknownShowing as error:
        raise HTTPException(status_code=404, detail="Nothing is on show") from error
    return screen(request, step)
