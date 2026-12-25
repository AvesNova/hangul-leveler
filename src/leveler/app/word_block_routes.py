"""The word block's endpoints: JSON for the page's script (`static/word_block.js`).

The server decides every item (`app/word_block.py`), so there is no plan to send ahead as
the vocabulary quiz does: the page asks for the block's item, runs its screens with the
quiz's screen code, posts what the reader did in one request and gets the next item. Every
reply is one step: `{"done", "item", "previous"}`, where an item is `{"showing", "word",
"follow_up": {"screens", "meaning", "dictionary_meaning"}}` (a quiz plan item's shape, with the
opaque id of what is on show; `dictionary_meaning` is the word's dictionary meaning when
`meaning` is the one the book uses, else null) and `previous` is the item answered before it
with its two taps, for "Change the last answer". The reader's menu opens a block of what is
due now ("study-now"); a done first step there means nothing is due.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from leveler.app.quiz_routes import ScreenTimesBody
from leveler.app.reader import PRIVATE
from leveler.app.word_block import FLAG_NOTE_MAX_LENGTH, Step, UnknownShowing, WordBlocks
from leveler.learner.reading_events import BookId
from leveler.learner.screen_times import ScreenTimes

router = APIRouter(prefix="/reader")


class AnswerBody(BaseModel):
    """What the reader did on one item: the first tap (`answer`) and, when the item has a
    reveal, the second (`self_grade`)."""

    showing: str
    answer: str
    self_grade: str | None = None
    screen_times: ScreenTimesBody


class CorrectionBody(BaseModel):
    """One tap of the item answered last, changed (`field`: "answer" or "self_grade").
    `number` tells the corrections of an item apart (a resent one is taken once); `time` is
    the phone's local time of the change."""

    showing: str
    field: str
    new: str
    number: int
    time: str


class FlagBody(BaseModel):
    """The reader flagged an item as odd (`flagged`) or took the flag back, with an optional
    note. `number` tells the flags of one item apart (a resent one is taken once); `time` is
    the phone's local time."""

    showing: str
    flagged: bool
    note: str | None = Field(default=None, max_length=FLAG_NOTE_MAX_LENGTH)
    number: int
    time: str


class ShowingBody(BaseModel):
    showing: str


class StudyNowBody(BaseModel):
    """Where the reader is: the first eojeol of the page on show."""

    position: int


def word_blocks_of(request: Request) -> WordBlocks:
    """The dev view (/dev/reader) has word blocks and a log of its own."""
    state = request.app.state
    return state.dev_word_blocks if request.url.path.startswith("/dev/") else state.word_blocks


def step_reply(step: Step) -> JSONResponse:
    return JSONResponse(step.to_dict(), headers=PRIVATE)


@router.get("/books/{book}/chapters/{chapter}/word-block")
def start_block(request: Request, book: BookId, chapter: int):
    """Open (or take up again) the block after a section: its item on show."""
    return step_reply(word_blocks_of(request).start(book, chapter))


@router.post("/books/{book}/chapters/{chapter}/word-block/study-now")
def study_now(request: Request, book: BookId, chapter: int, body: StudyNowBody):
    """Open a block of what is due now, from the menu in the middle of a section: its first
    item, or a done step when nothing is due."""
    try:
        step = word_blocks_of(request).study_now(book, chapter, body.position)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return step_reply(step)


@router.post("/word-block/answer")
def answer_item(request: Request, body: AnswerBody):
    """Record the item on show as answered; the reply is the next item. Sending the same
    answer again is harmless: it is recorded once and gets the same reply."""
    try:
        times = ScreenTimes.from_dict(body.screen_times.model_dump())
        step = word_blocks_of(request).answer(body.showing, body.answer, body.self_grade, times)
    except UnknownShowing as error:
        raise HTTPException(status_code=404, detail="Nothing is on show") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return step_reply(step)


@router.post("/word-block/correction")
def correct_item(request: Request, body: CorrectionBody):
    """Record a change to a tap of the item answered last ("Change the last answer").
    Sending the same correction again is harmless."""
    try:
        word_blocks_of(request).correct(body.showing, body.field, body.new, body.number, body.time)
    except UnknownShowing as error:
        raise HTTPException(status_code=404, detail="No such item") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return JSONResponse({"recorded": True}, headers=PRIVATE)


@router.post("/word-block/flag")
def flag_item(request: Request, body: FlagBody):
    """Record that the reader flagged an item as odd, or took the flag back: on the item on
    show or the one answered before it. A note for the developers only. Sending the same
    flag again is harmless."""
    try:
        word_blocks_of(request).flag(body.showing, body.flagged, body.note, body.number, body.time)
    except UnknownShowing as error:
        raise HTTPException(status_code=404, detail="No such item") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return JSONResponse({"recorded": True}, headers=PRIVATE)


@router.post("/word-block/later")
def leave_block(request: Request, body: ShowingBody):
    """Go on reading now: the block ends and what is left stays due."""
    try:
        step = word_blocks_of(request).leave(body.showing)
    except UnknownShowing as error:
        raise HTTPException(status_code=404, detail="Nothing is on show") from error
    return step_reply(step)
