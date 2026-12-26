"""The word block's endpoints: JSON for the page's script (`static/word_block.js`).

The server decides every item (`app/word_block.py`), one ahead of the page: the page asks
for the block's first step, runs the item's screens with the quiz's screen code, shows the
item held after it at the reader's last tap and posts what the reader did in one request,
whose reply is the next step. Every reply to the block's requests (start, study-now, answer,
correction) is one step: `{"done", "item", "next", "last", "previous"}`, where `item` is the
item on show, `next` the item decided after it or null, `last` whether the block ends after
`item` (`next` null and `last` false: the item after it is decided at its answer, and the
page waits for that reply), and `previous` the item answered before `item` with its two taps,
for "Change the last answer". An item is `{"showing", "word", "follow_up": {"screens",
"meaning", "dictionary_meaning"}}` (a quiz plan item's shape, with the opaque id of the
showing; `dictionary_meaning` is the word's dictionary meaning when `meaning` is the one the
book uses, else null). The reader's menu opens a block of what is due now ("study-now"); a
done first step there means nothing is due. An answer, correction or Later the block refuses
(404, 422) is kept on record (`WordBlocks.refuse`); the page drops it and says so.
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


def refused(blocks: WordBlocks, action: str, body, status: int, reason: str) -> HTTPException:
    """Keep a refused answer, correction or Later on record (`WordBlocks.refuse`) and return the
    error for the page, which shows it and closes the block."""
    blocks.refuse(action, body.model_dump(), reason)
    return HTTPException(status_code=status, detail=reason)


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
    """Record the item on show as answered; the reply is the next step. Sending the same
    answer again is harmless: it is recorded once and gets the step as it stands."""
    blocks = word_blocks_of(request)
    try:
        times = ScreenTimes.from_dict(body.screen_times.model_dump())
        step = blocks.answer(body.showing, body.answer, body.self_grade, times)
    except UnknownShowing as error:
        raise refused(blocks, "answer", body, 404, "Nothing is on show") from error
    except ValueError as error:
        raise refused(blocks, "answer", body, 422, str(error)) from error
    return step_reply(step)


@router.post("/word-block/correction")
def correct_item(request: Request, body: CorrectionBody):
    """Record a change to a tap of the item answered last ("Change the last answer"); the
    reply is the block's step as it stands. Sending the same correction again is harmless."""
    blocks = word_blocks_of(request)
    try:
        step = blocks.correct(body.showing, body.field, body.new, body.number, body.time)
    except UnknownShowing as error:
        raise refused(blocks, "correction", body, 404, "No such item") from error
    except ValueError as error:
        raise refused(blocks, "correction", body, 422, str(error)) from error
    return step_reply(step)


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
    """Go on reading now, with `showing` the last item on screen: the block ends and what is
    left stays due."""
    blocks = word_blocks_of(request)
    try:
        step = blocks.leave(body.showing)
    except UnknownShowing as error:
        raise refused(blocks, "later", body, 404, "Nothing is on show") from error
    except ValueError as error:
        raise refused(blocks, "later", body, 422, str(error)) from error
    return step_reply(step)
