"""The pages and endpoints of the study blocks (`app/study_blocks.py`): the page a block is opened
and run from (`static/study_block.js`), its settings, and its running checks.

The server decides every item, one ahead of the page: the page opens a block, runs the item's
screens with the quiz's screen code, shows the item held after it at the reader's last tap and
posts what the reader did in one request, whose reply is the next step. Every reply to a request
of the block (start, current, answer, correction, later) is one step (`Step.to_dict`), with
`end_message`, the sentence for a block that is over:

    {"done", "preparing", "end_reason", "end_message", "trouble", "item", "next", "last",
     "previous", "progress"}

`item` is the item on show, `next` the one decided after it or null, `last` a hint that the block
ends after `item` (the end itself is decided at its answer), and `previous` the item answered
before `item` with its taps, for "Back". With `preparing` there is no item yet and the page asks
`current` again in a moment; `trouble` says why when that is an error. An item is `{"showing",
"word", "front": {"text", "marked"}, "follow_up": {"screens", "meaning", "first_meaning"}}`: a quiz
item with a front of its own. `word` is the dictionary form; `marked` the characters [from, to) of
it in a phrase, or null.

An answer, correction or stop the block refuses (404, 422) is kept on record
(`StudyBlocks.refuse`); the page drops it and says so. A study log that cannot be read is no fault
of the request (`StudyLogUnreadable`, 500): the page keeps what it sent and sends it again.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from zoneinfo import ZoneInfoNotFoundError

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from leveler.app.quiz_routes import ScreenTimesBody
from leveler.app.reader import PRIVATE
from leveler.app.study_blocks import (
    END_LEFT,
    END_REPLACED,
    FLAG_NOTE_MAX_LENGTH,
    NO_BOOK,
    NO_LEARNER_MODEL,
    PREPARING,
    NotReady,
    PreparationFailed,
    Step,
    StudyBlocks,
    UnknownItem,
)
from leveler.app.study_report import checks_report, pages_read
from leveler.app.templating import templates
from leveler.learner.screen_times import ScreenTimes
from leveler.study.next_item import (
    END_COMING_DAYS_FULL,
    END_NOTHING,
    END_TIME_UP,
    END_TOO_LATE,
)
from leveler.study.settings import StudySettings
from leveler.study.study_day import study_day

router = APIRouter(prefix="/study")

BLOCK_MINUTES = (5, 10, 15, 20, 30)  # the lengths offered
USUAL_BLOCK_MINUTES = 15

END_MESSAGES = {
    END_TIME_UP: "The time you chose is up.",
    END_TOO_LATE: "Nothing else is due now, and the time left is too short to start a new word.",
    END_COMING_DAYS_FULL: "Nothing else is due now, and the reviews of the coming days leave no "
    "room for another new word.",
    END_NOTHING: "Nothing else is due now, and there is no word worth testing or teaching.",
    END_LEFT: "You stopped the block. What was left stays due.",
    END_REPLACED: "Another block was started.",
}
READINESS_MESSAGES = {
    PREPARING: "The numbers are being prepared. This can take some minutes after a restart.",
    NO_BOOK: "Read a page first: the words to study come from the book you are reading.",
    NO_LEARNER_MODEL: "Take the vocabulary quiz first: nothing is known about your words yet.",
}


class StartBody(BaseModel):
    minutes: float
    time_zone: str


class AnswerBody(BaseModel):
    """What the reader did on one item: the first tap (`answer`) and, when the item has a
    reveal, the second (`self_grade`)."""

    showing: str
    answer: str
    self_grade: str | None = None
    screen_times: ScreenTimesBody


class CorrectionBody(BaseModel):
    """One tap of an answered item, changed (`field`: "answer" or "self_grade"). `number` tells
    the corrections of an item apart (a resent one is taken once); `time` is the phone's local
    time of the change."""

    showing: str
    field: str
    new: str
    number: int
    time: str


class FlagBody(BaseModel):
    """The reader flagged an item as odd (`flagged`) or took the flag back, with an optional
    note; `number` and `time` as in a correction."""

    showing: str
    flagged: bool
    note: str | None = Field(default=None, max_length=FLAG_NOTE_MAX_LENGTH)
    number: int
    time: str


class LaterBody(BaseModel):
    """`answered`: the page had taken the reader's taps on the item and waited for the next."""

    showing: str
    answered: bool


class SettingsBody(BaseModel):
    """What the settings page sets. `outside_minutes_per_day` null: not stated."""

    model_config = ConfigDict(extra="forbid")

    daily_commitment_minutes: float
    outside_minutes_per_day: float | None


def blocks_of(request: Request) -> StudyBlocks:
    return request.app.state.study_blocks


def check_time_zone(name: str) -> None:
    try:
        study_day(datetime.now(UTC), name)
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise HTTPException(status_code=422, detail=f"unknown time zone {name!r}") from error


def step_reply(step: Step) -> JSONResponse:
    # a reason without a sentence is a mistake here: it raises
    message = END_MESSAGES[step.end_reason] if step.end_reason is not None else None
    return JSONResponse({**step.to_dict(), "end_message": message}, headers=PRIVATE)


def taken(blocks: StudyBlocks, action: str, body: BaseModel, work: Callable[[], Step | None]):
    """What `work` returns. What the block refuses is kept on record and answered with an error,
    which the page shows."""
    try:
        return work()
    except UnknownItem as error:
        status, cause = 404, error
        reason = (
            "the word is not in a block any more: the block ended elsewhere before it was shown"
        )
    except ValueError as error:
        status, reason, cause = 422, str(error), error
    blocks.refuse(action, body.model_dump(), reason)
    raise HTTPException(status_code=status, detail=reason) from cause


# ---- the page of the block -------------------------------------------------------------------


@router.get("", response_class=HTMLResponse)
def study_page(request: Request):
    context = {"block_minutes": BLOCK_MINUTES, "usual_minutes": USUAL_BLOCK_MINUTES}
    return templates.TemplateResponse(request, "study.html", context)


@router.get("/overview")
def overview(request: Request, time_zone: str):
    """The day so far and whether a block can be opened (`StudyBlocks.overview`). While the
    numbers are being made the page asks again."""
    check_time_zone(time_zone)
    try:
        day = blocks_of(request).overview(time_zone)
    except PreparationFailed as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    message = READINESS_MESSAGES.get(day["readiness"])
    return JSONResponse({**day, "readiness_message": message}, headers=PRIVATE)


@router.post("/blocks")
def start_block(request: Request, body: StartBody):
    """Open a block of the length chosen; its first item."""
    check_time_zone(body.time_zone)
    try:
        return step_reply(blocks_of(request).start(body.minutes, body.time_zone))
    except NotReady as error:
        raise HTTPException(status_code=409, detail=READINESS_MESSAGES[str(error)]) from error
    except PreparationFailed as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/current")
def current_step(request: Request):
    """The open block as it stands; a done step without a reason when none is open."""
    return step_reply(blocks_of(request).current())


@router.post("/answer")
def answer_item(request: Request, body: AnswerBody):
    """Record the item on show as answered; the reply is the next step. Sending the same taps
    again is harmless: they are recorded once and get the step as it stands. Any other answer that
    is not recorded is refused."""
    blocks = blocks_of(request)

    def work() -> Step:
        times = ScreenTimes.from_dict(body.screen_times.model_dump())
        return blocks.answer(body.showing, body.answer, body.self_grade, times)

    return step_reply(taken(blocks, "answer", body, work))


@router.post("/correction")
def correct_item(request: Request, body: CorrectionBody):
    """Record a change to a tap of the item answered last; the reply is the step as it stands."""
    blocks = blocks_of(request)
    change = (body.showing, body.field, body.new, body.number, body.time)
    return step_reply(taken(blocks, "correction", body, lambda: blocks.correct(*change)))


@router.post("/flag")
def flag_item(request: Request, body: FlagBody):
    """Record that the reader flagged an item as odd, or took the flag back."""
    blocks = blocks_of(request)
    flag = (body.showing, body.flagged, body.note, body.number, body.time)
    taken(blocks, "flag", body, lambda: blocks.flag(*flag))
    return JSONResponse({"recorded": True}, headers=PRIVATE)


@router.post("/later")
def leave_block(request: Request, body: LaterBody):
    """The reader stops, with `showing` the last item on screen."""
    blocks = blocks_of(request)
    return step_reply(
        taken(blocks, "later", body, lambda: blocks.leave(body.showing, body.answered))
    )


# ---- settings and checks ---------------------------------------------------------------------


@router.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request):
    context = {"settings": blocks_of(request).settings.load(), "usual": StudySettings()}
    return templates.TemplateResponse(request, "study_settings.html", context)


@router.post("/settings")
def change_settings(request: Request, body: SettingsBody):
    """Set the daily commitment and the Korean outside the app; both count from the next block."""
    for name, minutes in body.model_dump().items():
        if minutes is not None and minutes > 24 * 60:
            raise HTTPException(status_code=422, detail=f"{name}: more than a day")
    try:
        settings = blocks_of(request).change_settings(body.model_dump())
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    names = SettingsBody.model_fields
    return JSONResponse({name: getattr(settings, name) for name in names}, headers=PRIVATE)


@router.get("/checks", response_class=HTMLResponse)
def checks_page(request: Request):
    """What `leveler study checks` prints."""
    blocks = blocks_of(request)
    now = blocks.now()
    logs = blocks.numbers.logs
    pages, steps = pages_read(blocks.reader, logs, now), logs.memories(now).steps
    report = checks_report(logs.cards(now).state, steps, pages, now)
    return templates.TemplateResponse(request, "study_checks.html", {"report": report})
