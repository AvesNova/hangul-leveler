"""Quiz pages and endpoints: start a session (one JSON plan), record answers, summarise."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from leveler.app.quiz import MAX_LENGTH, QuizUnavailable, UnknownSession
from leveler.app.quiz_summary import meanings_of, session_log, summarise_session
from leveler.app.templating import templates
from leveler.learner.observations import PURPOSE_GENERAL, PURPOSE_VALIDATION
from leveler.learner.quiz_answers import PhoneAnswer, PhoneCorrection, PhoneFlag, PhoneLearnLater
from leveler.learner.quiz_types import QUIZ_TYPES

router = APIRouter()
QUIZ_PATHS = {PURPOSE_GENERAL: "/quiz", PURPOSE_VALIDATION: "/quiz/validation"}


class ScreenActionBody(BaseModel):
    action: str
    at: str


class ScreenTimeBody(BaseModel):
    screen: str
    shown_at: str
    answered_at: str
    duration_ms: int
    choice: str | None
    actions: list[ScreenActionBody] = []
    hidden_ms: int | None = None  # None from a page loaded before the hidden time was measured


class ScreenTimesBody(BaseModel):
    session_started_at: str
    time_zone: str
    screens: list[ScreenTimeBody]


class AnswerBody(BaseModel):
    word: str
    answer: str
    response_ms: int | None = None
    self_grade: str | None = None
    screen_times: ScreenTimesBody


class CorrectionBody(BaseModel):
    word: str
    field: str
    old: str | None
    new: str | None
    number: int
    time: str


class FlagBody(BaseModel):
    word: str
    screen: str
    flagged: bool
    note: str | None = None
    number: int
    time: str


class LearnLaterBody(BaseModel):
    word: str
    wanted: bool
    number: int
    time: str


class AnswersBody(BaseModel):
    answers: list[AnswerBody] = []
    corrections: list[CorrectionBody] = []
    flags: list[FlagBody] = []
    learn_later: list[LearnLaterBody] = []


class StartBody(BaseModel):
    purpose: str
    length: int | None = None


@router.get("/quiz", response_class=HTMLResponse)
def general_quiz_page(request: Request):
    return _quiz_page(request, PURPOSE_GENERAL)


@router.get("/quiz/validation", response_class=HTMLResponse)
def validation_quiz_page(request: Request):
    return _quiz_page(request, PURPOSE_VALIDATION)


def _quiz_page(request: Request, purpose: str):
    context = {"quiz_type": QUIZ_TYPES[purpose], "max_length": MAX_LENGTH}
    return templates.TemplateResponse(request, "quiz.html", context)


@router.post("/quiz/sessions")
def start_session(request: Request, body: StartBody):
    """Build (or take the prepared) session; the page then runs it without further requests."""
    if body.purpose not in QUIZ_TYPES:
        raise HTTPException(status_code=422, detail=f"unknown purpose {body.purpose!r}")
    try:
        return request.app.state.quiz.start(body.purpose, body.length).to_dict()
    except QuizUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/quiz/sessions/{session_id}/answers")
def record_session_answers(request: Request, session_id: str, body: AnswersBody):
    """Record answers, corrections, flags and stars; resending recorded ones is harmless."""
    answers = [PhoneAnswer.from_dict(answer.model_dump()) for answer in body.answers]
    corrections = [PhoneCorrection(**correction.model_dump()) for correction in body.corrections]
    flags = [PhoneFlag(**flag.model_dump()) for flag in body.flags]
    stars = [PhoneLearnLater(**star.model_dump()) for star in body.learn_later]
    try:
        recorded = request.app.state.quiz.record(session_id, answers, corrections, flags, stars)
    except UnknownSession as error:
        raise HTTPException(status_code=404, detail=f"no session {session_id!r}") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    received = len(answers) + len(corrections) + len(flags) + len(stars)
    return {"recorded": recorded, "received": received}


@router.post("/quiz/sessions/{session_id}/finish", status_code=202)
def finish_session(request: Request, session_id: str):
    """The session is over (complete or ended early): refresh the prepared plans and back up the
    log, both in the background."""
    try:
        request.app.state.quiz.plan(session_id)
    except UnknownSession as error:
        raise HTTPException(status_code=404, detail=f"no session {session_id!r}") from error
    request.app.state.quiz.prepare()
    request.app.state.backup.request()
    return request.app.state.backup.status().to_dict()


@router.get("/quiz/sessions/{session_id}/summary", response_class=HTMLResponse)
def session_summary(request: Request, session_id: str):
    quiz = request.app.state.quiz
    try:
        purpose = quiz.plan(session_id).purpose
    except UnknownSession as error:
        raise HTTPException(status_code=404, detail=f"no session {session_id!r}") from error
    session = session_log(request.app.state.settings.observations, session_id)
    summary = summarise_session(session, meanings_of(quiz.bank.items))
    context = {"summary": summary, "quiz_path": QUIZ_PATHS[purpose]}
    return templates.TemplateResponse(request, "quiz_summary.html", context)
