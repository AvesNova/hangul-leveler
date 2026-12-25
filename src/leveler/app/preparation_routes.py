"""`GET /preparation/{book}`: the state of every part of every section of a book, as
`leveler prepare status BOOK --json` prints it (preparation/states.py). Plain data: how it is
shown is the designer's to decide."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from leveler.learner.reading_events import BookId
from leveler.preparation.states import book_status

router = APIRouter()


@router.get("/preparation/{book}")
def preparation_status(request: Request, book: BookId):
    """The book's preparation status; `book` is a source book or its rewritten copy."""
    try:
        status = book_status(request.app.state.reader.settings.private_repo, book)
    except ValueError:
        raise HTTPException(status_code=404, detail="Book unavailable") from None
    return JSONResponse(status.to_json(), headers={"Cache-Control": "no-store"})
