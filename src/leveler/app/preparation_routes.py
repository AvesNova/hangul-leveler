"""`GET /preparation/{book}`: the state of every part of every section of a book prepared now,
as `leveler prepare status BOOK --json` prints it (preparation/states.py), from what the
preparation's thread last published (app/preparer.py), with `published` (when, UTC) and
`running` (whether the thread runs). Plain data: how it is shown is the designer's to decide."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from leveler.learner.reading_events import BookId

router = APIRouter()


@router.get("/preparation/{book}")
def preparation_status(request: Request, book: BookId):
    """The book's preparation status; `book` is a source book or its rewritten copy. Computed
    by the preparation's thread, never in this request: a book not prepared now has none."""
    preparer = request.app.state.preparer
    found = preparer.status_of(book)
    if found is None:
        raise HTTPException(status_code=404, detail="Book not prepared now")
    status, published = found
    data = {**status, "published": published.isoformat(timespec="seconds")}
    data["running"] = preparer.running()
    return JSONResponse(data, headers={"Cache-Control": "no-store"})
