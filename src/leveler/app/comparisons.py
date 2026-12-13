"""Blind paragraph comparisons for a native speaker: two versions of one paragraph side by
side, "which reads more naturally?", one tap, the next pair.

The pairs come from `<private repo>/reader/comparisons/pairs.jsonl` (written by
`leveler rewrite pairs`): one line per pair with an id and two versions, each a label (the
method that wrote it) and a text. The page never gets the labels: the server draws which
version goes on which side at every showing and sends the sides only as `first` / `second`.
Answers are appended to `<private repo>/reader/comparison_answers.jsonl`, one line each: id,
time, judge, pair, the label shown first, the choice (`first`, `second` or `same`), the label
chosen (None for `same`), the response time and an optional comment.

Pairs are served in the file's order (the writer shuffles them), skipping those the judge has
answered, so stopping after any number leaves a random sample.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from leveler.app.templating import templates

PRIVATE = {"Cache-Control": "no-store"}
DEFAULT_JUDGE = "native-speaker"


class ComparisonAnswer(BaseModel):
    id: str
    pair: str
    shown_first: Literal[0, 1]  # which of the pair's two versions was shown first
    choice: Literal["first", "second", "same"]
    judge: str = DEFAULT_JUDGE
    response_ms: int | None = None
    comment: str = ""
    time: datetime


class Comparisons:
    def __init__(self, directory: Path):
        self.pairs_path = directory / "comparisons" / "pairs.jsonl"
        self.log = directory / "comparison_answers.jsonl"
        self.lock = Lock()

    @staticmethod
    def _lines(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def pairs(self) -> list[dict]:
        return self._lines(self.pairs_path)

    def answered(self, judge: str) -> set[str]:
        with self.lock:
            return {r["pair"] for r in self._lines(self.log) if r["judge"] == judge}

    def next_pair(self, judge: str) -> tuple[dict | None, int, int]:
        """The first pair the judge has not answered, how many they have, and how many there
        are."""
        pairs = self.pairs()
        answered = self.answered(judge)
        done = sum(pair["id"] in answered for pair in pairs)
        return next((p for p in pairs if p["id"] not in answered), None), done, len(pairs)

    def record(self, answer: ComparisonAnswer) -> None:
        """Log one answer (once per id)."""
        pair = next((p for p in self.pairs() if p["id"] == answer.pair), None)
        if pair is None:
            raise KeyError(answer.pair)
        labels = [version["label"] for version in pair["versions"]]
        first = labels[answer.shown_first]
        second = labels[1 - answer.shown_first]
        record = {
            "id": answer.id,
            "time": answer.time.isoformat(),
            "judge": answer.judge,
            "pair": answer.pair,
            "shown_first": first,
            "choice": answer.choice,
            "chosen": {"first": first, "second": second, "same": None}[answer.choice],
            "response_ms": answer.response_ms,
            "comment": answer.comment.strip(),
        }
        with self.lock:
            if any(r["id"] == answer.id for r in self._lines(self.log)):
                return
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")


def side_shown_first(judge: str, pair_id: str) -> int:
    """Which of a pair's two versions this judge sees first: a coin fixed per judge and pair
    (a hash, so reloading the page cannot swap the sides), fair across pairs."""
    return hashlib.sha256(f"{judge}|{pair_id}".encode()).digest()[0] & 1


router = APIRouter(prefix="/compare")


@router.get("", response_class=HTMLResponse)
def compare_page(request: Request, judge: str = DEFAULT_JUDGE):
    comparisons: Comparisons = request.app.state.comparisons
    pair, done, total = comparisons.next_pair(judge)
    shown = None
    if pair:
        first = side_shown_first(judge, pair["id"])
        shown = {
            "pair": pair["id"],
            "shown_first": first,
            "texts": [pair["versions"][first]["text"], pair["versions"][1 - first]["text"]],
        }
    return templates.TemplateResponse(
        request,
        "compare.html",
        {"shown": shown, "done": done, "total": total, "judge": judge},
        headers=PRIVATE,
    )


@router.post("")
def answer_comparison(request: Request, answer: ComparisonAnswer):
    try:
        request.app.state.comparisons.record(answer)
    except KeyError:
        raise HTTPException(status_code=404, detail="Pair unavailable") from None
    return JSONResponse({"saved": True}, headers=PRIVATE)
