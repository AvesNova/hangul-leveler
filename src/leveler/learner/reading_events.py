"""Reading event schema shared by the app and offline replay."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, Field, model_validator

BOOK = "dallergut-dream-department-store"
BookId = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")]
WordId = Annotated[str, Field(pattern=r"^\d+:\d+$")]
Probability = Annotated[float, Field(ge=0, le=1)]


class ReadingEvent(BaseModel):
    id: UUID
    visit: UUID
    # Events recorded when there was a single book belong to this book.
    book: BookId = BOOK
    chapter: int = Field(ge=0)
    version: str = Field(pattern=r"^[0-9a-f]{16}$")
    time: AwareDatetime
    elapsed_ms: float = Field(ge=0, allow_inf_nan=False)
    kind: Literal["shown", "advance", "tap", "gloss", "undo", "rating", "hidden", "visible"]
    page_view: UUID
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    word: WordId | None = None
    tap_area: Literal["word", "attachment"] | None = None
    rating: Literal["knew", "figured_out", "didnt_know"] | None = None
    meaning_shown: bool | None = None
    # A snapshot of the available quiz-based baseline, in reading order.
    baseline: dict[WordId, Probability | None] | None = None
    baseline_model: Literal["shared_continuous_strength"] | None = None
    lemmas: dict[WordId, str] | None = None

    @model_validator(mode="after")
    def validate_event(self):
        if self.start >= self.end:
            raise ValueError("A page must contain text")
        if (self.kind in {"tap", "gloss", "undo", "rating"}) != (self.word is not None):
            raise ValueError("Word events must identify an occurrence")
        if (self.kind == "rating") != (self.rating is not None):
            raise ValueError("Ratings must identify an outcome")
        if self.tap_area is not None and self.kind != "tap":
            raise ValueError("Only tap events can identify the tapped area")
        if (self.kind == "gloss") != (self.meaning_shown is not None):
            raise ValueError("Gloss events must say whether a meaning was shown")
        if (self.kind == "shown") != (self.baseline is not None):
            raise ValueError("A page view must carry its baseline snapshot")
        if self.baseline_model is not None and self.kind != "shown":
            raise ValueError("Only a page view can identify its prediction model")
        if self.lemmas is not None and (
            self.baseline is None or self.lemmas.keys() != self.baseline.keys()
        ):
            raise ValueError("A lemma snapshot must cover the page's occurrences")
        return self


class ReadingBatch(BaseModel):
    events: list[ReadingEvent] = Field(min_length=1, max_length=100)


def read_reading_events(path: Path) -> list[ReadingEvent]:
    """Read a snapshot of the reader log, preserving file order."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [ReadingEvent.model_validate_json(line) for line in file if line.strip()]
