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
    # What a page view showed, so later changes to the analysis cannot orphan its evidence.
    # The context is every paragraph the page touches, in full, joined with "\n"; the window is
    # the visible page within it. Analysis works on whole paragraphs, so the context is stored.
    context_text: str | None = None
    page_window: tuple[int, int] | None = None  # character offsets into context_text
    spans: dict[WordId, tuple[int, int]] | None = None  # character offsets into context_text
    surfaces: dict[WordId, str] | None = None
    lemmas: dict[WordId, str] | None = None  # the lemma each occurrence had when shown
    analysis_version: str | None = None  # identifies the code and lexicon that produced lemmas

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
        snapshot = (
            self.context_text,
            self.page_window,
            self.spans,
            self.surfaces,
            self.lemmas,
            self.analysis_version,
        )
        present = [field is not None for field in snapshot]
        if self.kind == "shown":
            if not all(present):
                raise ValueError(
                    "A page view must carry its context, window, spans, surfaces and lemmas"
                )
            self.validate_snapshot()
        elif any(present):
            raise ValueError("Only a page view can carry what it showed")
        return self

    def validate_snapshot(self):
        """Check that the stored window, spans, surfaces and lemmas describe the stored context."""
        window_start, window_end = self.page_window
        if not 0 <= window_start < window_end <= len(self.context_text):
            raise ValueError("The page window must be a non-empty range of the context")
        for name in ("spans", "surfaces", "lemmas"):
            if getattr(self, name).keys() != self.baseline.keys():
                raise ValueError(f"The {name} must cover the page's occurrences")
        for word, (start, end) in self.spans.items():
            if not 0 <= start < end <= len(self.context_text):
                raise ValueError(f"The span of {word} must lie within the context")
            if start >= window_end or end <= window_start:
                raise ValueError(f"The span of {word} must overlap the page window")
            if self.context_text[start:end] != self.surfaces[word]:
                raise ValueError(f"The surface of {word} must be its span of the context")


class ReadingBatch(BaseModel):
    events: list[ReadingEvent] = Field(min_length=1, max_length=100)


def read_reading_events(path: Path) -> list[ReadingEvent]:
    """Read a snapshot of the reader log, preserving file order."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [ReadingEvent.model_validate_json(line) for line in file if line.strip()]
