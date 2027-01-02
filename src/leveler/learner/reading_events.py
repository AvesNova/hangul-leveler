"""Reading event schema shared by the app and offline replay."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from leveler.learner.own_words import FORECAST_KINDS
from leveler.text.tags import TAPPABLE_KINDS

BOOK = "dallergut-dream-department-store"
BookId = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")]
WordId = Annotated[str, Field(pattern=r"^\d+:\d+$")]
Probability = Annotated[float, Field(ge=0, le=1)]
ForecastModel = Annotated[str, Field(pattern=r"^shared_continuous_strength(_v[0-9]+)?$")]
Kind = Literal[*TAPPABLE_KINDS]  # what an occurrence is: content, grammar, title or name


class ReadingEvent(BaseModel):
    # An unknown field means an older or newer client: refuse rather than silently drop it.
    model_config = ConfigDict(extra="forbid")

    id: UUID
    visit: UUID
    # Events recorded when there was a single book belong to this book.
    book: BookId = BOOK
    chapter: int = Field(ge=0)
    version: str = Field(pattern=r"^[0-9a-f]{16}$")
    time: AwareDatetime
    # The page's reading clock (`static/reader.js`): the phone's monotonic clock, stopped while
    # the menu or the comprehension quiz is over the page. Only differences
    # within one visit mean anything. Lines logged before 2026-12-18 ran it without stops.
    elapsed_ms: float = Field(ge=0, allow_inf_nan=False)
    # undo: the tap was a misclick (counts as no tap); check: the reader tapped, saw the gloss
    # and marked it "just checking" (not totally sure: between a lookup and no tap).
    # closed: the gloss of `word`, opened by the last gloss event before it in this page view, was
    # closed. It is evidence of nothing and ends no view (`reading_evidence.page_views` drops it).
    # There is none when the page was left with the gloss open, nor before data format 20.
    kind: Literal[
        "shown", "advance", "tap", "gloss", "closed", "undo", "check", "hidden", "visible"
    ]
    page_view: UUID
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    word: WordId | None = None
    # Only in converted old logs: the tap was on grammar attached to `word` (before every unit was
    # its own button), so it is not a tap on the word itself and is no vocabulary evidence.
    attachment_tap: Literal[True] | None = None
    # A tap, undo or check on a grammar point of several units (-기도 전에): the word ids of all
    # its units, `word` (the grammar unit tapped) among them. A content word inside it gets no
    # evidence from this: the reader looked up the grammar point, not the word.
    construction: list[WordId] | None = None
    meaning_shown: bool | None = None
    # A gloss event: whether the popup showed the description of a name or an invented word.
    # Gloss events logged before descriptions were shown (data format 7) have no such key.
    description_shown: bool | None = None
    # A snapshot of the available quiz-based baseline, in reading order.
    baseline: dict[WordId, Probability | None] | None = None
    # The model of the snapshot, with its version (`current_strength.FORECAST_MODEL`). The name
    # without one: logged before versions were (data format 15 and earlier), or by a page built
    # then; which version it was is not known.
    baseline_model: ForecastModel | None = None
    # What a page view showed, so later changes to the analysis cannot orphan its evidence.
    # The context is every paragraph the page touches, in full, joined with "\n"; the window is
    # the visible page within it. Analysis works on whole paragraphs, so the context is stored.
    context_text: str | None = None
    page_window: tuple[int, int] | None = None  # character offsets into context_text
    spans: dict[WordId, tuple[int, int]] | None = None  # character offsets into context_text
    surfaces: dict[WordId, str] | None = None
    lemmas: dict[WordId, str] | None = None  # the lemma each occurrence had when shown
    kinds: dict[WordId, Kind] | None = None  # the kind of each occurrence when shown
    tappable_kinds: list[Kind] | None = None  # the kinds that were tappable on the page
    analysis_version: str | None = None  # identifies the code and lexicon that produced lemmas

    @model_validator(mode="after")
    def validate_event(self):
        if self.start >= self.end:
            raise ValueError("A page must contain text")
        if (self.kind in {"tap", "gloss", "closed", "undo", "check"}) != (self.word is not None):
            raise ValueError("Word events must identify an occurrence")
        if self.construction is not None and (
            self.kind not in {"tap", "undo", "check"} or self.word not in self.construction
        ):
            raise ValueError("A construction must be marked through one of its units")
        if self.attachment_tap is not None and self.kind != "tap":
            raise ValueError("Only tap events can be attachment taps")
        if (self.kind == "gloss") != (self.meaning_shown is not None):
            raise ValueError("Gloss events must say whether a meaning was shown")
        if self.description_shown is not None and self.kind != "gloss":
            raise ValueError("Only gloss events say whether a description was shown")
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
            self.kinds,
            self.tappable_kinds,
            self.analysis_version,
        )
        present = [field is not None for field in snapshot]
        if self.kind == "shown":
            if not all(present):
                raise ValueError(
                    "A page view must carry its context, window, spans, surfaces, lemmas and kinds"
                )
            self.validate_snapshot()
        elif any(present):
            raise ValueError("Only a page view can carry what it showed")
        return self

    def validate_snapshot(self):
        """Check that the stored window, spans, surfaces, lemmas, kinds fit the stored context."""
        window_start, window_end = self.page_window
        if not 0 <= window_start < window_end <= len(self.context_text):
            raise ValueError("The page window must be a non-empty range of the context")
        for name in ("spans", "surfaces", "lemmas", "kinds"):
            if getattr(self, name).keys() != self.baseline.keys():
                raise ValueError(f"The {name} must cover the page's occurrences")
        if not set(self.kinds.values()) <= set(self.tappable_kinds):
            raise ValueError("Every occurrence's kind must be among the page's tappable kinds")
        for word, kind in self.kinds.items():
            if kind not in FORECAST_KINDS and self.baseline[word] is not None:
                raise ValueError(f"{word} is {kind} and has no baseline prediction")
        for word, (start, end) in self.spans.items():
            if not 0 <= start < end <= len(self.context_text):
                raise ValueError(f"The span of {word} must lie within the context")
            if start >= window_end or end <= window_start:
                raise ValueError(f"The span of {word} must overlap the page window")
            if self.context_text[start:end] != self.surfaces[word]:
                raise ValueError(f"The surface of {word} must be its span of the context")


class ReadingBatch(BaseModel):
    """A client's upload. Events are validated one by one, so one bad event cannot block the
    client's queue: the server sets it aside instead (see `Reader.refuse`)."""

    events: list[dict] = Field(min_length=1, max_length=100)


def read_reading_events(path: Path) -> list[ReadingEvent]:
    """Read a snapshot of the reader log, preserving file order."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [ReadingEvent.model_validate_json(line) for line in file if line.strip()]
