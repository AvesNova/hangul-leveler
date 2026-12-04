"""Prepare private book chapters and record developer-reading measurements."""

from __future__ import annotations

import hashlib
import json
import re
from functools import cached_property, lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, Field, model_validator

from leveler.app.settings import AppSettings
from leveler.app.templating import templates
from leveler.learner.current import NoObservations, current_model
from leveler.text import names, tags
from leveler.text.analyser import Analyser
from leveler.text.lexicon import glosses
from leveler.text.scorer import unit_recall

router = APIRouter(prefix="/reader")
PRIVATE = {"Cache-Control": "no-store"}
BOOK = "dallergut-dream-department-store"
BookId = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")]
WordId = Annotated[str, Field(pattern=r"^\d+:\d+$")]
Probability = Annotated[float, Field(ge=0, le=1)]


def revision(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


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
        return self


class ReadingBatch(BaseModel):
    events: list[ReadingEvent] = Field(min_length=1, max_length=100)


class Reader:
    """Private Markdown library and its append-only, retry-safe reading log."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.books_dir = settings.private_repo / "books"
        self.log = settings.private_repo / "reader" / "events.jsonl"
        self.lock = Lock()
        self.preparation_lock = Lock()
        self.load_chapters = lru_cache(maxsize=16)(self._load_chapters)
        self.load_model = lru_cache(maxsize=1)(self._load_model)
        self.prepare = lru_cache(maxsize=8)(self._prepare)

    @cached_property
    def analyser(self):
        from kiwipiepy import Kiwi

        return Analyser(Kiwi(model_type="cong-global"))

    @cached_property
    def meanings(self):
        return glosses.reader_meaning_lookup(self.settings.data_dir)

    @cached_property
    def history(self):
        history = ReadingHistory()
        if self.log.exists():
            with self.log.open(encoding="utf-8") as file:
                for line in file:
                    if line.strip():
                        history.apply(ReadingEvent.model_validate_json(line))
        return history

    def books(self) -> dict[str, Path]:
        root = self.books_dir.resolve()
        return {
            path.parent.name: path
            for path in sorted(self.books_dir.glob("*/book.md"))
            if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", path.parent.name)
            and path.resolve().is_relative_to(root)
            and path.is_file()
        }

    def chapters(self, path: Path):
        modified = revision(path)
        return self.load_chapters(path, modified) if modified is not None else []

    def _load_chapters(self, path: Path, _modified: int):
        if not path.is_file():
            return []
        source = names.normalise(path.read_text(encoding="utf-8"))
        headings = re.findall(r"^(#{1,2}) +(.+)$", source, flags=re.MULTILINE)
        main_headings = sum(level == "#" for level, _ in headings)
        level = "##" if main_headings <= 1 and any(h == "##" for h, _ in headings) else "#"
        sections = re.split(rf"^{level} +(.+)$", source, flags=re.MULTILINE)
        if len(sections) == 1 and source.strip():
            return [(book_title(path.parent.name), source)]
        return list(zip(sections[1::2], sections[2::2], strict=True))

    def _load_model(self, _modifications: tuple[int | None, ...]):
        from leveler.cli import load_lexicon

        lexicon = load_lexicon(self.settings.lexicon, self.settings.data_dir)
        try:
            learner = current_model(
                lexicon, self.settings.observations, self.settings.facts, self.settings.cache_dir
            )
        except NoObservations:
            learner = None
        return lexicon, learner

    def chapter_data(self, path: Path, chapter: int, title: str, body: str):
        book = path.parent.name
        glossary = path.with_name("names.txt")
        excluded = names.load(glossary) if glossary.is_file() else frozenset()
        settings = self.settings
        with self.preparation_lock:
            # A model fit or Kiwi analysis can be expensive. Serialize cache misses so
            # adjacent-chapter prefetch cannot start a duplicate fit.
            model_key = tuple(
                revision(path) for path in (settings.lexicon, settings.observations, settings.facts)
            )
            data = self.prepare(title, body, excluded, model_key)
        with self.lock:
            position, marks = self.history.chapter(book, chapter, data["version"])
        return {**data, "book": book, "chapter": chapter, "position": position, "marks": marks}

    def _prepare(self, title, body, excluded, model_key):
        lexicon, learner = self.load_model(model_key)
        # This book uses level-one headings, paragraphs, and standalone image placeholders.
        body = re.sub(r"^\s*(?:!\[.*?\]\(.*?\)|<img\b[^>]*>)\s*$", "", body, flags=re.MULTILINE)
        paragraphs = [p.strip() for p in re.split(r"\n[ \t]*\n", body) if p.strip()]
        words = {}
        rendered = []
        for number, paragraph in enumerate(paragraphs):
            units = self.analyser.analyse(paragraph, excluded, lexicon.has_noun)
            spans = {}
            cursor = 0
            for unit in units:
                if unit.category != tags.CONTENT:
                    continue
                start = max(cursor, min(m.start for m in unit.morphs))
                end = max(m.end for m in unit.morphs)
                if start >= end:
                    continue
                resolved = lexicon.resolve(unit, prefer_longest=True)
                word_id = f"{number}:{start}"
                words[word_id] = {
                    "lemma": resolved.lemma,
                    "meanings": self.meanings(resolved.lemma, resolved.pos),
                    "baseline": unit_recall(resolved, learner) if learner is not None else None,
                }
                spans[start] = (end, word_id)
                cursor = end
            groups = []
            for match in re.finditer(r"\S+", paragraph):
                start, end = match.span()
                pieces = []
                for offset in range(start, end):
                    if offset not in spans:
                        continue
                    word_end, word_id = spans[offset]
                    if start < offset:
                        pieces.append([paragraph[start:offset], None])
                    pieces.append([paragraph[offset : min(word_end, end)], word_id])
                    start = word_end
                if start < end:
                    pieces.append([paragraph[start:end], None])
                groups.append(pieces)
            rendered.append(groups)
        identity = [title, rendered, {key: value["lemma"] for key, value in words.items()}]
        version = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]
        return {"version": version, "paragraphs": rendered, "words": words}

    def append(self, events: list[ReadingEvent]):
        with self.lock:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            history = self.history
            with self.log.open("a", encoding="utf-8") as file:
                for event in events:
                    if event.id not in history.ids:
                        file.write(event.model_dump_json(exclude_none=True) + "\n")
                        file.flush()
                        history.apply(event)


class ReadingHistory:
    """Restore bookmarks and visual marks from the same log used for measurements."""

    def __init__(self):
        self.ids = set()
        self.last_views = {}
        self.positions = {}
        self.marks = {}

    def apply(self, event: ReadingEvent):
        self.ids.add(event.id)
        chapter = (event.book, event.chapter, event.version)
        if event.kind == "shown":
            previous = self.positions.get(chapter)
            if previous is None or event.time >= previous.time:
                self.positions[chapter] = event
            last = self.last_views.get(event.book)
            if last is None or event.time >= last.time:
                self.last_views.pop(event.book, None)
                self.last_views[event.book] = event
        if event.word is not None and event.kind in {"tap", "undo"}:
            word_events = self.marks.setdefault(chapter, {})
            previous = word_events.get(event.word)
            if previous is None or event.time >= previous.time:
                word_events[event.word] = event

    def chapter(self, book: str, index: int, version: str):
        chapter = (book, index, version)
        position = self.positions.get(chapter)
        marked = sorted(
            word for word, event in self.marks.get(chapter, {}).items() if event.kind == "tap"
        )
        return position.start if position else 0, marked


def book_title(book: str) -> str:
    return book.replace("-", " ").title()


@router.get("")
def library(request: Request):
    reader = request.app.state.reader
    books = {}
    with reader.lock:
        last_views = reader.history.last_views.copy()
    for book, path in reader.books().items():
        titles = [title for title, _ in reader.chapters(path)]
        if not titles:
            continue
        last_view = last_views.get(book)
        books[book] = {
            "title": book_title(book),
            "chapters": titles,
            "resume": last_view.chapter if last_view and last_view.chapter < len(titles) else None,
            "first": next((i for i, title in enumerate(titles) if title.startswith("프롤로그")), 0),
        }
    # Prefer the later log entry when two views have the same timestamp.
    recently_read = [event for book, event in reversed(last_views.items()) if book in books]
    active = max(recently_read, key=lambda event: event.time).book if recently_read else None
    return templates.TemplateResponse(
        request,
        "reader.html",
        {"data": {"books": books, "active": active, "legacy": BOOK}},
        headers=PRIVATE,
    )


@router.get("/books/{book}/chapters/{chapter}")
def get_chapter_data(request: Request, book: BookId, chapter: int):
    reader = request.app.state.reader
    path = reader.books().get(book)
    chapters = reader.chapters(path) if path else []
    if not 0 <= chapter < len(chapters):
        raise HTTPException(status_code=404, detail="Chapter unavailable")
    title, body = chapters[chapter]
    return JSONResponse(reader.chapter_data(path, chapter, title, body), headers=PRIVATE)


@router.post("/events")
def record(request: Request, batch: ReadingBatch):
    reader = request.app.state.reader
    books = reader.books()
    if any(event.book not in books for event in batch.events):
        raise HTTPException(status_code=404, detail="Book unavailable")
    reader.append(batch.events)
    return {"saved": True}
