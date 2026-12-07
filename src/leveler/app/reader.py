"""Prepare private book chapters and record developer-reading measurements."""

from __future__ import annotations

import hashlib
import json
import re
from functools import cached_property, lru_cache
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from leveler.app.settings import AppSettings
from leveler.app.templating import templates
from leveler.books.slug import is_valid_slug
from leveler.learner.current import NoObservations
from leveler.learner.current_strength import StrengthLearner, current_strength
from leveler.learner.reading_events import (
    BOOK,
    BookId,
    ReadingBatch,
    ReadingEvent,
    read_reading_events,
)
from leveler.learner.reading_evidence import ReadingEvidence, ResolvedSpan, reading_evidence
from leveler.learner.reading_pages import (
    PARAGRAPH_SEPARATOR,
    ChapterLayout,
    PageGroup,
    WordPlace,
)
from leveler.paths import git_commit
from leveler.text import names, tags
from leveler.text.analyser import Analyser
from leveler.text.lexicon import glosses
from leveler.text.scorer import unit_reading_probability

router = APIRouter(prefix="/reader")
PRIVATE = {"Cache-Control": "no-store"}


def revision(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


class Reader:
    """Private Markdown library and its append-only, retry-safe reading log."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.books_dir = settings.private_repo / "books"
        self.log = settings.private_repo / "reader" / "events.jsonl"
        self.lock = Lock()
        self.preparation_lock = Lock()
        self.model_lock = Lock()
        self.load_chapters = lru_cache(maxsize=16)(self._load_chapters)
        self.lexicon = lru_cache(maxsize=2)(self._load_lexicon)
        self.load_model = lru_cache(maxsize=1)(self._load_model)
        self.prepare = lru_cache(maxsize=8)(self._prepare)
        self.analyse_chapter = lru_cache(maxsize=8)(self._analyse_chapter)
        self.resolve_page = lru_cache(maxsize=512)(self._resolve_page)

    @cached_property
    def analyser(self):
        from kiwipiepy import Kiwi

        return Analyser(Kiwi(model_type="cong-global"))

    @cached_property
    def meanings(self):
        return glosses.reader_meaning_lookup(self.settings.data_dir)

    @cached_property
    def analysis_version(self) -> str:
        """Identify the code and lexicon behind the lemmas recorded with each page view."""
        meta = self.lexicon(revision(self.settings.lexicon)).meta or {}
        return f"{git_commit() or 'unknown'};lexicon={meta.get('fingerprint', 'unknown')}"

    @cached_property
    def history(self):
        history = ReadingHistory()
        for event in read_reading_events(self.log):
            history.apply(event)
        return history

    def books(self) -> dict[str, Path]:
        root = self.books_dir.resolve()
        return {
            path.parent.name: path
            for path in sorted(self.books_dir.glob("*/book.md"))
            if is_valid_slug(path.parent.name)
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

    def _load_lexicon(self, _modified: int | None):
        from leveler.cli import load_lexicon

        return load_lexicon(self.settings.lexicon, self.settings.data_dir)

    def learner(self) -> StrengthLearner | None:
        """Return the cached joint model for the current evidence logs."""
        settings = self.settings
        model_key = tuple(
            revision(path)
            for path in (settings.lexicon, settings.observations, settings.facts, self.log)
        )
        with self.model_lock:
            return self.load_model(model_key)

    def _load_model(self, modifications: tuple[int | None, ...]) -> StrengthLearner | None:
        settings = self.settings
        try:
            return current_strength(
                self.lexicon(modifications[0]),
                settings.observations,
                settings.facts,
                settings.cache_dir,
                self.measurements(),
            )
        except NoObservations:
            return None

    def chapter_data(self, path: Path, chapter: int, title: str, body: str):
        book = path.parent.name
        excluded = self.excluded_names(path)
        learner = self.learner()
        with self.preparation_lock:
            data = self.prepare(title, body, excluded, revision(self.settings.lexicon), learner)
        with self.lock:
            position, marks = self.history.chapter(book, chapter, data["version"])
        return {**data, "book": book, "chapter": chapter, "position": position, "marks": marks}

    @staticmethod
    def excluded_names(path: Path) -> frozenset[str]:
        glossary = path.with_name("names.txt")
        return names.load(glossary) if glossary.is_file() else frozenset()

    def measurements(self, book: str | None = None) -> list[ReadingEvidence]:
        """Materialize evidence from a consistent read of the append-only log."""
        with self.lock:
            events = read_reading_events(self.log)
        return reading_evidence(
            (event for event in events if book is None or event.book == book),
            self.resolve_page_in_book,
        )

    def resolve_page_in_book(self, book: str, context_text: str) -> list[ResolvedSpan]:
        """Resolve a stored page context with the current analysis, excluding the book's names."""
        path = self.books().get(book)
        excluded = self.excluded_names(path) if path else frozenset()
        return self.resolve_page(context_text, excluded, revision(self.settings.lexicon))

    def _resolve_page(self, context_text: str, excluded, lexicon_revision) -> list[ResolvedSpan]:
        """Analyse a stored page context paragraph by paragraph, as the chapter analysis does."""
        lexicon = self.lexicon(lexicon_revision)
        paragraphs = context_text.split(PARAGRAPH_SEPARATOR)
        with self.preparation_lock:
            analysed = self.analyse_paragraphs(paragraphs, excluded, lexicon)
        resolved = []
        offset = 0
        for paragraph, words in zip(paragraphs, analysed, strict=True):
            resolved.extend(
                ResolvedSpan(offset + start, offset + end, unit.lemma) for start, end, unit in words
            )
            offset += len(paragraph) + len(PARAGRAPH_SEPARATOR)
        return resolved

    def rendered_chapter(self, book: str, chapter: int):
        """The analysed rendering of a chapter of the current book file, if it exists."""
        path = self.books().get(book)
        chapters = self.chapters(path) if path else []
        if not 0 <= chapter < len(chapters):
            return None
        title, body = chapters[chapter]
        with self.preparation_lock:
            return self.analyse_chapter(
                title, body, self.excluded_names(path), revision(self.settings.lexicon)
            )

    def _prepare(
        self,
        title,
        body,
        excluded,
        lexicon_revision,
        learner: StrengthLearner | None,
    ):
        chapter = self.analyse_chapter(title, body, excluded, lexicon_revision)
        resolved = chapter["words"]
        probabilities = {}
        if learner is not None:
            lemmas = sorted(
                {
                    unit.scored_entry.lemma
                    for unit in resolved.values()
                    if unit.scored_entry is not None
                }
            )
            probabilities = dict(zip(lemmas, learner.reading(lemmas).tolist(), strict=True))
        words = {
            key: {
                "lemma": unit.lemma,
                "meanings": self.meanings(unit.lemma, unit.pos),
                "baseline": unit_reading_probability(unit, probabilities.get)
                if learner is not None
                else None,
            }
            for key, unit in resolved.items()
        }
        paragraphs = [
            dict(content_tokens=0, expected_lookups=0.0 if learner else None)
            for _ in chapter["paragraphs"]
        ]
        for key, word in words.items():
            row = paragraphs[int(key.split(":")[0])]
            row["content_tokens"] += 1
            if word["baseline"] is not None:
                row["expected_lookups"] += 1 - word["baseline"]
        for row in paragraphs:
            count = row["content_tokens"]
            row["lookup_rate"] = row["expected_lookups"] / count if learner and count else None
        difficulty = {
            "expected_lookups": sum(row["expected_lookups"] for row in paragraphs)
            if learner
            else None,
            "content_tokens": len(words),
            "paragraphs": paragraphs,
        }
        paragraph_texts, groups, word_places = chapter["layout"]
        layout = {
            "separator": PARAGRAPH_SEPARATOR,
            "paragraphs": [{"text": text, "length": len(text)} for text in paragraph_texts],
            "groups": [{"paragraph": g.paragraph, "start": g.start, "end": g.end} for g in groups],
            "words": {
                word: {
                    "paragraph": place.paragraph,
                    "start": place.start,
                    "end": place.end,
                    "surface": paragraph_texts[place.paragraph][place.start : place.end],
                }
                for word, place in word_places.items()
            },
        }
        return {
            "version": chapter["version"],
            "paragraphs": chapter["paragraphs"],
            "words": words,
            "layout": layout,
            "analysis_version": self.analysis_version,
            "difficulty": difficulty,
            "baseline_model": "shared_continuous_strength" if learner else None,
        }

    def analyse_paragraphs(self, paragraphs: list[str], excluded, lexicon):
        """The content words of each whole paragraph as (start, end, resolved unit), in order.

        The one place a paragraph becomes content words: the chapter analysis, the page
        snapshots built from it and the re-resolution of stored page contexts all use it.
        """
        analysed = []
        for paragraph in paragraphs:
            words = []
            cursor = 0
            for unit in self.analyser.analyse(paragraph, excluded, lexicon.has_noun):
                if unit.category != tags.CONTENT:
                    continue
                start = max(cursor, min(m.start for m in unit.morphs))
                end = max(m.end for m in unit.morphs)
                if start >= end:
                    continue
                words.append((start, end, lexicon.resolve(unit, prefer_longest=True)))
                cursor = end
            analysed.append(words)
        return analysed

    def _analyse_chapter(self, title, body, excluded, lexicon_revision):
        lexicon = self.lexicon(lexicon_revision)
        paragraphs = split_paragraphs(body)
        words = {}
        places = {}
        rendered = []
        groups = []
        for number, content in enumerate(self.analyse_paragraphs(paragraphs, excluded, lexicon)):
            paragraph = paragraphs[number]
            spans = {}
            for start, end, resolved in content:
                word_id = f"{number}:{start}"
                words[word_id] = resolved
                places[word_id] = WordPlace(number, start, end)
                spans[start] = (end, word_id)
            paragraph_groups = []
            for match in re.finditer(r"\S+", paragraph):
                start, end = match.span()
                group_words = tuple(
                    spans[offset][1] for offset in range(start, end) if offset in spans
                )
                groups.append(PageGroup(number, start, end, group_words))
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
                paragraph_groups.append(pieces)
            rendered.append(paragraph_groups)
        identity = [title, rendered, {key: value.lemma for key, value in words.items()}]
        version = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]
        return {
            "version": version,
            "paragraphs": rendered,
            "words": words,
            "layout": ChapterLayout(paragraphs, groups, places),
        }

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


def split_paragraphs(body: str) -> list[str]:
    """The paragraphs of a chapter body as analysed and shown: blank-line separated, stripped."""
    # This book uses level-one headings, paragraphs, and standalone image placeholders.
    body = re.sub(r"^\s*(?:!\[.*?\]\(.*?\)|<img\b[^>]*>)\s*$", "", body, flags=re.MULTILINE)
    return [p.strip() for p in re.split(r"\n[ \t]*\n", body) if p.strip()]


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
