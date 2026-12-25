"""Reading-order steps of a book (docs/glossary.md section 3).

A step is a chapter, or a part of one when the chapter is longer than the step size. Long
chapters are cut at the paragraph break nearest below the limit; a single paragraph longer than
the limit is cut at the last sentence end below it, or at the limit if there is none.

The text sent is what the reader shows: the scored, non-image blocks of `split_blocks`, indexed
exactly as the reader indexes them (position among the non-image blocks). The chapter title goes
in as its own line in the chapter's first step, with block index `TITLE_BLOCK`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from leveler.books.blocks import split_blocks, split_chapters
from leveler.text.names import normalise

DEFAULT_STEP_CHARACTERS = 8_000
TITLE_BLOCK = -1  # the chapter title is not a reader block
PIECE_SEPARATOR = "\n\n"
_SENTENCE_END = re.compile(r"[.!?。…]+[\"'”’」』)\]]*\s+")


@dataclass(frozen=True)
class Piece:
    """A block, or a part of a long one: `text` starts at character `start` of the block."""

    block: int
    start: int
    text: str


@dataclass(frozen=True)
class Step:
    number: int  # 1-based, in reading order over the whole book
    chapter: int  # 0-based chapter index
    chapter_title: str
    pieces: tuple[Piece, ...]

    @property
    def text(self) -> str:
        """The passage: the pieces separated by blank lines."""
        return PIECE_SEPARATOR.join(piece.text for piece in self.pieces)

    @property
    def characters(self) -> int:
        return len(self.text)

    @property
    def blocks(self) -> list[int]:
        """[first, last] reader block index of the step (the title is not counted)."""
        indexes = [piece.block for piece in self.pieces if piece.block != TITLE_BLOCK]
        return [min(indexes), max(indexes)] if indexes else []

    def piece_offsets(self) -> list[int]:
        """Where each piece starts in `text`."""
        offsets, position = [], 0
        for piece in self.pieces:
            offsets.append(position)
            position += len(piece.text) + len(PIECE_SEPARATOR)
        return offsets

    def locate(self, start: int, end: int) -> tuple[int, int, int] | None:
        """(block, start, end) in block coordinates of a span of `text`; None if it crosses
        pieces."""
        for piece, offset in zip(self.pieces, self.piece_offsets(), strict=True):
            if offset <= start and end <= offset + len(piece.text):
                return piece.block, piece.start + start - offset, piece.start + end - offset
        return None

    def offset_of(self, block: int, position: int) -> int | None:
        """Where character `position` of reader block `block` is in `text`; None if this step
        does not hold it."""
        for piece, offset in zip(self.pieces, self.piece_offsets(), strict=True):
            if piece.block == block and piece.start <= position <= piece.start + len(piece.text):
                return offset + position - piece.start
        return None


def cut_paragraph(text: str, limit: int) -> list[tuple[int, str]]:
    """(start, part) pieces of at most `limit` characters: cut at the last sentence end below
    the limit, or at the limit if there is none."""
    parts: list[tuple[int, str]] = []
    start = 0
    while len(text) - start > limit:
        window = text[start : start + limit]
        ends = [match.end() for match in _SENTENCE_END.finditer(window)]
        cut = ends[-1] if ends else limit
        parts.append((start, text[start : start + cut]))
        start += cut
    parts.append((start, text[start:]))
    return [(offset, part) for offset, part in parts if part.strip()]


def chapter_pieces(title: str, body: str, limit: int) -> list[Piece]:
    """The title line and every scored block of a chapter, long blocks cut."""
    pieces = [Piece(TITLE_BLOCK, 0, normalise(title).strip())] if title.strip() else []
    blocks = [block for block in split_blocks(body, title) if not block.image]
    for index, block in enumerate(blocks):
        if not block.scored:
            continue
        pieces += [Piece(index, start, part) for start, part in cut_paragraph(block.text, limit)]
    return pieces


def last_chapter(markdown: str) -> int:
    """The index (0-based, as in the reader's URL) of a book's last chapter."""
    return len(split_chapters(markdown, "")) - 1


def listed_through_chapter(steps: list[Step], done: set[int], chapters: int) -> int:
    """The last chapter (0-based) such that every step of it and of every chapter before it is
    in `done` (step numbers); -1 when the book's first step is not. A chapter without steps (no
    scored text) is passed over, so a book of `chapters` chapters whose steps are all done is
    listed through its last chapter."""
    first_missing = next((step.chapter for step in steps if step.number not in done), None)
    return chapters - 1 if first_missing is None else first_missing - 1


def book_steps(markdown: str, step_characters: int = DEFAULT_STEP_CHARACTERS) -> list[Step]:
    """Steps in reading order. Pieces are added to a step until the next one would pass
    `step_characters`; chapters without scored text are skipped."""
    steps: list[Step] = []
    for chapter, (title, body) in enumerate(split_chapters(markdown, "")):
        current: list[Piece] = []
        length = 0
        for piece in chapter_pieces(title, body, step_characters):
            added = len(piece.text) + (len(PIECE_SEPARATOR) if current else 0)
            only_title = all(existing.block == TITLE_BLOCK for existing in current)
            if current and not only_title and length + added > step_characters:
                steps.append(Step(len(steps) + 1, chapter, title, tuple(current)))
                current, length, added = [], 0, len(piece.text)
            current.append(piece)
            length += added
        if any(piece.block != TITLE_BLOCK for piece in current):
            steps.append(Step(len(steps) + 1, chapter, title, tuple(current)))
    return steps


def step_pieces(step: Step, characters: int) -> list[Step]:
    """A step cut into smaller steps (same number and chapter) of about `characters`, at piece
    (block) boundaries: pieces are added until the next would pass the size; a single piece
    longer than that is its own. The title line stays with what follows it."""
    groups: list[list[Piece]] = []
    current: list[Piece] = []
    length = 0
    for piece in step.pieces:
        added = len(piece.text) + (len(PIECE_SEPARATOR) if current else 0)
        only_title = all(existing.block == TITLE_BLOCK for existing in current)
        if current and not only_title and length + added > characters:
            groups.append(current)
            current, length, added = [], 0, len(piece.text)
        current.append(piece)
        length += added
    if current:
        groups.append(current)
    return [Step(step.number, step.chapter, step.chapter_title, tuple(group)) for group in groups]


def text_sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence of one block's text: cut after sentence ends."""
    spans = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        spans.append((start, match.end()))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def sentence_spans(step: Step) -> list[tuple[int, int]]:
    """(start, end) in the step text of each sentence: every piece cut after sentence ends."""
    return [
        (offset + start, offset + end)
        for piece, offset in zip(step.pieces, step.piece_offsets(), strict=True)
        for start, end in text_sentence_spans(piece.text)
    ]


def written_words(text: str) -> list[tuple[int, int, str]]:
    """(start, end, word) of each space-separated word of `text` without the punctuation and
    quotes around it (the word's own particles and endings stay)."""
    found = []
    for match in re.finditer(r"\S+", text):
        inner = re.search(r"\w(?:.*\w)?", match.group(), re.DOTALL)
        if inner:
            found.append(
                (match.start() + inner.start(), match.start() + inner.end(), inner.group())
            )
    return found
