"""Split a text into chunks at paragraph boundaries.

Paragraphs are blocks separated by blank lines. A text with no blank lines
(one paragraph per line, common in web novels) uses lines as paragraphs.

A paragraph that is dialogue (it starts with a quotation mark or dash) is
glued to the paragraph before it, so a chunk never starts with a reply cut off
from what precedes it. These glued groups are packed greedily into chunks of
about `target` eojeol (whitespace-separated words). A group is only split if it
exceeds `hard_cap`: first between its paragraphs, then, for a single paragraph
that is itself too long, between sentences.

Chunk ids are `c0007-1a2b3c4d`: position plus a hash of the chunk text, so a
resumed run notices if the text or the chunking parameters changed.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

DEFAULT_TARGET = 200
DEFAULT_HARD_CAP = 400

_DIALOGUE_START = tuple("\"'“‘「『—―")
_BLANK = re.compile(r"\n[ \t\u3000]*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?。…])[\"'”’」』]*\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    index: int
    text: str

    @property
    def eojeol(self) -> int:
        return eojeol(self.text)


def eojeol(text: str) -> int:
    return len(text.split())


def paragraph_separator(text: str) -> str:
    """'\\n\\n' if the text separates paragraphs with blank lines, else '\\n'."""
    return "\n\n" if _BLANK.search(text.strip()) else "\n"


def paragraphs(text: str) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    parts = _BLANK.split(text) if paragraph_separator(text) == "\n\n" else text.split("\n")
    return [p.strip() for p in parts if p.strip()]


def is_dialogue(paragraph: str) -> bool:
    return paragraph.lstrip().startswith(_DIALOGUE_START)


def _groups(paras: list[str]) -> list[list[str]]:
    """Narration paragraph + the dialogue paragraphs that follow it."""
    groups: list[list[str]] = []
    for p in paras:
        if groups and is_dialogue(p):
            groups[-1].append(p)
        else:
            groups.append([p])
    return groups


def _split_sentences(paragraph: str, hard_cap: int) -> list[str]:
    """A too-long paragraph -> pieces of at most hard_cap eojeol, cut between sentences
    (or between words if one sentence alone is too long)."""
    sentences = [s for s in _SENTENCE_END.split(paragraph) if s.strip()]
    pieces: list[str] = []
    cur: list[str] = []
    for s in sentences:
        words = s.split()
        while len(words) > hard_cap:  # a single giant sentence
            if cur:
                pieces.append(" ".join(cur))
                cur = []
            pieces.append(" ".join(words[:hard_cap]))
            words = words[hard_cap:]
        if cur and eojeol(" ".join(cur)) + len(words) > hard_cap:
            pieces.append(" ".join(cur))
            cur = []
        cur.extend(words)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _units(groups: list[list[str]], hard_cap: int) -> list[list[str]]:
    """Groups no larger than hard_cap (splitting only those that exceed it)."""
    out: list[list[str]] = []
    for g in groups:
        if sum(eojeol(p) for p in g) <= hard_cap:
            out.append(g)
            continue
        for p in g:
            if eojeol(p) <= hard_cap:
                out.append([p])
            else:
                out.extend([piece] for piece in _split_sentences(p, hard_cap))
    return out


def chunk_text(
    text: str, target: int = DEFAULT_TARGET, hard_cap: int = DEFAULT_HARD_CAP
) -> list[Chunk]:
    if target < 1 or hard_cap < target:
        raise ValueError("need 1 <= target <= hard_cap")
    sep = paragraph_separator(text)
    packed: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for unit in _units(_groups(paragraphs(text)), hard_cap):
        n = sum(eojeol(p) for p in unit)
        # close the current chunk if adding this unit overshoots the target and
        # the current chunk is already at least half the target (or would pass the cap)
        if cur and size + n > target and (size >= target / 2 or size + n > hard_cap):
            packed.append(cur)
            cur, size = [], 0
        cur.extend(unit)
        size += n
    if cur:
        packed.append(cur)
    chunks = []
    for i, paras in enumerate(packed):
        body = sep.join(paras)
        digest = hashlib.sha1(body.encode("utf-8")).hexdigest()[:8]
        chunks.append(Chunk(f"c{i:04d}-{digest}", i, body))
    return chunks
