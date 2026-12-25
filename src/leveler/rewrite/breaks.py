"""How good a place to stop each paragraph break of a chapter is, rated by a model and stored
with the book.

The segmenter reads the whole chapter as numbered paragraphs and rates every break between two
paragraphs from 0 (mid-flow) to 3 (scene change); `sections.plan_breaks` then cuts the chapter
at strong breaks. Ratings are made once per chapter (`leveler rewrite breaks`) and kept in
`<book>/breaks/chNN.json` with a hash of the chapter's paragraphs, so a changed book is
noticed. Reasons are kept for inspection: they describe the plot.

Chosen on chapter 2 of the first book (2026-12-11): Sonnet with this neutral prompt used the
whole scale (98/63/19/3 of 183 breaks); Haiku with it rated 79% of breaks 1. Notes in the
private repo, `notes/section-breaks-2026-12-11/`.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from leveler.errors import Refusal
from leveler.stored import write_whole

from .roles import Calls, RoleSettings

SEGMENTER = "segmenter"
DEFAULT_SEGMENTER = RoleSettings(model="claude-sonnet-5-5", max_tokens=32000)
STRONGEST = 3
SEGMENTER_SYSTEM = """\
You are an editor splitting a Korean novel's chapter into reading sessions for a learner. \
A good place to end a session is where a reader would naturally put the book down.

The chapter is given as numbered paragraphs. Rate EVERY break between two consecutive \
paragraphs (the break after paragraph n) as a stopping point, on this scale:

3 = scene change. Any jump in time (later that day, the next morning, days later), a move \
to another place, a new episode, or a move between a story-within-the-story (a tale, a \
memory, a dream, a text being read) and the main narrative.
2 = transition within a scene. The focus, topic or point of view shifts; a conversation \
ends and narration takes over; a character arrives or leaves; a beat lands that rounds \
off what came before.
1 = minor pause. One exchange or beat ends, but the same moment and thread continue.
0 = mid-flow. Inside a conversation, an action or a line of thought; stopping here would \
cut it in half.

Rate each break on its own, by what happens in the story at that point, not by paragraph \
length. For every break rated 2 or 3, give a short reason in English (a few words).

Reply in JSON: `breaks` lists every break once, in order, as {after, strength, reason}; \
`after` is the number of the paragraph before the break; reason is empty for 0 and 1."""
SEGMENTER_SCHEMA = {
    "type": "object",
    "properties": {
        "breaks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "after": {"type": "integer"},
                    "strength": {"type": "integer", "enum": list(range(STRONGEST + 1))},
                    "reason": {"type": "string"},
                },
                "required": ["after", "strength", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["breaks"],
    "additionalProperties": False,
}


def rate_breaks(calls: Calls, paragraphs: list[str], label: str) -> dict[int, dict]:
    """{after: {after, strength, reason}} for the breaks after paragraphs 1..n-1 (1-based).
    Breaks the reply skips are asked for once more; any still missing are left out."""
    text = "\n\n".join(f"[{number}] {p}" for number, p in enumerate(paragraphs, 1))
    wanted = set(range(1, len(paragraphs)))
    ratings: dict[int, dict] = {}
    for attempt in range(2):
        missing = sorted(wanted - set(ratings))
        if not missing:
            break
        ask = (
            f"Rate the breaks after paragraphs {missing[0]} to {missing[-1]}."
            if attempt == 0
            else f"Rate only the breaks after these paragraphs: {missing}."
        )
        content = [{"type": "text", "text": text}, {"type": "text", "text": ask}]
        messages = [{"role": "user", "content": content}]
        reply = calls.json(SEGMENTER, SEGMENTER_SYSTEM, messages, label, SEGMENTER_SCHEMA)
        for entry in reply["breaks"]:
            if entry["after"] in wanted:
                ratings.setdefault(entry["after"], entry)
    return dict(sorted(ratings.items()))


def paragraphs_digest(paragraphs: list[str]) -> str:
    return hashlib.sha1("\n\n".join(paragraphs).encode("utf-8")).hexdigest()[:12]


def ratings_path(book_dir: Path, chapter: int) -> Path:
    return book_dir / "breaks" / f"ch{chapter:02d}.json"


def save_ratings(
    book_dir: Path, chapter: int, paragraphs: list[str], model: str, ratings: dict[int, dict]
) -> Path:
    path = ratings_path(book_dir, chapter)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "chapter": chapter,
        "paragraphs": len(paragraphs),
        "paragraphs_digest": paragraphs_digest(paragraphs),
        "model": model,
        "prompt_digest": hashlib.sha256(SEGMENTER_SYSTEM.encode()).hexdigest()[:12],
        "rated": datetime.now(UTC).isoformat(timespec="seconds"),
        "breaks": list(ratings.values()),
    }
    write_whole(path, json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    return path


def has_ratings(book_dir: Path, chapter: int, paragraphs: list[str]) -> bool:
    path = ratings_path(book_dir, chapter)
    if not path.is_file():
        return False
    stored = json.loads(path.read_text(encoding="utf-8"))
    return stored["paragraphs_digest"] == paragraphs_digest(paragraphs)


def break_strengths(book_dir: Path, chapter: int, paragraphs: list[str]) -> list[int]:
    """strengths[i] rates the break before paragraph i (0-based), for i in 1..n-1; entries 0
    and n (the chapter's start and end) and unrated breaks are 0."""
    if not has_ratings(book_dir, chapter, paragraphs):
        raise Refusal(
            f"chapter {chapter} has no break ratings for its current text; "
            f"run `leveler rewrite breaks {book_dir.name} --chapter {chapter}` first"
        )
    stored = json.loads(ratings_path(book_dir, chapter).read_text(encoding="utf-8"))
    strengths = [0] * (len(paragraphs) + 1)
    for entry in stored["breaks"]:
        strengths[entry["after"]] = entry["strength"]
    return strengths
