"""What became of preparation work that did not end in its artefact, per book in
`<private repo>/rewrites/<source book>/outcomes.jsonl` (append-only).

A line says what became of a part of one piece (a section, or a source chapter for the parts of
a chapter), and why:

    time        UTC
    book        the source book's slug
    part        preparation/parts.py
    section     the section id (parts of a section), or
    chapter     the source chapter's index (parts of a chapter)
    outcome     "failed", or "made_without_model" (a record made by the code alone because the
                model's could not be had: its cost limit was reached or the call failed for good)
    reason      the error, in a line

Only what the stored artefacts cannot show is written here: a part whose artefact exists is
done whatever this file says (states.py), so a line can never make a finished part look failed,
and nothing needs to be cleared when a later try succeeds.
"""

from __future__ import annotations

from pathlib import Path

from leveler.preparation.ledger import now
from leveler.stored import append_jsonl, read_jsonl

OUTCOMES_FILE = "outcomes.jsonl"
FAILED = "failed"
MADE_WITHOUT_MODEL = "made_without_model"
REASON_CHARACTERS = 500  # the most of an error's text kept


def outcomes_path(private_repo: Path, source_book: str) -> Path:
    """Where the outcomes of `source_book`'s preparation are kept."""
    return private_repo / "rewrites" / source_book / OUTCOMES_FILE


def note_outcome(
    private_repo: Path,
    source_book: str,
    part: str,
    outcome: str,
    reason: str,
    section: str | None = None,
    chapter: int | None = None,
) -> None:
    """Append what became of `part` for `section` (or source `chapter`), with `reason`."""
    if (section is None) == (chapter is None):
        raise ValueError("an outcome is of one section or one chapter")
    if outcome not in (FAILED, MADE_WITHOUT_MODEL):
        raise ValueError(f"unknown outcome {outcome!r}")
    path = outcomes_path(private_repo, source_book)
    path.parent.mkdir(parents=True, exist_ok=True)
    piece = {"section": section} if section is not None else {"chapter": chapter}
    line = {"time": now(), "book": source_book, "part": part, **piece, "outcome": outcome}
    append_jsonl(path, {**line, "reason": " ".join(reason.split())[:REASON_CHARACTERS]})


def note_failure(
    private_repo: Path,
    source_book: str,
    part: str,
    reason: str,
    section: str | None = None,
    chapter: int | None = None,
) -> None:
    """Append that `part` failed for `section` (or source `chapter`), with `reason`."""
    note_outcome(private_repo, source_book, part, FAILED, reason, section, chapter)


def last_outcomes(
    private_repo: Path, source_book: str, outcome: str
) -> dict[tuple[str, str | int], dict]:
    """(part, section id or chapter index) -> the latest line of that piece with `outcome`."""
    latest: dict[tuple[str, str | int], dict] = {}
    for line in read_jsonl(outcomes_path(private_repo, source_book)):
        if line["outcome"] == outcome:
            piece = line["section"] if "section" in line else line["chapter"]
            latest[line["part"], piece] = line
    return latest


def last_failures(private_repo: Path, source_book: str) -> dict[tuple[str, str | int], dict]:
    """(part, section id or chapter index) -> the latest failure line of that piece."""
    return last_outcomes(private_repo, source_book, FAILED)
