"""What became of preparation work that did not end in its artefact, per book in
`<private repo>/rewrites/<source book>/outcomes.jsonl` (append-only).

A line of a piece (a section, or a source chapter for the parts of a chapter):

    time        UTC
    book        the source book's slug
    part        preparation/parts.py
    section     the section id (parts of a section), or
    chapter     the source chapter's index (parts of a chapter)
    outcome     "failed", "made_without_model" (a record made by the code alone because the
                model's could not be had: its cost limit was reached or the call failed for good),
                "incomplete" (the artefact was made and is used, with something missing: the
                reason says what), or "nothing_to_ask" (an ambiguity pass found no ambiguous
                term of the active list in the section, so it has no answers to store;
                `source_run`: that list)
    kind        of a failure (preparation/retry.py): free, possibly_paid, permanent or ceiling
    reason      the error, in a line
    charged_usd of a possibly paid failure: what it is counted as having cost (no reply came,
                so the ledger has no line of it)
    provider    of a free failure: the provider whose network or server failed
    code        of a failure: the commit of the code that failed (a permanent failure stops the
                piece until the code changes or the owner asks; a change of the step
                settings alone does not start it again)

A line of the book: "network_down" (the provider's requests fail; `provider`) when the waiting
for the network begins, "network_back" (`provider`, `tries`: the probes it took) when it ends,
and "cleared" (`leveler prepare retry`: the owner asks to try again what stopped, and has seen
what is incomplete).

Only what the stored artefacts cannot show is written here: a part whose artefact exists is
done whatever this file says (states.py), so a line can never make a finished part look failed,
and nothing needs to be cleared when a later try succeeds.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from leveler.preparation.ledger import now
from leveler.stored import append_jsonl, read_jsonl

OUTCOMES_FILE = "outcomes.jsonl"
FAILED = "failed"
MADE_WITHOUT_MODEL = "made_without_model"
INCOMPLETE = "incomplete"
NETWORK_DOWN = "network_down"
NETWORK_BACK = "network_back"
CLEARED = "cleared"
NOTHING_TO_ASK = "nothing_to_ask"
PIECE_OUTCOMES = (FAILED, MADE_WITHOUT_MODEL, INCOMPLETE, NOTHING_TO_ASK)
BOOK_OUTCOMES = (NETWORK_DOWN, NETWORK_BACK, CLEARED)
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
    **fields,
) -> None:
    """Append what became of `part` for `section` (or source `chapter`), with `reason` and the
    outcome's own `fields` (kind, charged_usd, provider, code)."""
    if (section is None) == (chapter is None):
        raise ValueError("an outcome is of one section or one chapter")
    if outcome not in PIECE_OUTCOMES:
        raise ValueError(f"unknown outcome {outcome!r}")
    path = outcomes_path(private_repo, source_book)
    path.parent.mkdir(parents=True, exist_ok=True)
    piece = {"section": section} if section is not None else {"chapter": chapter}
    line = {"time": now(), "book": source_book, "part": part, **piece, "outcome": outcome}
    reason = " ".join(reason.split())[:REASON_CHARACTERS]
    append_jsonl(path, {**line, **fields, "reason": reason})


def note_book(
    private_repo: Path, source_book: str, outcome: str, moment: datetime | None = None, **fields
) -> None:
    """Append a line of the whole book (`BOOK_OUTCOMES`), at `moment` (default: now)."""
    if outcome not in BOOK_OUTCOMES:
        raise ValueError(f"unknown outcome {outcome!r}")
    path = outcomes_path(private_repo, source_book)
    path.parent.mkdir(parents=True, exist_ok=True)
    time = now() if moment is None else moment.isoformat(timespec="seconds")
    append_jsonl(path, {"time": time, "book": source_book, "outcome": outcome, **fields})


def piece_of(line: dict) -> str | int:
    return line["section"] if "section" in line else line["chapter"]


def read_outcomes(private_repo: Path, source_book: str) -> list[dict]:
    """Every line, in the order written."""
    return read_jsonl(outcomes_path(private_repo, source_book))


def note_failure(
    private_repo: Path,
    source_book: str,
    part: str,
    kind: str,
    reason: str,
    section: str | None = None,
    chapter: int | None = None,
    **fields,
) -> None:
    """Append that `part` failed for `section` (or source `chapter`): its `kind`, `reason`, and
    the commit of the code that failed."""
    from leveler.books.glossary.store import code_version

    commit = code_version()["commit"]
    note_outcome(
        private_repo, source_book, part, FAILED, reason, section, chapter,
        kind=kind, code=commit, **fields,
    )  # fmt: skip
