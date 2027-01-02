"""What the preparation has spent, from the ledgers and the possibly paid failures (calls of
experiments not counted): per piece of a part and in all for a book (`spending`), and for the
reader in a window of time over all their books (`reader_spending`). The ceilings are compared
with these (states.py, decide.py).

The pieces a ledger line is counted for: a section id (questions, retelling, ambiguity, record),
a source chapter (breaks, chapter quiz), or for the term list the step of its run
(`<run id>/step-N`): the list is extended a step at a time, and a step that stopped is asked again
in the same run, so its tries add up whichever chapter the reader is at. A term list's recall
calls count for the book only, and a possibly paid failure of the list counts for the step it
failed in (its `step`).

What a piece's work may spend (`Spending.room`) is its ceiling less its possibly paid charges
only: its ledger lines have stored replies, which the work replays at their recorded cost
(rewrite/roles.py), so a run started again spends and decides as the run it continues would
have; the ledger's total is never counted on top of the replays. The term list's work is one
command (`books glossary run --through-chapter`): the room of the step it goes on with is its
one `--max-cost`, for every step it extends the list by and its recall check together, so a
long extension can stop at that ceiling before its chapter (its piece then stops, by its
ceiling).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from leveler.preparation.ledger import ledger_path, read_ledger
from leveler.preparation.outcomes import FAILED, piece_of, read_outcomes
from leveler.preparation.parts import (
    AMBIGUITY,
    BREAKS,
    CHAPTER_QUIZ,
    EXPERIMENT,
    QUESTIONS,
    RECORD,
    RETELLING,
    TERM_LIST,
)
from leveler.rewrite.chapter_quiz import chapter_of_label
from leveler.rewrite.meanings import GRAMMAR, WORDS
from leveler.rewrite.paid import CALLS_DIRECTORY

_RECORD_LABEL = re.compile(rf".*/(\d+)/({WORDS}|{GRAMMAR})$")
_BREAKS_LABEL = re.compile(r".*/(\d+)/breaks$")
_STEP_LABEL = re.compile(r"step-\d+$")


def ledger_piece(line: dict, section_ids: list[str]) -> str | int | None:
    """The piece a ledger line was paid for (see the module docstring), or None (counted for
    the book only)."""
    part, label = line["part"], line["label"]
    if part in (RETELLING, QUESTIONS, AMBIGUITY):
        return label.split("/")[0]
    if part == CHAPTER_QUIZ:
        return chapter_of_label(label)
    if part in (RECORD, BREAKS):
        match = (_RECORD_LABEL if part == RECORD else _BREAKS_LABEL).match(label)
        if match is None:
            raise ValueError(f"a {part} call of unknown label {label!r} in the ledger")
        number = int(match.group(1))
        if part == BREAKS:
            return number
        return section_ids[number] if number < len(section_ids) else None
    if part == TERM_LIST and _STEP_LABEL.match(label):
        return term_step_key(_run_of(line["log"]), int(label.split("-")[1]))
    return None


def _run_of(log: str) -> str:
    """The id of the term list run whose directory holds the raw log `log`: a call log
    (`<run id>/calls/step-N.jsonl`), or `<run id>/steps.jsonl` in the lines seeded from the runs
    made before the ledger."""
    directory = Path(log).parent
    return (directory.parent if directory.name == CALLS_DIRECTORY else directory).name


def term_step_key(run_id: str, step: int) -> str:
    """The piece of a term list's step `step` of run `run_id`."""
    return f"{run_id}/step-{step}"


@dataclass
class Spending:
    by_piece: Counter = field(default_factory=Counter)  # (part, piece) -> US dollars
    charges: Counter = field(default_factory=Counter)  # the same, possibly paid failures only
    total: float = 0.0
    # the piece of the term list's next step (None: a new run, nothing spent on it): every
    # chapter not listed yet is counted as that step, the one the list goes on with
    term_step: str | None = None

    def of(self, part: str, piece: str | int) -> float:
        """What `piece` of `part` has spent: its ledger lines and its possibly paid failures."""
        return self._in(self.by_piece, part, piece)

    def room(self, part: str, piece: str | int, ceiling: float) -> float:
        """What the work of `piece` may spend under `ceiling` (see the module docstring)."""
        return max(ceiling - self._in(self.charges, part, piece), 0.0)

    def term_step_passed(self, piece: str | None) -> bool:
        """Whether the term list's step `piece` (`term_step_key`) is done: the list goes on
        with a later step of the same run."""
        if piece is None or self.term_step is None:
            return False
        (run_id, step), (present_run, present) = (
            key.rsplit("/step-", 1) for key in (piece, self.term_step)
        )
        return run_id == present_run and int(step) < int(present)

    def _in(self, counter: Counter, part: str, piece: str | int) -> float:
        if part == TERM_LIST:
            return counter[part, self.term_step] if self.term_step else 0.0
        return counter[part, piece]


def _paid_lines(private_repo: Path, book: str):
    """(part, ledger line or failure line, time, US dollars) of every paid thing of `book`."""
    for line in read_ledger(ledger_path(private_repo, book)):
        if line["part"] != EXPERIMENT:
            yield line["part"], line, line["started"], line["cost_usd"]
    for line in read_outcomes(private_repo, book):
        if line["outcome"] == FAILED and "charged_usd" in line:
            yield line["part"], line, line["time"], line["charged_usd"]


def spending(
    private_repo: Path, book: str, section_ids: list[str], term_step: str | None = None
) -> Spending:
    """What `book` has spent: its ledger, and the possibly paid failures counted at their
    charge. `section_ids`: the published sections, in order (a record's label names its
    number); `term_step`: the piece of the term list's next step (`next_term_step`)."""
    result = Spending(term_step=term_step)
    for part, line, _, usd in _paid_lines(private_repo, book):
        charge = "label" not in line  # a possibly paid failure, of the piece it was noted for
        if not charge:
            piece = ledger_piece(line, section_ids)
        else:
            piece = line["step"] if part == TERM_LIST else piece_of(line)
        if piece is not None:
            result.by_piece[part, piece] += usd
            if charge:
                result.charges[part, piece] += usd
        result.total += usd
    return result


def next_term_step(source_path: Path) -> str | None:
    """The piece of the step the book's term list goes on with: the first step without a
    successful record in the run the list is continued in, or None when a new run is to be
    started (`listing.run_in_progress`, with the preparation's step size)."""
    from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS
    from leveler.books.glossary.listing import run_in_progress
    from leveler.books.glossary.store import RunStore, glossary_dir

    run_id = run_in_progress(source_path, DEFAULT_STEP_CHARACTERS)
    if run_id is None:
        return None
    store = RunStore(glossary_dir(source_path) / run_id)
    done = {record["step"] for record in store.records() if record["status"] == "ok"}
    step = 1
    while step in done:
        step += 1
    return term_step_key(run_id, step)


@dataclass(frozen=True)
class ReaderSpending:
    """What the reader's preparation paid in the window before `moment`, over all books."""

    moment: datetime
    window: timedelta
    paid: list[tuple[datetime, float]]  # (when, US dollars), oldest first

    @property
    def total(self) -> float:
        return sum(usd for _, usd in self.paid)

    def room_at(self, ceiling: float, needed: float) -> datetime:
        """When the window will have room for `needed` more under `ceiling`: now, or when
        enough of what was paid in it has left it."""
        total = self.total
        if total + needed <= ceiling:
            return self.moment
        for when, usd in self.paid:
            total -= usd
            if total + needed <= ceiling:
                return when + self.window
        return self.moment + self.window  # `needed` alone passes the ceiling: a window on


def reader_spending(private_repo: Path, moment: datetime, window: timedelta) -> ReaderSpending:
    """What was paid in the `window` before `moment` for every book of the private repository
    (one reader: all their books together)."""
    since = moment - window
    paid = []
    for directory in sorted((private_repo / "rewrites").glob("*/")):
        for _, _, when, usd in _paid_lines(private_repo, directory.name):
            time = datetime.fromisoformat(when.replace("Z", "+00:00"))
            if since < time <= moment:
                paid.append((time, usd))
    return ReaderSpending(moment, window, sorted(paid))
