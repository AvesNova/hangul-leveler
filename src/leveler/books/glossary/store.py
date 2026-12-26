"""Run storage and the active run.

    <glossary dir>/<run id>/run.json     the text and step size (the run's identity), the settings
                                         it was started with, code commit, prices, outcome
    <glossary dir>/<run id>/steps.jsonl  one record per step, append-only: every request and
                                         reply whole, what was accepted and dropped
    <glossary dir>/<run id>/recall.jsonl  one record per batch of the recall check, append-only
    <glossary dir>/<run id>/ambiguity.jsonl  one record per batch of the ambiguity pass, append-only
    <glossary dir>/<run id>/calls.jsonl  every paid call of the run's passes as soon as its reply
                                         is in hand, before its step or batch is recorded
                                         (rewrite/paid.py; with prompts/ and batches.jsonl)
    <glossary dir>/<run id>/terms.json   the running list after the last recorded step
    <glossary dir>/<run id>/report.txt   the run report
    <glossary dir>/active                the run the reader and the rewriter use and the last
                                         chapter they may use it for (`ActiveList`, one JSON line)
    <glossary dir>/replacements.jsonl    one line per change of the run `active` names
                                         (`record_replacement`), append-only: which list each
                                         section of the book was prepared with

The glossary directory is `glossary/` next to the book file. The list in `terms.json` is a
convenience: `RunStore.replay` rebuilds it from the records, which are the source of truth.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from leveler.books.glossary.terms import Proposal, TermList
from leveler.stored import append_jsonl, read_jsonl, write_whole
from leveler.text.names import normalise

# the settings a later pass over a run must keep to continue its records
IDENTITY_KEYS = ("book_sha256", "model", "settings", "prompt_version", "system_prompt_sha256")


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def book_text_sha256(book_path: Path) -> str:
    """The hash a run stores of the book text it read (`book_sha256`): the file's text,
    normalised."""
    return sha256_text(normalise(book_path.read_text(encoding="utf-8")))


def now() -> str:
    """UTC, as the logs are."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def code_version() -> dict:
    """The commit of the code that runs, and whether tracked files differ from it."""
    root = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {
        "commit": git("rev-parse", "HEAD") or None,
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def glossary_dir(book_path: Path) -> Path:
    return book_path.parent / "glossary"


def new_run_id(model: str, directory: Path) -> str:
    """Time-ordered and readable (20261209-031244-deepseek-v4.1-flash), not yet used in
    `directory`."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    slug = "".join(c if c.isalnum() or c in ".-" else "-" for c in model.split("/")[-1])
    run_id = f"{stamp}-{slug.strip('-')}"
    suffix = 1
    while (directory / run_id).exists():
        suffix += 1
        run_id = f"{stamp}-{slug.strip('-')}-{suffix}"
    return run_id


class RunStore:
    """One run's directory."""

    def __init__(self, directory: Path):
        self.directory = directory

    @property
    def run_id(self) -> str:
        return self.directory.name

    @property
    def run_path(self) -> Path:
        return self.directory / "run.json"

    @property
    def steps_path(self) -> Path:
        return self.directory / "steps.jsonl"

    @property
    def ambiguity_path(self) -> Path:
        return self.directory / "ambiguity.jsonl"

    @property
    def recall_path(self) -> Path:
        return self.directory / "recall.jsonl"

    @property
    def terms_path(self) -> Path:
        return self.directory / "terms.json"

    @property
    def report_path(self) -> Path:
        return self.directory / "report.txt"

    def exists(self) -> bool:
        return self.run_path.is_file()

    def create(self, run: dict) -> None:
        if self.exists():
            raise FileExistsError(f"{self.directory} already holds a run")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.write_run(run)

    def run(self) -> dict:
        return json.loads(self.run_path.read_text(encoding="utf-8"))

    def write_run(self, run: dict) -> None:
        write_whole(self.run_path, json.dumps(run, ensure_ascii=False, indent=1) + "\n")

    def update_run(self, **fields) -> None:
        self.write_run({**self.run(), **fields})

    def records(self) -> list[dict]:
        return read_jsonl(self.steps_path)

    def append(self, record: dict) -> None:
        append_jsonl(self.steps_path, record)

    def ambiguity_records(self) -> list[dict]:
        """The ambiguity pass's records (one per batch), in the order they were written."""
        return read_jsonl(self.ambiguity_path)

    def append_ambiguity_record(self, record: dict) -> None:
        append_jsonl(self.ambiguity_path, record)

    def recall_records(self) -> list[dict]:
        """The recall check's records (one per batch asked), in the order they were written."""
        return read_jsonl(self.recall_path)

    def append_recall_record(self, record: dict) -> None:
        append_jsonl(self.recall_path, record)

    def replay(self) -> TermList:
        """The running list rebuilt from the accepted items of every step record, in step order,
        then of every recall record, each item at the step and chapter of its own."""
        terms = TermList()
        for record in self.records():
            terms.fold(
                [Proposal.from_json(item) for item in record["accepted"]],
                record["step"],
                record["chapter"],
            )
        for record in self.recall_records():
            for item in record["accepted"]:
                terms.fold([Proposal.from_json(item["proposal"])], item["step"], item["chapter"])
        return terms

    def write_terms(self, terms: TermList) -> None:
        write_whole(
            self.terms_path, json.dumps(terms.to_json(), ensure_ascii=False, indent=1) + "\n"
        )

    def terms(self) -> TermList:
        return TermList.from_json(json.loads(self.terms_path.read_text(encoding="utf-8")))


def recall_verdicts(store: RunStore) -> dict[str, str]:
    """Form -> verdict (name, invented, word or form) of every form the recall check judged;
    a later successful record of a form wins."""
    return {
        verdict["form"]: verdict["is"]
        for record in store.recall_records()
        if record["status"] == "ok"
        for verdict in record["verdicts"]
    }


def identity_differences(stored: dict, current: dict) -> list[str]:
    """The identity keys whose values differ between two run.json contents."""
    return [key for key in IDENTITY_KEYS if stored.get(key) != current.get(key)]


def run_identity_differences(stored: dict, current: dict) -> list[str]:
    """What differs between two run.json contents in a term list run's identity: the book text
    and the step size. Those two fix which passage each step number names, so the records of a
    run stay comparable; the model, its settings and the prompt may change from step to step
    (each record names its own)."""
    differences = []
    if stored["book_sha256"] != current["book_sha256"]:
        differences.append("book text")
    if stored["settings"]["step_characters"] != current["settings"]["step_characters"]:
        differences.append("step size")
    return differences


@dataclass(frozen=True)
class ActiveList:
    """The run a book's readers use, and how far: chapters 0 to `through_chapter` (0-based, as
    in the reader's URL). A list is made and accepted a chapter at a time, so it may reach only
    part of the book; nothing may read a later chapter with it."""

    run_id: str
    through_chapter: int


def set_active(directory: Path, run_id: str, through_chapter: int) -> None:
    """Make run `run_id` the book's active list for chapters 0 to `through_chapter`."""
    if through_chapter < 0:
        raise ValueError(f"a list cannot be active through chapter {through_chapter}")
    directory.mkdir(parents=True, exist_ok=True)
    pointer = {"run": run_id, "through_chapter": through_chapter}
    write_whole(directory / "active", json.dumps(pointer, ensure_ascii=False) + "\n")


def active_list(directory: Path) -> ActiveList | None:
    """The book's active list (`ActiveList`), or None when it has none. A file that is not the
    pointer `set_active` writes raises."""
    path = directory / "active"
    if not path.is_file():
        return None
    try:
        pointer = json.loads(path.read_text(encoding="utf-8"))
        return ActiveList(str(pointer["run"]), int(pointer["through_chapter"]))
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(
            f"{path} does not name a run and the chapter it is accepted through: {error!r}"
        ) from None


def active_run(directory: Path) -> str | None:
    """The id of the book's active run, or None."""
    active = active_list(directory)
    return active.run_id if active else None


def of_present_text(store: RunStore, book_path: Path) -> bool:
    """Whether run `store` was made from the book's present text."""
    return store.run()["book_sha256"] == book_text_sha256(book_path)


def list_of_another_text(book_path: Path, directory: Path | None = None) -> str | None:
    """Why the book's active list may not be used for new work: it was made from another text
    of the book (the text was cleaned or imported again since). None when the book has no
    active list or its list is of the present text. What was prepared with the old list stays
    as it is (a section once ready is frozen); only new work waits for the list to be replaced
    (`listing.list_book_terms`). `directory`: the book's glossary directory, by default the one
    next to it."""
    directory = directory or glossary_dir(book_path)
    active = active_list(directory)
    if active is None or of_present_text(RunStore(directory / active.run_id), book_path):
        return None
    return (
        f"the active term list {active.run_id} was made from another text of the book; "
        "nothing that reads the list is started until it is replaced by a list of the present "
        "text"
    )


REPLACEMENTS_FILE = "replacements.jsonl"


def record_replacement(
    directory: Path, old_run: str | None, new_run: str, first_section: int | None, reason: str
) -> None:
    """Append to the book's replacements log that the active list changed from `old_run`
    (None: the book had none) to `new_run`. `first_section`: the first section of the reader's
    book (0-based) prepared with the new list, the number published until now (None: a book
    with no reader's book). Every section before it was prepared with an earlier list; a
    replacement never reaches back into them."""
    append_jsonl(
        directory / REPLACEMENTS_FILE,
        {
            "time": now(),
            "old_run": old_run,
            "new_run": new_run,
            "first_section": first_section,
            "reason": reason,
        },
    )


def replacements(directory: Path) -> list[dict]:
    """The book's replacements log, oldest first (`record_replacement`)."""
    return read_jsonl(directory / REPLACEMENTS_FILE)


def run_stamp(book_path: Path) -> tuple[int | None, ...]:
    """Modification times of everything the book's glossary view is made of (the book, the
    active pointer, the active run's terms and ambiguity records): changes when the view may
    change."""
    directory = glossary_dir(book_path)
    run_id = active_run(directory)
    paths = [book_path, directory / "active"]
    if run_id:
        store = RunStore(directory / run_id)
        paths += [store.terms_path, store.ambiguity_path]
    stamps = []
    for path in paths:
        try:
            stamps.append(path.stat().st_mtime_ns)
        except FileNotFoundError:
            stamps.append(None)
    return tuple(stamps)
