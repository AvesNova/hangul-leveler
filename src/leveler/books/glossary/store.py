"""Run storage and the active run.

    <glossary dir>/<run id>/run.json     settings, code commit, prices, outcome
    <glossary dir>/<run id>/steps.jsonl  one record per step, append-only: every request and
                                         reply whole, what was accepted and dropped
    <glossary dir>/<run id>/ambiguity.jsonl  one record per batch of the ambiguity pass, append-only
    <glossary dir>/<run id>/words.jsonl  one record per piece of the words pass, append-only
    <glossary dir>/<run id>/terms.json   the running list after the last recorded step
    <glossary dir>/<run id>/report.txt   the run report
    <glossary dir>/active                the run id the reader and intake report use (one line)

The glossary directory is `glossary/` next to the book file. The list in `terms.json` is a
convenience: `RunStore.replay` rebuilds it from the records, which are the source of truth.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

from leveler.books.glossary.terms import Proposal, TermList

# run.json settings that must match for a run to be resumed
IDENTITY_KEYS = ("book_sha256", "model", "settings", "prompt_version", "system_prompt_sha256")


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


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
    def words_path(self) -> Path:
        return self.directory / "words.jsonl"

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
        self._write(self.run_path, json.dumps(run, ensure_ascii=False, indent=1))

    def update_run(self, **fields) -> None:
        self.write_run({**self.run(), **fields})

    def records(self) -> list[dict]:
        if not self.steps_path.exists():
            return []
        lines = self.steps_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def append(self, record: dict) -> None:
        with self.steps_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict]:
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    @staticmethod
    def _append_jsonl(path: Path, record: dict) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def word_records(self) -> list[dict]:
        """The words pass's records (one per piece), in the order they were written."""
        return self._read_jsonl(self.words_path)

    def append_word_record(self, record: dict) -> None:
        self._append_jsonl(self.words_path, record)

    def ambiguity_records(self) -> list[dict]:
        """The ambiguity pass's records (one per batch), in the order they were written."""
        return self._read_jsonl(self.ambiguity_path)

    def append_ambiguity_record(self, record: dict) -> None:
        self._append_jsonl(self.ambiguity_path, record)

    def replay(self) -> TermList:
        """The running list rebuilt from the accepted items of every record, in step order."""
        terms = TermList()
        for record in self.records():
            terms.fold(
                [Proposal.from_json(item) for item in record["accepted"]],
                record["step"],
                record["chapter"],
            )
        return terms

    def write_terms(self, terms: TermList) -> None:
        self._write(self.terms_path, json.dumps(terms.to_json(), ensure_ascii=False, indent=1))

    def terms(self) -> TermList:
        return TermList.from_json(json.loads(self.terms_path.read_text(encoding="utf-8")))

    @staticmethod
    def _write(path: Path, text: str) -> None:
        """Whole file or nothing: a reader never sees a half-written file."""
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(path)


def identity_differences(stored: dict, current: dict) -> list[str]:
    """The identity keys whose values differ between two run.json contents."""
    return [key for key in IDENTITY_KEYS if stored.get(key) != current.get(key)]


def set_active(directory: Path, run_id: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "active").write_text(run_id + "\n", encoding="utf-8")


def active_run(directory: Path) -> str | None:
    path = directory / "active"
    return path.read_text(encoding="utf-8").strip() or None if path.is_file() else None


def active_terms(book_path: Path) -> TermList | None:
    """The running list of the book's active run (whole run so far), or None without one."""
    directory = glossary_dir(book_path)
    run_id = active_run(directory)
    store = RunStore(directory / run_id) if run_id else None
    return store.terms() if store and store.terms_path.is_file() else None


def run_stamp(book_path: Path) -> tuple[int | None, ...]:
    """Modification times of everything the book's glossary view is made of (the book, the
    active pointer, the active run's terms, ambiguity and words records): changes when the view
    may change."""
    directory = glossary_dir(book_path)
    run_id = active_run(directory)
    paths = [book_path, directory / "active"]
    if run_id:
        store = RunStore(directory / run_id)
        paths += [store.terms_path, store.ambiguity_path, store.words_path]
    stamps = []
    for path in paths:
        try:
            stamps.append(path.stat().st_mtime_ns)
        except FileNotFoundError:
            stamps.append(None)
    return tuple(stamps)


def book_term_set(book_path: Path, unmatched: Callable[[str], Iterable[str]]) -> frozenset[str]:
    """The terms the reader and the intake report treat as names: those of the active run
    (`TermList.term_set`: of a title, the words `unmatched` finds)."""
    terms = active_terms(book_path)
    return terms.term_set(unmatched) if terms else frozenset()
