"""Run storage (docs/glossary.md section 8):

    <glossary dir>/<run id>/run.json      every setting, code commit, hashes, prices, outcome
    <glossary dir>/<run id>/steps.jsonl   one record per step, append-only; its passes
                                          (names, words) under "passes"
    <glossary dir>/<run id>/report.txt    the run report
    <glossary dir>/active                 the run id the app uses (one line)

The glossary directory is `glossary/` next to the book file unless given.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

# run.json keys that must be identical for a run to be resumed or a record to be reused
IDENTITY_KEYS = (
    "task",
    "settings",
    "book",
    "code",
    "dictionaries",
    "kiwi",
    "prompt",
    "initial_glossary",
)


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(value: object) -> str:
    """Hash of a value's canonical JSON (sorted keys)."""
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))


def now() -> str:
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


def default_glossary_dir(book_path: Path) -> Path:
    return book_path.parent / "glossary"


def new_run_id(model: str) -> str:
    """Time-ordered and readable: 20261209-031244-deepseek-v4.1-flash."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    slug = "".join(c if c.isalnum() or c in ".-" else "-" for c in model.split("/")[-1])
    return f"{stamp}-{slug.strip('-')}"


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
        text = json.dumps(run, ensure_ascii=False, indent=1)
        self.run_path.write_text(text + "\n", encoding="utf-8")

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


def record_passes(record: dict) -> dict[str, dict]:
    """A step record's passes by task name. A record from before passes (one task, its fields
    at the top) is read as that single pass."""
    return record.get("passes") or {record.get("task", "names"): record}


def identity_differences(stored: dict, current: dict) -> list[str]:
    """The identity keys whose values differ between two run.json contents."""
    return [key for key in IDENTITY_KEYS if stored.get(key) != current.get(key)]


def set_active(glossary_dir: Path, run_id: str) -> None:
    glossary_dir.mkdir(parents=True, exist_ok=True)
    (glossary_dir / "active").write_text(run_id + "\n", encoding="utf-8")


def active_run(glossary_dir: Path) -> str | None:
    path = glossary_dir / "active"
    return path.read_text(encoding="utf-8").strip() or None if path.is_file() else None
