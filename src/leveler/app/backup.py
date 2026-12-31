"""Save the private data repository to GitHub: the learner logs first, then the books.

Two commits, because the two kinds must not depend on each other:

  learner logs   the configured logs. Small, irreplaceable. Committed to the branch, then pushed.
  books          everything changed or new under `books/` and `rewrites/`, whole folders, so that
                 a new kind of file is saved without anyone listing it. Large, and GitHub may
                 refuse them (a file over 100 MB, say).

Nothing under the book folders can keep the logs from GitHub:

- The logs are saved before the books are looked at.
- The books' commit is pushed first and joins the branch only once the remote has it. A refused
  commit is never on the branch, so no later commit of the logs sits on top of it. While it is
  pushed, `PENDING` names it, so that a process stopped in between finds out later whether the
  remote took it.
- If the logs cannot go with the branch (the remote refuses it for a file somebody committed by
  hand, no branch is checked out, git cannot commit), they go to the branch `RESCUE_BRANCH` of
  the remote, on top of what the remote already has.
- Every git command has a time limit.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path, PurePosixPath

from leveler.app import backup_words as words
from leveler.app.git_saving import GitError, Repository, Upstream
from leveler.preparation.ledger import IN_FLIGHT_DIR
from leveler.rewrite.step_settings import SETTINGS_FILE as STEP_SETTINGS_FILE
from leveler.study.settings import SETTINGS_FILE
from leveler.study.state import LOG_FILE

LEARNER_LOGS = "learner logs"
BOOKS = "books"
BOOK_FOLDERS = ("books", "rewrites")

# GitHub refuses a file over 100 MB, and with it the whole push.
LARGEST_FILE_BYTES = 90 * words.MEGABYTE
WARNING_BYTES = 50 * words.MEGABYTE

LOG_PUSH_SECONDS = 180.0
# New logs wait for a books save under way: this long for a push that hangs, and a minute or so for
# the fetches and local commands around it.
BOOKS_PUSH_SECONDS = 240.0

RESCUE_BRANCH = "learner-logs"
PENDING = "refs/leveler/books-pending"  # a books commit whose push has no known outcome yet

# how a commit names what is new in a log: its label and what a line is
LABELS = {"events.jsonl": ("Reading", "events"), LOG_FILE: ("Study", "lines")}

logger = logging.getLogger(__name__)


@dataclass
class BackupReport:
    """What one backup did. `problems` say what was not saved as it should be and `warnings`
    what soon may not be, in sentences for the learner; `last_saved` gives, for each kind, when
    the last commit of it that is on GitHub was made (ISO 8601; None: not known)."""

    done: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    last_saved: dict[str, str | None] = field(
        default_factory=lambda: {LEARNER_LOGS: None, BOOKS: None}
    )


def back_up(
    private_repo: Path, log_paths: Sequence[Path], today: date | None = None
) -> BackupReport:
    """Commit and push the logs (files, or folders of files) that lie in the private checkout,
    then the book folders. Never raises for a git failure: the report says what went wrong, and
    the next backup tries again."""
    report = BackupReport()
    if not (private_repo / ".git").exists():
        report.problems.append(words.not_a_repository(private_repo))
        return report
    repository = Repository(private_repo.resolve())
    day = (today or date.today()).isoformat()
    logs = _names_inside(repository.root, log_paths)
    branch_pushed = False
    try:
        _settle_pending(repository)
    except Exception:  # it is tried again before the books are saved, and reported there
        logger.exception("the outcome of an earlier push is still not known")
    try:
        branch_pushed = _save_logs(repository, logs, day, report)
    except Exception as error:
        logger.exception("saving the learner logs failed")
        report.problems.append(words.logs_not_saved(error))
    try:
        if branch_pushed:
            _save_books(repository, day, report)
        else:
            report.problems.append(words.BOOKS_WAIT)
    except Exception as error:
        logger.exception("saving the books failed")
        report.problems.append(words.books_not_saved(error))
    try:
        report.last_saved = _last_saved(repository, logs)
        repository.git("gc", "--auto", "--quiet", check=False)  # as `git commit` would
    except GitError:
        logger.exception("looking up the last saves failed")
    return report


def _names_inside(root: Path, paths: Sequence[Path]) -> list[str]:
    """The paths relative to `root`, without those outside it."""
    resolved = [path.resolve() for path in paths]
    return [str(path.relative_to(root)) for path in resolved if path.is_relative_to(root)]


# --- the learner logs --------------------------------------------------------


def _save_logs(repository: Repository, logs: list[str], day: str, report: BackupReport) -> bool:
    """Commit the logs and push the branch; whether the remote has the branch now. Whatever goes
    wrong on that way, the logs then go to `RESCUE_BRANCH`."""
    present = [name for name in logs if (repository.root / name).exists()]
    names = _within_size(repository.root, present, report)
    try:
        upstream = repository.upstream()  # first: no commit where no branch would keep it
        _commit_logs(repository, names, day, report)
        _refresh_index(repository, logs)
        return _push_branch(repository, upstream, report)
    except Exception as error:
        logger.exception("the learner logs could not be saved with the branch")
        _push_logs_alone(repository, names, day)
        report.problems.append(words.logs_saved_apart(RESCUE_BRANCH, error))
        return False


def _push_branch(repository: Repository, upstream: Upstream, report: BackupReport) -> bool:
    head = repository.head()
    if repository.commit_of(upstream.tracking) == head:
        return True
    try:
        repository.push(head, upstream, LOG_PUSH_SECONDS)
    except GitError:
        _fetch_if_possible(repository, upstream)
        tracking = repository.commit_of(upstream.tracking)
        if tracking is None or not repository.contains(tracking, head):
            raise  # else it had arrived after all
    report.done.append("pushed")
    return True


def _fetch_if_possible(repository: Repository, upstream: Upstream) -> None:
    try:
        repository.fetch(upstream.remote)
    except GitError as error:
        logger.warning("what the remote has is not known: %s", error)


def _refresh_index(repository: Repository, areas: Sequence[str]) -> None:
    try:
        repository.refresh_index(areas)
    except GitError as error:  # another git command is at work; the next backup does it
        logger.info("git's index stays behind for now: %s", error)


def _log_files(repository: Repository, index: Path, names: list[str]) -> list[str]:
    """The logs among `names`, and what is changed or new in the folders among them."""
    folders = [name for name in names if (repository.root / name).is_dir()]
    found = repository.unsaved(index, folders) if folders else []
    return [n for n in names if n not in folders] + [n for n in found if not _is_passing(n)]


def _is_passing(name: str) -> bool:
    """Whether a file exists only for moments: half-written, or the note of a paid call under
    way (`rewrites/<book>/in_flight/`)."""
    parts = PurePosixPath(name).parts
    return name.endswith(".tmp") or (parts[0] == "rewrites" and parts[2:3] == (IN_FLIGHT_DIR,))


def _within_size(root: Path, names: list[str], report: BackupReport) -> list[str]:
    """The logs GitHub takes; the others are reported, so that one does not stop the rest."""
    kept = []
    for name in names:
        size = (root / name).stat().st_size
        if size > LARGEST_FILE_BYTES:
            report.problems.append(words.left_out(name, size, LARGEST_FILE_BYTES))
            continue
        if size > WARNING_BYTES:
            report.warnings.append(words.large(name, size, LARGEST_FILE_BYTES))
        kept.append(name)
    return kept


def _commit_logs(repository: Repository, names: list[str], day: str, report: BackupReport) -> None:
    """Commit what is new in the logs `names` to the branch."""
    for _ in range(3):  # somebody may commit at the same moment
        head = repository.head()
        with repository.index_at(head) as index:
            repository.stage(index, _log_files(repository, index, names))
            changed = repository.changed(index, head)
            if not changed:
                report.done.append("learner logs unchanged")
                return
            subject = f"{_log_changes(repository, head, names, changed)} ({day})"
            commit = repository.commit_tree(repository.write_tree(index), [head], subject)
        if repository.move_head(commit, head):
            report.done.append(f"committed '{subject}'")
            return
    raise GitError("the branch kept moving while the logs were committed")


def _log_changes(repository: Repository, head: str, names: list[str], changed: list[str]) -> str:
    """What is new in each changed log, in a few words."""
    changes = []
    for name in names:
        path = repository.root / name
        if path.is_dir():
            files = sum(file.startswith(f"{name}/") for file in changed)
            if files:
                changes.append(f"{path.name.replace('_', ' ').capitalize()}: {files} files")
        elif name not in changed:
            continue
        elif path.name == SETTINGS_FILE:
            changes.append("Study settings changed")
        elif path.name == STEP_SETTINGS_FILE:
            changes.append("Step settings changed")
        else:
            committed = repository.git("show", f"{head}:{name}", check=False)
            before = committed.stdout if committed.returncode == 0 else ""
            new = _records(path.read_text(encoding="utf-8")) - _records(before)
            label, noun = LABELS.get(path.name, ("Observations", "answers"))
            changes.append(f"{label}: {new} new {noun}")
    return ", ".join(changes)


def _records(text: str) -> int:
    return sum(1 for line in text.split("\n") if line.strip())


def _push_logs_alone(repository: Repository, names: list[str], day: str) -> None:
    """Push the logs `names` to `RESCUE_BRANCH`, on top of commits the remote already has. The
    branch checked out and the files on disk stay as they are."""
    upstream = repository.any_upstream()
    _fetch_if_possible(repository, upstream)  # an earlier push may have arrived unnoticed
    rescue = upstream.other_branch(RESCUE_BRANCH)
    base = repository.commit_of(rescue.tracking) or repository.commit_of(upstream.tracking)
    if base is None:
        raise GitError(f"nothing is known of {upstream.ref} on {upstream.remote}")
    with repository.index_at(base) as index:
        repository.stage(index, _log_files(repository, index, names))
        if not repository.changed(index, base):
            return
        tree = repository.write_tree(index)
    commit = repository.commit_tree(tree, [base], f"Learner logs, saved apart ({day})")
    repository.push(commit, rescue, LOG_PUSH_SECONDS)


# --- the books ---------------------------------------------------------------


def _save_books(repository: Repository, day: str, report: BackupReport) -> None:
    """Commit and push what is changed or new in the book folders (see the module's note)."""
    _settle_pending(repository)
    head = repository.head()
    with repository.index_at(head) as index:
        repository.stage(index, _books_to_save(repository, index, report))
        changed = repository.changed(index, head)
        tree = repository.write_tree(index)
    if changed:
        subject = f"Books and rewrites: {len(changed)} files ({day})"
        commit = repository.commit_tree(tree, [head], subject)
        repository.set_reference(PENDING, commit)
        repository.push(commit, repository.upstream(), BOOKS_PUSH_SECONDS)
        _join(repository, commit)
        repository.delete_reference(PENDING)
        report.done.append(f"committed and pushed '{subject}'")
    else:
        report.done.append("books unchanged")
    _refresh_index(repository, BOOK_FOLDERS)


def _books_to_save(repository: Repository, index: Path, report: BackupReport) -> list[str]:
    """The files of the book folders that are changed, new or deleted, without those that cannot
    be saved, which are reported. Every file is looked at, not only the changed ones, so that a
    size warning stays for as long as the file does."""
    unsaved = set(repository.unsaved(index, BOOK_FOLDERS))
    to_save = []
    for name in repository.listed(index, BOOK_FOLDERS, "--cached", "--others"):
        if _is_passing(name):
            continue
        if name.endswith("/"):  # git would record it without its files
            report.problems.append(words.repository_inside(name))
            continue
        path = repository.root / name
        size = path.stat().st_size if path.is_file() and not path.is_symlink() else 0
        if name in unsaved and size > LARGEST_FILE_BYTES:
            report.problems.append(words.left_out(name, size, LARGEST_FILE_BYTES))
            continue
        if size > WARNING_BYTES:
            report.warnings.append(words.large(name, size, LARGEST_FILE_BYTES))
        if name not in unsaved:
            continue
        if size and not os.access(path, os.R_OK):
            report.problems.append(words.unreadable(name))
            continue
        to_save.append(name)
    return to_save


def _settle_pending(repository: Repository) -> None:
    """Find out what became of a books commit whose push ended without a clear answer (a lost
    connection, a stopped process, a refusal): the branch takes it in if the remote has it, and
    it is forgotten if not (its files are on disk and are committed anew)."""
    pending = repository.commit_of(PENDING)
    if pending is None:
        return
    if not repository.contains("HEAD", pending):
        upstream = repository.upstream()
        repository.fetch(upstream.remote)
        if repository.contains(upstream.tracking, pending):
            _join(repository, pending)
    repository.delete_reference(PENDING)


def _join(repository: Repository, commit: str) -> None:
    """Take `commit`, which the remote has, into the branch. When the branch moved meanwhile, a
    merge joins the two; it keeps the branch's own files, as the files on disk are the truth and
    the next backup commits whatever of them the branch lacks."""
    for _ in range(5):
        head = repository.head()
        if repository.contains(head, commit):
            return
        joined = commit
        if not repository.contains(commit, head):
            tree = repository.git("rev-parse", f"{head}^{{tree}}").stdout.strip()
            message = "Join the saved books with what was committed meanwhile"
            joined = repository.commit_tree(tree, [head, commit], message)
        if repository.move_head(joined, head):
            return
    raise GitError("the branch kept moving while the saved books were joined to it")


# --- when each kind was last saved -------------------------------------------


def _last_saved(repository: Repository, logs: list[str]) -> dict[str, str | None]:
    upstream = repository.any_upstream()
    rescue = upstream.other_branch(RESCUE_BRANCH)
    log_times = [
        time
        for branch in (upstream, rescue)
        if logs and repository.commit_of(branch.tracking)
        if (time := repository.last_commit_time(branch.tracking, logs))
    ]
    return {
        LEARNER_LOGS: max(log_times, key=datetime.fromisoformat, default=None),
        BOOKS: repository.last_commit_time(upstream.tracking, BOOK_FOLDERS),
    }
