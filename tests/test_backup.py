"""The backup of the private repository (app/backup.py), on temporary git repositories: a bare
repository stands for GitHub, and a hook in it refuses what GitHub would."""

import json
import os
import subprocess
import time
from datetime import date
from pathlib import Path

import pytest

from leveler.app import backup as backup_module
from leveler.app.backup import (
    BOOKS,
    LEARNER_LOGS,
    PENDING,
    RESCUE_BRANCH,
    BackupReport,
    back_up,
)
from leveler.app.backup_words import REASONS
from leveler.app.git_saving import Failure, GitError, Repository, failure_of
from private_repo import current_format_repo

DAY = date(2026, 12, 2)

# Refuses a push that brings a file of more than LIMIT bytes, on whichever branch, as GitHub does.
SIZE_HOOK = """#!/bin/sh
while read old new ref; do
  for object in $(git rev-list --objects "$new" --not --all | cut -d' ' -f1); do
    if [ "$(git cat-file -t "$object")" = blob ] && [ "$(git cat-file -s "$object")" -gt LIMIT ]
    then echo "error: GH001: Large files detected." >&2; exit 1; fi
  done
done
"""


def git(directory, *arguments) -> str:
    return subprocess.run(
        ["git", "-C", str(directory), *arguments], check=True, capture_output=True, text=True
    ).stdout.strip()


class Private:
    """A private repository with one log and one book file, both pushed to a bare remote."""

    def __init__(self, directory: Path):
        self.remote, self.root = directory / "remote.git", directory / "private"
        git(directory, "init", "--bare", "-b", "main", str(self.remote))
        current_format_repo(self.root)
        git(self.root, "init", "-b", "main")
        git(self.root, "config", "user.name", "test")
        git(self.root, "config", "user.email", "test@example.com")
        git(self.root, "remote", "add", "origin", str(self.remote))
        self.log = self.root / "learner" / "observations.jsonl"
        self.write("learner/observations.jsonl", '{"id": 0}\n')
        self.write("books/story/book.md", "# one\n")
        git(self.root, "add", ".")
        git(self.root, "commit", "-m", "first")
        git(self.root, "push", "-u", "origin", "main")
        self.answers = 0

    def write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def answer(self) -> None:
        """One more line in the learner's log."""
        self.answers += 1
        with self.log.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"id": self.answers}) + "\n")

    def save(self) -> BackupReport:
        return back_up(self.root, (self.log,), DAY)

    def refuse_files_over(self, size: int) -> None:
        self.hook("pre-receive", SIZE_HOOK.replace("LIMIT", str(size)))

    def hook(self, name: str, script: str) -> Path:
        hook = self.remote / "hooks" / name
        hook.write_text(script, encoding="utf-8")
        hook.chmod(0o755)
        return hook

    def saved(self, name: str, branch: str = "main") -> str | None:
        """The content of a file as the remote has it; None when it does not."""
        shown = subprocess.run(["git", "-C", str(self.remote), "show", f"{branch}:{name}"],
                               capture_output=True, text=True, check=False)  # fmt: skip
        return shown.stdout if shown.returncode == 0 else None

    def log_is_saved(self, branch: str = "main") -> bool:
        return self.saved("learner/observations.jsonl", branch) == self.log.read_text()

    def subjects(self) -> list[str]:
        return git(self.remote, "log", "--format=%s", "main").splitlines()

    def status(self) -> str:
        return git(self.root, "status", "--porcelain", "--untracked-files=all")


@pytest.fixture
def private(tmp_path) -> Private:
    return Private(tmp_path)


@pytest.fixture
def small_limits(monkeypatch):
    """Files of 2,000 bytes are too large, of 1,000 give a warning."""
    monkeypatch.setattr(backup_module, "LARGEST_FILE_BYTES", 2000)
    monkeypatch.setattr(backup_module, "WARNING_BYTES", 1000)


# --- what is saved -----------------------------------------------------------


def test_logs_and_books_are_saved_in_two_commits_the_logs_first(private):
    private.answer(), private.answer()
    private.write("books/story/book.md", "# one\n\n# two\n")
    private.write("rewrites/story/reading/any-new-kind.file", "new\n")
    report = private.save()
    assert report.problems == [] and report.warnings == []
    assert private.subjects() == [
        "Books and rewrites: 2 files (2026-12-02)",
        "Observations: 2 new answers (2026-12-02)",
        "first",
    ]
    assert private.log_is_saved()
    assert private.saved("rewrites/story/reading/any-new-kind.file") == "new\n"
    assert private.status() == "" and git(private.root, "rev-parse", "HEAD") == git(
        private.remote, "rev-parse", "main"
    )
    assert all(report.last_saved[kind] for kind in (LEARNER_LOGS, BOOKS))


def test_a_backup_without_changes_commits_nothing_and_asks_the_network_nothing(private):
    private.answer()
    private.save()
    private.remote.rename(private.remote.with_name("gone.git"))
    report = private.save()
    assert report.problems == [] and "unchanged" in report.done[0]


def test_a_change_of_the_same_length_in_the_second_of_the_last_commit_is_saved(private):
    """git compares file times in whole seconds, and reads a file that may have changed in the
    second its index was written. A backup in a later second must still see such a change."""
    time.sleep(1 - time.time() % 1)  # a second starts, long enough for the commit and the change
    private.write("books/story/book.md", "# two\n")
    git(private.root, "commit", "--quiet", "-m", "by hand", "books")
    private.write("books/story/book.md", "# six\n")
    time.sleep(1 - time.time() % 1)
    assert private.save().problems == []
    assert private.saved("books/story/book.md") == "# six\n"


def test_deleted_and_oddly_named_book_files_are_saved_as_they_are(private):
    odd = "books/story/제 1장 [초안] :(x)*.md"
    private.write(odd, "초안\n")
    (private.root / "books/story/book.md").unlink()
    assert private.save().problems == []
    assert private.saved(odd) == "초안\n" and private.saved("books/story/book.md") is None
    assert private.status() == ""


def test_ignored_and_passing_files_are_never_saved(private):
    private.write(".gitignore", "books/*/book.epub\n")
    for name in ("books/story/book.epub", "books/story/.book.md.tmp",
                 "rewrites/story/in_flight/a.json"):  # fmt: skip
        private.write(name, "x")
    private.write("rewrites/story/ledger.jsonl", "{}\n")
    assert private.save().problems == []
    assert git(private.remote, "ls-tree", "-r", "--name-only", "main").splitlines() == [
        "FORMAT_VERSION",
        "books/story/book.md",
        "learner/observations.jsonl",
        "rewrites/story/ledger.jsonl",
    ]


def test_what_somebody_else_staged_or_changed_elsewhere_is_left_alone(private):
    private.write("notes.txt", "mine")
    git(private.root, "add", "notes.txt")
    private.write("FORMAT_VERSION", "changed")
    private.answer()
    private.write("books/story/book.md", "# two\n")
    assert private.save().problems == []
    assert private.saved("notes.txt") is None
    assert sorted(private.status().splitlines()) == ["A  notes.txt", "M FORMAT_VERSION"]


def test_a_folder_of_quiz_plans_is_saved_with_the_logs(private):
    plans = private.write("learner/quiz_session_plans/s1.json", "{}").parent
    private.write("learner/quiz_session_plans/.s2.json.tmp", "{")
    report = back_up(private.root, (private.log, plans), DAY)
    assert report.problems == []
    assert private.subjects()[0] == "Quiz session plans: 1 files (2026-12-02)"
    assert private.saved("learner/quiz_session_plans/.s2.json.tmp") is None


def test_a_directory_that_is_no_git_repository_is_reported(tmp_path):
    log = tmp_path / "observations.jsonl"
    log.write_text("{}\n", encoding="utf-8")
    (problem,) = back_up(tmp_path, (log,)).problems
    assert "not a git repository" in problem


# --- nothing among the books keeps the logs from the remote --------------------


def test_a_refused_push_of_the_books_never_holds_back_the_logs_now_or_later(private):
    private.refuse_files_over(500)
    before = private.saved("books/story/book.md")
    private.write("books/story/book.md", "x" * 600)
    for _ in range(3):
        private.answer()
        report = private.save()
        assert private.log_is_saved()
        (problem,) = report.problems
        assert "books and rewrites" in problem and "refused a file as too large" in problem
        assert private.saved("books/story/book.md") == before
        # the refused commit is not on the branch, so nothing is ever built on it
        assert git(private.root, "rev-parse", "HEAD") == git(private.remote, "rev-parse", "main")
    private.write("books/story/book.md", "small again\n")
    assert private.save().problems == []
    assert private.saved("books/story/book.md") == "small again\n" and private.status() == ""


def test_a_too_large_file_is_left_out_and_the_rest_is_saved(private, small_limits):
    private.refuse_files_over(2000)
    private.write("books/story/huge.bin", "x" * 2001)
    private.write("books/story/large.bin", "x" * 1500)
    private.write("books/story/book.md", "# two\n")
    for _ in range(2):  # reported for as long as it is so, not only once
        private.answer()
        report = private.save()
        assert private.log_is_saved()
        (problem,), (warning,) = report.problems, report.warnings
        assert "books/story/huge.bin was not saved" in problem
        assert "books/story/large.bin is" in warning
        assert private.saved("books/story/huge.bin") is None
        assert private.saved("books/story/large.bin") and private.saved("books/story/book.md") == (
            "# two\n"
        )


def test_a_saved_file_that_grows_too_large_stays_as_it_was(private, small_limits):
    private.write("books/story/book.md", "x" * 3000)
    private.write("books/story/other.md", "new\n")
    (problem,) = private.save().problems
    assert "book.md" in problem and private.saved("books/story/book.md") == "# one\n"
    assert private.saved("books/story/other.md") == "new\n"


def test_a_too_large_log_does_not_hold_back_the_other_logs(private, small_limits):
    events = private.write("reader/events.jsonl", "{}\n" * 1000)
    private.answer()
    report = back_up(private.root, (events, private.log), DAY)
    assert private.log_is_saved() and private.saved("reader/events.jsonl") is None
    assert "reader/events.jsonl was not saved" in report.problems[0]


def test_a_large_file_somebody_committed_by_hand_does_not_hold_back_the_logs(private):
    private.refuse_files_over(500)
    private.write("books/story/huge.bin", "x" * 600)
    git(private.root, "add", "books")
    git(private.root, "commit", "-m", "by hand")
    for _ in range(3):
        private.answer()
        report = private.save()
        assert private.log_is_saved(RESCUE_BRANCH) and not private.log_is_saved()
        logs, books = report.problems
        assert RESCUE_BRANCH in logs and "refused a file as too large" in logs and "wait" in books
    assert private.saved("books/story/huge.bin", RESCUE_BRANCH) is None

    # the file is taken out of the commit: everything goes the ordinary way again
    git(private.root, "reset", "-q", "--soft", "origin/main")
    git(private.root, "reset", "-q")
    (private.root / "books/story/huge.bin").unlink()
    assert private.save().problems == [] and private.log_is_saved()
    # and a second time, when the other branch exists already and an earlier push to it was not
    # noted here
    git(private.root, "update-ref", "refs/remotes/origin/learner-logs", "origin/learner-logs~1")
    private.write("books/story/huge.bin", "x" * 700)
    git(private.root, "add", "books")
    git(private.root, "commit", "-m", "by hand again")
    private.answer()
    private.save()
    assert private.log_is_saved(RESCUE_BRANCH)


def test_commits_pushed_from_elsewhere_do_not_hold_back_the_logs(private, tmp_path):
    other = tmp_path / "other"
    git(tmp_path, "clone", "-q", str(private.remote), str(other))
    git(other, "-c", "user.name=o", "-c", "user.email=o@example.com", "commit", "-q",
        "--allow-empty", "-m", "elsewhere")  # fmt: skip
    git(other, "push", "-q")
    for _ in range(2):
        private.answer()
        logs, _ = private.save().problems
        assert "GitHub has commits this laptop does not; run `git pull` in data/external" in logs
        assert private.log_is_saved(RESCUE_BRANCH)


def answers_on_disk(private) -> list[int]:
    return [json.loads(line)["id"] for line in private.log.read_text().splitlines()]


def test_on_a_detached_head_the_logs_reach_the_remote_and_stay_on_disk(private):
    private.answer()
    private.save()
    git(private.root, "commit", "-q", "--allow-empty", "-m", "by hand")
    git(private.root, "checkout", "-q", "--detach", "HEAD~1")
    detached = git(private.root, "rev-parse", "HEAD")
    for _ in range(2):
        private.answer()
        logs, books = private.save().problems
        assert "not on a branch" in logs and "git checkout main" in logs and "wait" in books
        assert private.log_is_saved(RESCUE_BRANCH)
    assert git(private.root, "rev-parse", "HEAD") == detached  # nothing only a lost commit holds
    git(private.root, "checkout", "-q", "main")
    assert answers_on_disk(private) == [0, 1, 2, 3]
    assert private.save().problems == [] and private.log_is_saved()


def test_a_rebase_stopped_on_a_conflict_and_given_up_loses_no_log_line(private):
    git(private.root, "checkout", "-q", "-b", "side")
    private.write("books/story/book.md", "# side\n")
    git(private.root, "commit", "-qam", "side")
    git(private.root, "checkout", "-q", "main")
    private.write("books/story/book.md", "# main\n")
    git(private.root, "commit", "-qam", "main")
    stopped = subprocess.run(["git", "-C", str(private.root), "rebase", "side"],
                             capture_output=True, check=False)  # fmt: skip
    assert stopped.returncode != 0
    private.answer()
    assert "not on a branch" in private.save().problems[0]
    assert private.log_is_saved(RESCUE_BRANCH) and answers_on_disk(private) == [0, 1]
    # git's own --abort resets the files to the branch, whoever changed them: the lines it takes
    # off the disk are on the remote
    before = private.log.read_text()
    git(private.root, "rebase", "--abort")
    assert private.saved("learner/observations.jsonl", RESCUE_BRANCH) == before


def test_a_branch_without_an_upstream_saves_the_logs_with_the_remote_of_another(private):
    git(private.root, "checkout", "-q", "-b", "work")
    for _ in range(2):
        private.answer()
        logs, _ = private.save().problems
        assert "not linked to GitHub" in logs and private.log_is_saved(RESCUE_BRANCH)
    git(private.root, "checkout", "-q", "main")
    assert answers_on_disk(private) == [0, 1, 2]
    assert private.save().problems == [] and private.log_is_saved()


def test_a_leftover_lock_on_the_branch_does_not_hold_back_the_logs(private, caplog):
    lock = private.root / ".git" / "refs" / "heads" / "main.lock"
    lock.touch()
    for _ in range(2):
        private.answer()
        logs, _ = private.save().problems
        assert "lock file" in logs and private.log_is_saved(RESCUE_BRANCH)
    assert str(lock) in caplog.text  # the page sends the reader to the server log for it
    lock.unlink()
    assert private.save().problems == [] and private.log_is_saved()
    assert answers_on_disk(private) == [0, 1, 2]


def test_logs_are_saved_while_another_git_command_holds_the_index(private):
    lock = private.root / ".git" / "index.lock"
    lock.touch()
    private.answer()
    private.write("books/story/book.md", "# two\n")
    assert private.save().problems == [] and private.log_is_saved()
    lock.unlink()
    assert private.save().problems == [] and private.status() == ""


def test_a_repository_among_the_books_and_an_unreadable_file_are_reported(private):
    git(private.root, "init", "-q", "books/tool")  # without a commit git cannot even add it
    unreadable = private.write("books/story/locked.md", "x")
    unreadable.chmod(0)
    private.write("books/story/book.md", "# two\n")
    private.answer()
    problems = private.save().problems
    assert private.log_is_saved() and private.saved("books/story/book.md") == "# two\n"
    assert any(
        "books/tool/ was not saved: it is a git repository" in problem for problem in problems
    )
    if os.getuid() != 0:  # root reads every file
        assert any(
            "locked.md was not saved: the server may not read it" in problem for problem in problems
        )


def test_an_unforeseen_error_among_the_books_comes_after_the_logs(private, monkeypatch):
    def broken(*arguments):
        raise RuntimeError("unforeseen")

    monkeypatch.setattr(backup_module, "_books_to_save", broken)
    private.answer()
    (problem,) = private.save().problems
    assert "the server log" in problem and "unforeseen" not in problem and private.log_is_saved()


def test_a_push_that_hangs_is_stopped_and_the_logs_go_on(private, monkeypatch):
    monkeypatch.setattr(backup_module, "BOOKS_PUSH_SECONDS", 1.0)
    # hangs when a push brings a book file, with a child process that keeps the output open
    private.hook("pre-receive", """#!/bin/sh
read old new ref
git diff --name-only "$old" "$new" | grep -q ^books/ && sleep 60
exit 0
""")  # fmt: skip
    private.write("books/story/book.md", "# two\n")
    for _ in range(2):
        private.answer()
        (problem,) = private.save().problems
        assert "took too long" in problem and private.log_is_saved()


# --- pushes with an unclear end ------------------------------------------------


def interrupted_after_push(private, monkeypatch) -> None:
    """The process ends right after the remote took the books, before the branch took them."""

    def stopped(*arguments):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(backup_module, "_join", stopped)
        private.save()
    # as if git too had been stopped before noting that the push arrived
    git(private.root, "update-ref", "refs/remotes/origin/main", "HEAD")


def test_books_that_arrived_before_the_process_was_stopped_are_taken_in(private, monkeypatch):
    private.write("books/story/book.md", "# two\n")
    interrupted_after_push(private, monkeypatch)
    assert private.saved("books/story/book.md") == "# two\n"
    private.answer()
    assert private.save().problems == []
    assert private.log_is_saved() and private.status() == ""
    assert Repository(private.root).commit_of(PENDING) is None


def test_they_are_taken_in_beside_commits_made_meanwhile(private, monkeypatch):
    private.write("books/story/book.md", "# two\n")
    private.write("books/story/new.md", "new\n")
    interrupted_after_push(private, monkeypatch)
    private.write("notes.txt", "note")
    private.write("books/story/book.md", "# three\n")
    git(private.root, "add", "notes.txt", "books/story/book.md")
    git(private.root, "commit", "-m", "by hand")
    private.answer()
    assert private.save().problems == []
    assert private.log_is_saved() and private.saved("notes.txt") == "note"
    assert private.saved("books/story/book.md") == "# three\n"
    assert private.saved("books/story/new.md") == "new\n" and private.status() == ""


def test_a_commit_made_during_the_push_is_kept(private, monkeypatch):
    push = Repository.push

    def push_and_commit(self, commit, to, seconds):
        push(self, commit, to, seconds)
        monkeypatch.setattr(Repository, "push", push)
        private.write("notes.txt", "note")
        git(private.root, "add", "notes.txt")
        git(private.root, "commit", "-m", "by hand", "--", "notes.txt")

    private.write("books/story/book.md", "# two\n")
    monkeypatch.setattr(Repository, "push", push_and_commit)
    private.save()
    private.answer()
    assert private.save().problems == []
    assert private.log_is_saved() and private.saved("notes.txt") == "note"
    assert private.saved("books/story/book.md") == "# two\n" and private.status() == ""


def test_without_a_network_everything_is_saved_once_it_is_back(private):
    away = private.remote.with_name("away.git")
    private.remote.rename(away)
    private.answer()
    private.write("books/story/book.md", "# two\n")
    logs, books = private.save().problems
    assert "learner logs are on this laptop only" in logs and "could not be reached" in logs
    assert "books" in books
    away.rename(private.remote)
    report = private.save()
    assert report.problems == [] and private.log_is_saved()
    assert private.saved("books/story/book.md") == "# two\n"
    assert git(private.remote, "branch", "--format=%(refname:short)") == "main"


def test_without_any_branch_linked_to_a_remote_the_logs_are_reported_unsaved(private):
    git(private.root, "branch", "--unset-upstream")
    private.answer()
    logs, _ = private.save().problems
    assert "on this laptop only" in logs and "not linked to GitHub" in logs


@pytest.mark.parametrize(
    ("errors", "failure"),
    [
        ("remote: error: GH001: Large files detected.\n ! [remote rejected] main -> main "
         "(pre-receive hook declined)", Failure.TOO_LARGE),
        ("remote: error: File a.bin is 120.00 MB; this exceeds GitHub's file size limit of "
         "100.00 MB", Failure.TOO_LARGE),
        (" ! [rejected]  main -> main (fetch first)\nhint: Updates", Failure.REMOTE_AHEAD),
        (" ! [rejected]  main -> main (non-fast-forward)", Failure.REMOTE_AHEAD),
        (" ! [remote rejected] main -> main (protected branch hook declined)", Failure.REFUSED),
        ("ssh: Could not resolve hostname github.com: Temporary failure in name resolution\n"
         "fatal: Could not read from remote repository.", Failure.UNREACHABLE),
        ("fatal: Unable to create '/x/.git/index.lock': File exists.", Failure.LOCKED),
        ("fatal: bad object", Failure.OTHER),
    ],
)  # fmt: skip
def test_what_git_and_github_say_is_told_apart(errors, failure):
    assert failure_of(errors) == failure


def test_there_are_plain_words_for_every_kind_of_failure():
    assert set(REASONS) == set(Failure)


def test_a_failing_git_command_raises_with_its_message(private):
    with pytest.raises(GitError, match="rev-parse failed"):
        Repository(private.root).git("rev-parse", "--verify", "nothing")


def test_a_file_that_became_a_folder_and_a_folder_that_became_a_file(private):
    private.write("books/story/notes/a.md", "a")
    private.write("rewrites/story", "a file")
    private.save()
    (private.root / "books/story/notes/a.md").unlink()
    (private.root / "books/story/notes").rmdir()
    private.write("books/story/notes", "now a file")
    (private.root / "rewrites/story").unlink()
    private.write("rewrites/story/ledger.jsonl", "{}\n")
    assert private.save().problems == [] and private.status() == ""
    assert private.saved("books/story/notes") == "now a file"
    assert private.saved("rewrites/story/ledger.jsonl") == "{}\n"
