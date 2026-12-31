"""The git commands behind the backup (backup.py), arranged so that nothing another process does
in the checkout is disturbed and nothing that cannot be pushed is left on the branch.

A commit is built beside the checkout: in a copy of git's index, from the branch's last commit
and the named files as they are on disk. What somebody else has staged stays out of it, and a
lock another git command holds on the index does not stop it. The caller decides when the branch
moves to the commit, which for a risky commit is after the remote has taken it.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

LOCAL_SECONDS = 300.0  # a local command that takes longer is stuck
FETCH_SECONDS = 60.0
STOPPING_SECONDS = 5.0


class Failure(Enum):
    """What a failed git command can be told apart by."""

    REMOTE_AHEAD = "the remote has commits the branch lacks"
    TOO_LARGE = "the remote refused a file for its size"
    REFUSED = "the remote refused the push for another reason"
    TIMED_OUT = "the command took too long"
    UNREACHABLE = "the remote could not be reached"
    DETACHED = "no branch is checked out"
    NO_UPSTREAM = "the branch has no upstream"
    LOCKED = "a lock file is in the way"
    OTHER = "anything else"


class GitError(Exception):
    """A git command failed or took too long; `failure` is the kind, the message git's own."""

    def __init__(self, message: str, failure: Failure = Failure.OTHER) -> None:
        super().__init__(message)
        self.failure = failure


# How git and GitHub word each kind (in English: commands run with LC_ALL=C). The first that
# matches counts: a refusal for size also says "remote rejected".
_WORDINGS = (
    (Failure.TOO_LARGE, re.compile(r"GH001|file size limit|Large files detected")),
    (Failure.REMOTE_AHEAD, re.compile(r"\(fetch first\)|\(non-fast-forward\)")),
    (Failure.REFUSED, re.compile(r"\[remote rejected\]|\[rejected\]")),
    (Failure.LOCKED, re.compile(r"\.lock': File exists")),
    (
        Failure.UNREACHABLE,
        re.compile(
            r"Could not resolve host|Connection (refused|reset|timed out|closed)|No route to host"
            r"|Network is unreachable|unable to access|Could not read from remote repository"
            r"|does not appear to be a git repository|remote end hung up"
        ),
    ),
)


def failure_of(errors: str) -> Failure:
    """The kind of failure git's error text tells of."""
    return next((kind for kind, words in _WORDINGS if words.search(errors)), Failure.OTHER)


@dataclass(frozen=True)
class Upstream:
    """Where a branch is pushed: `ref` on `remote`, last seen there as `tracking`."""

    remote: str
    ref: str
    tracking: str

    def other_branch(self, name: str) -> Upstream:
        """Branch `name` of the same remote (its tracking name is git's default one)."""
        return Upstream(self.remote, f"refs/heads/{name}", f"refs/remotes/{self.remote}/{name}")


class Repository:
    """A git checkout with a branch that has an upstream. Paths are relative to its root."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def git(
        self,
        *arguments: str,
        check: bool = True,
        index: Path | None = None,
        names: Iterable[str] | None = None,
        seconds: float = LOCAL_SECONDS,
    ) -> subprocess.CompletedProcess[str]:
        """Run a git command. `index` replaces the checkout's index; `names` are given on its
        input, each ended by a zero byte. Paths are plain names, never patterns. Raises
        `GitError` when the command fails (unless not `check`) or runs longer than `seconds`:
        then it is stopped together with the processes it started, such as ssh."""
        command = ["git", "-C", str(self.root), *arguments]
        text = None if names is None else "".join(f"{name}\0" for name in names)
        environment = os.environ | {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_LITERAL_PATHSPECS": "1",
            "LC_ALL": "C.UTF-8",
        }
        if index is not None:
            environment["GIT_INDEX_FILE"] = str(index)
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL if text is None else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="surrogateescape",  # a file name may be any bytes
            env=environment,
            start_new_session=True,  # a group of its own, to stop as a whole
        )
        try:
            output, errors = process.communicate(text, timeout=seconds)
        except subprocess.TimeoutExpired:
            _stop_group(process)
            message = f"git {arguments[0]} took more than {seconds:.0f} seconds"
            raise GitError(message, Failure.TIMED_OUT) from None
        if check and process.returncode != 0:
            raise _error(arguments[0], errors)
        return subprocess.CompletedProcess(command, process.returncode, output, errors)

    # --- branches and commits ---------------------------------------------------------------

    def commit_of(self, revision: str) -> str | None:
        """The commit `revision` names; None when there is no such commit."""
        found = self.git("rev-parse", "--verify", "-q", f"{revision}^{{commit}}", check=False)
        return found.stdout.strip() or None

    def head(self) -> str:
        return self.git("rev-parse", "--verify", "HEAD^{commit}").stdout.strip()

    def upstream(self) -> Upstream:
        """Where the branch checked out is pushed."""
        branch = self.git("symbolic-ref", "-q", "HEAD", check=False).stdout.strip()
        if not branch:
            raise GitError("no branch is checked out", Failure.DETACHED)
        found = self._upstreams(branch)
        if not found:
            raise GitError(f"{branch} has no upstream branch", Failure.NO_UPSTREAM)
        return found[0]

    def any_upstream(self) -> Upstream:
        """The upstream of the branch checked out; without one, that of the local branch last
        committed to among those the remote is known to have."""
        try:
            return self.upstream()
        except GitError:
            for upstream in self._upstreams("refs/heads"):
                if self.commit_of(upstream.tracking):
                    return upstream
            raise

    def _upstreams(self, branches: str) -> list[Upstream]:
        found = self.git(
            "for-each-ref",
            "--sort=-committerdate",
            "--format=%(upstream:remotename)%00%(upstream:remoteref)%00%(upstream)",
            branches,
        )
        fields = [line.split("\0") for line in found.stdout.splitlines()]
        return [Upstream(*names) for names in fields if all(names)]

    def contains(self, revision: str, commit: str) -> bool:
        """Whether `commit` is `revision` or one of its ancestors."""
        found = self.git("merge-base", "--is-ancestor", commit, revision, check=False)
        if found.returncode not in (0, 1):
            raise _error("merge-base", found.stderr)
        return found.returncode == 0

    def move_head(self, new: str, old: str) -> bool:
        """Move the branch from `old` to `new`; False when it is not at `old` any more. Raises
        `GitError` when it is, and git cannot move it (a lock file is in the way, say)."""
        moved = self.git("update-ref", "HEAD", new, old, check=False)
        if moved.returncode != 0 and self.head() == old:
            raise _error("update-ref", moved.stderr)
        return moved.returncode == 0

    def set_reference(self, name: str, commit: str) -> None:
        self.git("update-ref", name, commit)

    def delete_reference(self, name: str) -> None:
        self.git("update-ref", "-d", name)

    def push(self, commit: str, to: Upstream, seconds: float) -> None:
        self.git("push", "--quiet", to.remote, f"{commit}:{to.ref}", seconds=seconds)

    def fetch(self, remote: str) -> None:
        self.git("fetch", "--quiet", remote, seconds=FETCH_SECONDS)

    def commit_tree(self, tree: str, parents: Sequence[str], message: str) -> str:
        options = [option for parent in parents for option in ("-p", parent)]
        return self.git("commit-tree", tree, *options, "-m", message).stdout.strip()

    # --- commits built beside the checkout --------------------------------------------------

    @contextmanager
    def index_at(self, commit: str) -> Iterator[Path]:
        """A temporary index holding the files of `commit`. It starts as a copy of the
        checkout's index, whose file times spare reading every unchanged file again. The copy
        keeps the index's own time: by it git knows which files may have changed in the very
        second the index was written, and reads those."""
        own = self.root / self.git("rev-parse", "--git-path", "index").stdout.strip()
        with tempfile.TemporaryDirectory(prefix="leveler-index-") as directory:
            index = Path(directory) / "index"
            if own.is_file():
                shutil.copy2(own, index)
            self.git("read-tree", "--reset", commit, index=index)
            yield index

    def listed(self, index: Path, areas: Sequence[str], *kinds: str) -> list[str]:
        """The files of `kinds` (`git ls-files` options) in `areas` that git does not ignore. A
        git repository of its own is listed as its directory, with a slash at the end."""
        found = self.git("ls-files", "-z", "--exclude-standard", *kinds, "--", *areas,
                         index=index)  # fmt: skip
        return sorted({name for name in found.stdout.split("\0") if name})

    def unsaved(self, index: Path, areas: Sequence[str]) -> list[str]:
        """The files in `areas` that are changed, new or deleted against `index`."""
        return self.listed(index, areas, "--modified", "--others")

    def stage(self, index: Path, names: Sequence[str]) -> None:
        """Bring the files `names` in `index` to what is on disk; one that is gone is removed."""
        there, gone = [], []
        for name in names:
            path = self.root / name
            kept = path.is_symlink() or path.is_file()
            (there if kept else gone).append(name)
        self.git("update-index", "--force-remove", "-z", "--stdin", index=index, names=gone)
        self.git("update-index", "--add", "--remove", "--replace", "-z", "--stdin",
                 index=index, names=there)  # fmt: skip

    def changed(self, index: Path, commit: str) -> list[str]:
        """The files that differ between `index` and `commit`."""
        found = self.git("diff", "--cached", "--no-renames", "--name-only", "-z", commit,
                         index=index)  # fmt: skip
        return [name for name in found.stdout.split("\0") if name]

    def write_tree(self, index: Path) -> str:
        return self.git("write-tree", index=index).stdout.strip()

    def refresh_index(self, areas: Sequence[str]) -> None:
        """Bring the checkout's own index to the branch's last commit in `areas`: a commit built
        beside it leaves it behind, which looks like staged changes."""
        found = self.git("diff", "--cached", "--no-renames", "--name-only", "-z", "HEAD", "--",
                         *areas)  # fmt: skip
        behind = [name for name in found.stdout.split("\0") if name]
        if behind:
            self.git("reset", "--quiet", "HEAD", "--pathspec-from-file=-",
                     "--pathspec-file-nul", names=behind)  # fmt: skip

    def last_commit_time(self, revision: str, areas: Sequence[str]) -> str | None:
        """When the last commit of `revision` that touches `areas` was made (ISO 8601)."""
        found = self.git("log", "-1", "--format=%cI", revision, "--", *areas, check=False)
        return found.stdout.strip() or None


def _stop_group(process: subprocess.Popen) -> None:
    """End a command and all it started, first by asking, so that git removes its lock files."""
    for how in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, how)
            process.communicate(timeout=STOPPING_SECONDS)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def _error(command: str, errors: str) -> GitError:
    text = errors.encode("utf-8", "replace").decode("utf-8").strip()  # file names may be any bytes
    return GitError(f"git {command} failed: {text}", failure_of(text))
