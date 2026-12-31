"""What the home page says when a backup did not go as it should: what happened and what to do,
in plain words. git's own text is in the server log only."""

from __future__ import annotations

from leveler.app.git_saving import Failure, GitError

SERVER_LOG = "the server log (`journalctl --user -u hangul-leveler`)"
MEGABYTE = 1_000_000

REASONS = {
    Failure.REMOTE_AHEAD: "GitHub has commits this laptop does not; run `git pull` in "
    "data/external.",
    Failure.TOO_LARGE: f"GitHub refused a file as too large; {SERVER_LOG} names it. Make it "
    "smaller, or take it out of the folder and of the commits not pushed yet.",
    Failure.REFUSED: f"GitHub refused the upload; its reason is in {SERVER_LOG}.",
    Failure.TIMED_OUT: "It took too long and was stopped. The next check tries again; if this "
    "message stays, commit and push data/external by hand.",
    Failure.UNREACHABLE: "GitHub could not be reached. Every check tries again; if the network "
    "works, see whether `git fetch` works in data/external.",
    Failure.DETACHED: "data/external is not on a branch: a rebase or a checkout there is "
    "unfinished. `git status` there says what to finish; then run `git checkout main`. Answers "
    "given meanwhile are saved on the GitHub branch `learner-logs`; compare it with main before "
    "going on, because finishing or aborting the rebase can take them off this laptop.",
    Failure.NO_UPSTREAM: "The branch checked out in data/external is not linked to GitHub; run "
    "`git checkout main` there.",
    Failure.LOCKED: "A lock file in data/external blocks git. If this message stays and no git "
    f"command is running there, delete the lock file that {SERVER_LOG} names.",
    Failure.OTHER: f"Something unexpected went wrong; {SERVER_LOG} says what.",
}


def reason(error: Exception) -> str:
    """Why something was not saved and what to do about it."""
    return REASONS[error.failure if isinstance(error, GitError) else Failure.OTHER]


def logs_saved_apart(branch: str, error: Exception) -> str:
    return (
        f"The learner logs are saved on GitHub, but on its branch '{branch}' instead of the "
        f"usual one. {reason(error)}"
    )


def logs_not_saved(error: Exception) -> str:
    return f"The learner logs are on this laptop only, not on GitHub. {reason(error)}"


def books_not_saved(error: Exception) -> str:
    return f"New books and rewrites are on this laptop only, not on GitHub. {reason(error)}"


BOOKS_WAIT = (
    "New books and rewrites are on this laptop only: they wait until the learner logs can be "
    "saved the usual way."
)


def not_a_repository(directory: object) -> str:
    return (
        f"Nothing is saved: {directory} is not a git repository. Check out the private data "
        f"repository there (README, Install)."
    )


def left_out(name: str, size: int, limit: int) -> str:
    return (
        f"{name} was not saved: it is {size / MEGABYTE:.0f} MB, and GitHub refuses files over "
        f"100 MB (the limit here is {limit // MEGABYTE} MB). Make it smaller or split it."
    )


def large(name: str, size: int, limit: int) -> str:
    return (
        f"{name} is {size / MEGABYTE:.0f} MB. Over {limit // MEGABYTE} MB it will no longer be "
        f"saved."
    )


def unreadable(name: str) -> str:
    return f"{name} was not saved: the server may not read it. Check the file's permissions."


def repository_inside(name: str) -> str:
    return (
        f"{name} was not saved: it is a git repository of its own. Move it out of the book "
        f"folders, or delete its .git folder."
    )
