"""The model and settings of every model step, as they are set: the defaults of the code
(`roles.DEFAULT_ROLES`) with what the owner changed, kept in one small file in the private data
folder, `reader/step_settings.json`.

The file holds only what was changed, a line each:

    {
      "rewriter.model": "MODEL",
      "terms.effort": "high",
      "retelling.batching": "always"
    }

- `ROLE.SETTING`, as the commands' `--role ROLE.SETTING=VALUE`: `provider`, `model`, `effort`
  (`EFFORTS`; null: none), `thinking` (true or false) or `max_tokens` of a role of
  `roles.DEFAULT_ROLES`.
- `PART.batching` of a part of the preparation (`preparation/parts.py`): "auto" (the default: by
  how far ahead of the reader the section is, `preparation/depth.route`), "always" (Message
  Batches, at half price, also when the reader waits) or "never" (direct calls).

The expected costs and ceilings (`preparation/settings.py`) are those of the default models and do
not follow a model change: a costlier model can pass a piece's ceiling, and a record whose ceiling
is reached is made without a model.

It is read when a check, a piece of work or a command starts, so a change counts for the work
started from then on, with no restart and no new commit; work under way ends, and is judged, by
the settings it started with (`holding_step_settings`). A name or a value this module does not
know, a model with no listed price and a provider without batch calls for a part that may be
batched raise when it is read: nothing is prepared until the file is mended. A command's `--role`
changes a setting for that command only.

What a change does to work already there:

- A role that makes the questions (`prepared.PREPARATION_ROLES`): the questions prepared for
  sections not yet published are out of date, so they are made, and paid for, again.
- `quiz_writer` or `quiz_filter`: a chapter that has its quiz keeps it; only the quizzes still to be
  made are made with the new settings.
- `terms` or `recall`: an accepted active list stays and is extended with the new settings. An
  active run that failed acceptance is replaced by a new one, from the first chapter, after a
  change of `terms`; after a change of `recall` alone the same run goes on. A run that is not
  active yet was made with other settings after a change of either: a new one is started in its
  place. Whether a run is an experiment's (never made active) is judged against this file, not the
  code's defaults (`books/glossary/listing.py`).
- `phrase_translator`: phrases that have their English keep it (`app/phrase_translation.py`). It is
  of no part of the preparation: `leveler study translate-phrases` calls it, and only with a
  provider that takes batches (`anthropic`).
- A piece that stopped for a permanent failure stays stopped: `leveler prepare retry BOOK` tries
  it again with the new settings.
- What was made and published stays as it is; every record names the model that made it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path

from leveler.errors import Refusal
from leveler.preparation.parts import (
    AMBIGUITY,
    BREAKS,
    CHAPTER_QUIZ,
    PARTS,
    QUESTIONS,
    RECORD,
    RETELLING,
    TERM_LIST,
)
from leveler.preparation.settings import ALWAYS, AUTO, NEVER

from . import roles
from .chapter_quiz import QUIZ_ROLES
from .prepared import PREPARATION_ROLES
from .providers import BATCH_PROVIDERS, PROVIDERS, check_price
from .roles import DEFAULT_ROLES, LOOP_ROLES, ROLE_SETTINGS, RoleSettings

SETTINGS_FILE = "step_settings.json"  # in the folder of the reading log, by the study settings

BATCHING = "batching"
EFFORTS = ("low", "medium", "high", "xhigh", "max")  # those the Anthropic SDK allows

# The roles each part of the preparation calls (the retelling makes the questions itself when
# none were prepared).
PART_ROLES: dict[str, tuple[str, ...]] = {
    TERM_LIST: (roles.TERMS, roles.RECALL),
    BREAKS: (roles.SEGMENTER,),
    CHAPTER_QUIZ: QUIZ_ROLES,
    QUESTIONS: PREPARATION_ROLES,
    RETELLING: LOOP_ROLES,
    AMBIGUITY: (roles.AMBIGUITY,),
    RECORD: (roles.GLOSSER,),
}


@dataclass(frozen=True)
class StepSettings:
    roles: dict[str, RoleSettings] = field(default_factory=lambda: dict(DEFAULT_ROLES))
    batching: dict[str, str] = field(default_factory=lambda: dict.fromkeys(PARTS, AUTO))

    def __post_init__(self) -> None:
        for role, settings in self.roles.items():
            try:
                check_price(settings.provider, settings.model)
            except Refusal as refused:
                raise Refusal(f"{role}.model: {refused}") from None
        for part, names in PART_ROLES.items():
            for role in names:
                provider = self.roles[role].provider
                if self.batching[part] != NEVER and provider not in BATCH_PROVIDERS:
                    raise Refusal(
                        f"{role}.provider: {provider} has no batch calls; set {part}.{BATCHING} "
                        f'to "{NEVER}" with it'
                    )

    @classmethod
    def from_dict(cls, values: dict) -> StepSettings:
        """The defaults with `values` (`ROLE.SETTING` or `PART.batching` -> value) in place.
        Raises Refusal, naming it, for an unknown name or a value that cannot be."""
        chosen = dict(DEFAULT_ROLES)
        batching = dict.fromkeys(PARTS, AUTO)
        for name, value in values.items():
            owner, _, setting = name.partition(".")
            if setting == BATCHING and owner in batching:
                if value not in (AUTO, ALWAYS, NEVER):
                    raise Refusal(f"{name}: not {AUTO}, {ALWAYS} or {NEVER}: {value!r}")
                batching[owner] = value
            elif setting in ROLE_SETTINGS and owner in chosen:
                if not _can_be(setting, value):
                    raise Refusal(f"{name}: not a value it can have: {value!r}")
                chosen[owner] = replace(chosen[owner], **{setting: value})
            else:
                raise Refusal(
                    f"unknown step setting {name!r}; it is ROLE.SETTING ({', '.join(chosen)}; "
                    f"{', '.join(ROLE_SETTINGS)}) or PART.{BATCHING} ({', '.join(PARTS)})"
                )
        return cls(chosen, batching)


def _can_be(setting: str, value: object) -> bool:
    if setting == "provider":
        return value in PROVIDERS
    if setting == "thinking":
        return isinstance(value, bool)
    if setting == "max_tokens":
        return isinstance(value, int) and not isinstance(value, bool) and value > 0
    if setting == "effort":
        return value is None or value in EFFORTS
    return isinstance(value, str) and value != ""


def step_settings_path(private_repo: Path) -> Path:
    return private_repo / "reader" / SETTINGS_FILE


# The settings a piece of work or a command started with, by private repository. A context
# variable, as `roles._direct_needed`: a piece runs its steps as commands in its own process and in
# threads, and all of them must see the same settings.
_held: ContextVar[dict[Path, StepSettings] | None] = ContextVar("held", default=None)


@contextmanager
def holding_step_settings(private_repo: Path | None) -> Iterator[None]:
    """Inside the block `step_settings(private_repo)` is what it is now, whatever becomes of the
    file (inside another such block: what that one holds). Raises before the block for a file that
    cannot be. None: a text of no repository, nothing to hold."""
    if private_repo is None:
        yield
        return
    now = step_settings(private_repo)
    token = _held.set({**(_held.get() or {}), private_repo.resolve(): now})
    try:
        yield
    finally:
        _held.reset(token)


def step_settings(private_repo: Path) -> StepSettings:
    """The settings of `private_repo`: those held (`holding_step_settings`), else as its file is
    now; the defaults when it has none. Raises Refusal, naming the file, when it cannot be."""
    held = (_held.get() or {}).get(private_repo.resolve())
    if held is not None:
        return held
    path = step_settings_path(private_repo)
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise Refusal("not an object of settings")
        return StepSettings.from_dict(values)
    except FileNotFoundError:
        return StepSettings()
    except (Refusal, OSError, ValueError) as error:  # ValueError: not UTF-8, not JSON
        raise Refusal(f"{path}: {error}") from None


def private_repo_of(book_path: Path) -> Path | None:
    """The private repository whose `books/` holds the source book at `book_path`; None for a
    text given by its path that is in none."""
    return book_path.parents[2] if book_path.parent.parent.name == "books" else None


def settings_for_book(book_path: Path) -> StepSettings:
    """The settings of the repository that holds the book; the defaults for a text in none."""
    private_repo = private_repo_of(book_path)
    return StepSettings() if private_repo is None else step_settings(private_repo)
