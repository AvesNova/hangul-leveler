"""Which model plays each role by default (`DEFAULT_ROLES`, the one table; what the owner changed
is in `step_settings.py`), and the one place the rewrite commands' calls are made and logged.

Every call is appended to its section's file in the run's `calls/` with its full messages, reply,
usage and cost (system prompts once, in `prompts/<hash>.txt`), so any attempt can be read or
re-scored later.
The retry rules and the cost ceiling are the glossary passes' (`books/glossary/calls.py`).
Inside `reusing_paid_work()` the log is also the memory of what was paid for: a request already
answered there is not made again, and a batch submitted by a process that was stopped is
collected (`paid.py`).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import Lock

from leveler.books.glossary.calls import CUT_OFF_REASONS, Budget
from leveler.errors import Refusal
from leveler.preparation.ledger import Booking

from .paid import CallLog, paid_call
from .providers import Completion, Provider, check_price, make_provider, reply_cost

REWRITER = "rewriter"
EDITOR = "editor"
FACT_WRITER = "fact_writer"
FACT_AUDITOR = "fact_auditor"
CHECKER = "checker"
# The roles below are not of the loop.
QUIZ_WRITER = "quiz_writer"  # writes a chapter's quiz, repairs its options (chapter_quiz.py)
QUIZ_FILTER = "quiz_filter"  # answers the quiz without the text, and with it
SEGMENTER = "segmenter"  # rates a chapter's paragraph breaks (breaks.py)
GLOSSER = "glosser"  # the per-word record's words and grammar (meanings.py)
AMBIGUITY = "ambiguity"  # the ambiguity pass, of a source book and of a rewritten book
RECALL = "recall"  # the recall check of a book's term list
TERMS = "terms"  # the terms pass of a book's term list
PHRASE_TRANSLATOR = "phrase_translator"  # the English of card phrases (app/phrase_translation.py)


@dataclass(frozen=True)
class RoleSettings:
    provider: str = "anthropic"
    model: str = "claude-haiku-5-5"
    effort: str | None = None
    thinking: bool = False
    max_tokens: int = 16000


# The roles of the rewrite loop. A section's record stores the settings of these and no others
# (made_by.py): a new entry makes every earlier experiment run refuse to continue (a book's reading
# run carries on).
LOOP_ROLES = (
    REWRITER,
    EDITOR,
    FACT_WRITER,
    FACT_AUDITOR,
    CHECKER,
)


# Every model step and its default. Haiku in every role of the loop (the recipe of 2026-12-15:
# about 7 cents a section). The writing roles think at high effort; the question writers need room
# for their thinking.
DEFAULT_ROLES = {
    REWRITER: RoleSettings(effort="high", thinking=True, max_tokens=64000),
    EDITOR: RoleSettings(effort="high", thinking=True, max_tokens=64000),
    FACT_WRITER: RoleSettings(effort="medium", thinking=True, max_tokens=48000),
    FACT_AUDITOR: RoleSettings(effort="high", thinking=True, max_tokens=48000),
    CHECKER: RoleSettings(),
    # A quiz of 40 questions took about 39,000 tokens of thinking on average before the reply, and
    # two of five calls were cut off at 48,000 (two chapters, 2027-01-02). The limit is twice that
    # one, below the model's own 128,000: only the tokens written are paid for.
    QUIZ_WRITER: RoleSettings(effort="high", thinking=True, max_tokens=96_000),
    QUIZ_FILTER: RoleSettings(),
    # chosen on one chapter (breaks.py): Haiku did not use the whole scale
    SEGMENTER: RoleSettings(model="claude-sonnet-5-5", max_tokens=32_000),
    GLOSSER: RoleSettings(max_tokens=32_000),
    # The ambiguity pass (`books/glossary/rewrite_ambiguity.py`) asks a short structured question
    # per flagged word. High effort is measured: at low effort this model rarely thinks and errs on
    # about 9 flagged items in 100 (docs/glossary.md 3.3).
    AMBIGUITY: RoleSettings(effort="high", thinking=True, max_tokens=16_000),
    # The terms pass (`books/glossary/run.py`). The effort is measured on the fixed test
    # (docs/glossary.md section 5): this model misses fewer rare terms the harder it thinks, and at
    # extra-high effort it matches the model the pass was developed with. The limit is room so that
    # a long think is not cut off (a step used about 6,000 output tokens in the test).
    TERMS: RoleSettings(effort="xhigh", thinking=True, max_tokens=32_000),
    # The recall check (`books/glossary/recall.py`) gives a short structured judgement per form, as
    # the ambiguity pass does; not measured for this pass as yet.
    RECALL: RoleSettings(effort="high", thinking=True, max_tokens=16_000),
    # The English of card phrases. Measured on 400 phrases (app/phrase_prompt.py): at medium effort
    # some calls do not think, and without thinking 3% to 5% of the phrases get a wrong meaning. A
    # call of 150 phrases used up to 13,000 output tokens; the limit leaves room for a long think.
    PHRASE_TRANSLATOR: RoleSettings(effort="high", thinking=True, max_tokens=32_000),
}


ROLE_SETTINGS = ("provider", "model", "effort", "thinking", "max_tokens")


def role_overrides(items: list[str]) -> dict[str, dict]:
    """`role.setting=value` items, e.g. rewriter.model=MODEL, checker.effort=low."""
    overrides: dict[str, dict] = {}
    for item in items:
        key, _, value = item.partition("=")
        role, _, setting = key.partition(".")
        if not value or setting not in ROLE_SETTINGS:
            raise Refusal(f"--role {item!r}: expected role.setting=value")
        parsed: object = value
        if setting == "thinking":
            parsed = value.lower() in ("1", "true", "yes", "on")
        elif setting == "max_tokens":
            parsed = int(value)
        overrides.setdefault(role, {})[setting] = parsed
    return overrides


def role_argument(parser: argparse.ArgumentParser, role: str) -> None:
    """The model settings of a command with one role, changed one setting at a time."""
    parser.add_argument(
        "--role",
        action="append",
        default=[],
        metavar=f"{role}.SETTING=VALUE",
        help=f"Change the model settings ({', '.join(ROLE_SETTINGS)}); "
        f"default: what reader/step_settings.json of the private repository sets, else "
        f"{DEFAULT_ROLES[role]}; e.g. "
        f"--role {role}.provider=openrouter --role {role}.model=MODEL",
    )


def roles_with(
    overrides: dict[str, dict], roles: dict[str, RoleSettings]
) -> dict[str, RoleSettings]:
    """`roles` with some settings replaced, e.g. {"rewriter": {"model": ...}}."""
    roles = dict(roles)
    for role, changes in overrides.items():
        if role not in roles:
            raise Refusal(f"unknown role {role!r}; roles: {', '.join(roles)}")
        roles[role] = replace(roles[role], **changes)
    return roles


# While `calling_in_batches` is active, every provider made here calls through the Message
# Batches API unless this says a direct call is needed. A context variable because a preparation
# work item runs its steps as sub-commands in one process, each making its own providers, and the
# pieces of one item run side by side in threads, each by its own route (`together.py` runs a
# task in its caller's context).
_direct_needed: ContextVar[Callable[[], bool] | None] = ContextVar("direct_needed", default=None)


@contextmanager
def calling_in_batches(direct_needed: Callable[[], bool]) -> Iterator[None]:
    """Providers made inside the block call in batches, directly while `direct_needed()`."""
    token = _direct_needed.set(direct_needed)
    try:
        yield
    finally:
        _direct_needed.reset(token)


@contextmanager
def calling_directly() -> Iterator[None]:
    """Providers made inside the block call directly (inside a `calling_in_batches` too)."""
    token = _direct_needed.set(None)
    try:
        yield
    finally:
        _direct_needed.reset(token)


def provider_for(settings: RoleSettings) -> Provider:
    """The provider a role's settings name (`providers.make_provider`)."""
    return make_provider(
        settings.provider,
        settings.model,
        max_tokens=settings.max_tokens,
        direct_needed=_direct_needed.get(),
    )


def call_params(settings: RoleSettings, schema: dict | None = None) -> dict:
    """The per-call parameters of a role's settings, as every provider takes them: output
    limit, effort, thinking and the JSON schema of the reply (each provider turns the one schema
    into its own request form)."""
    params: dict = {"max_tokens": settings.max_tokens}
    if settings.effort:
        params["effort"] = settings.effort
    if settings.thinking:
        params["thinking"] = True
    if schema is not None:
        params["schema"] = schema
    return params


class ReplyCutOff(RuntimeError):
    """The reply stopped at the output limit."""


class Calls:
    """Makes and logs the calls of one run. Safe to use from several threads at once (calls that
    do not depend on each other are made together, see `together.py`), and several `Calls` may
    log to one directory.

    A reply reused from the log (`reusing_paid_work`) is charged to `budget` at its recorded
    cost when it is replayed, like the call it stands for: a run started again then spends,
    decides and reports exactly as the run it continues would have, its soft cost limits and its
    ceiling included. (The preparation gives a step its piece's ceiling less only what has no
    stored reply, its possibly paid failures, never the ledger's total on top of the replays.)
    It is not logged a second time; `reused` counts such replies and `reused_cost` their
    cost."""

    def __init__(
        self,
        roles: dict[str, RoleSettings],
        directory: Path,
        budget: Budget,
        provider_factory: Callable[[RoleSettings], Provider] | None = None,
        booking: Booking | None = None,
    ):
        self.roles = roles
        self.booking = booking
        self.directory = directory
        self.budget = budget
        self.provider_factory = provider_factory or provider_for
        self.providers: dict[str, Provider] = {}
        self._lock = Lock()  # guards the provider cache and the reuse counts
        self.reused = 0
        self.reused_cost = 0.0

    def _provider(self, role: str) -> Provider:
        with self._lock:
            if role not in self.providers:
                check_price(self.roles[role].provider, self.roles[role].model)
                self.providers[role] = self.provider_factory(self.roles[role])
            return self.providers[role]

    def reuse_note(self) -> str:
        """For a progress line: how much came from the log, empty when nothing did."""
        if not self.reused:
            return ""
        return f"; {self.reused} replies paid for earlier were reused (${self.reused_cost:.3f})"

    def text(
        self,
        role: str,
        system: str,
        messages: list[dict],
        section: str,
        schema: dict | None = None,
        system_cache_ttl: str | None = None,
    ) -> Completion:
        """One call, logged. `system_cache_ttl` "1h" keeps the cached system prompt an hour, for
        a role whose calls are more than five minutes apart (one call per section)."""
        settings = self.roles[role]
        params = call_params(settings, schema)
        if system_cache_ttl:
            params["system_cache_ttl"] = system_cache_ttl

        def cost_of(completion: Completion) -> float:
            return reply_cost(completion, settings.provider, settings.model)

        reply = paid_call(
            CallLog(self.directory, self.booking),
            section,
            role,
            asdict(settings),
            self._provider(role),
            system,
            messages,
            params,
            cost_of,
            before_paying=self.budget.check,
        )
        self.budget.charge(reply.cost_usd)
        if reply.reused:
            with self._lock:
                self.reused += 1
                self.reused_cost += reply.cost_usd
            return reply.completion
        if reply.completion.stop_reason in CUT_OFF_REASONS:
            raise ReplyCutOff(f"{role} reply for {section} stopped at the output limit")
        return reply.completion

    def json(
        self,
        role: str,
        system: str,
        messages: list[dict],
        section: str,
        schema: dict,
        system_cache_ttl: str | None = None,
    ) -> dict:
        reply = self.text(role, system, messages, section, schema, system_cache_ttl)
        return json.loads(reply.text)
