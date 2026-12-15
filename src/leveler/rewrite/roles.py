"""Which model plays each role of the rewrite loop, and the one place calls are made and logged.

Every call is appended to the run's `calls.jsonl` with its full messages, reply, usage and cost
(system prompts once, in `prompts/<hash>.txt`), so any attempt can be read or re-scored later.
The retry rules and the cost ceiling are the glossary passes' (`books/glossary/calls.py`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from leveler.books.glossary.calls import CUT_OFF_REASONS, Budget, call_with_retries

from .providers import Completion, Provider, cost_usd, make_provider

REWRITER = "rewriter"
EDITOR = "editor"
FACT_WRITER = "fact_writer"
QUIZ_WRITER = "quiz_writer"
QUIZ_FILTER = "quiz_filter"
CHECKER = "checker"
ANSWERER = "answerer"


@dataclass(frozen=True)
class RoleSettings:
    provider: str = "anthropic"
    model: str = "claude-haiku-5-5"
    effort: str | None = None
    thinking: bool = False
    max_tokens: int = 16000


# Haiku in every role (the recipe of 2026-12-15: about 7 cents a section). The writing roles
# think at high effort; the question writers need room for their thinking.
DEFAULT_ROLES = {
    REWRITER: RoleSettings(effort="high", thinking=True, max_tokens=64000),
    EDITOR: RoleSettings(effort="high", thinking=True, max_tokens=64000),
    FACT_WRITER: RoleSettings(effort="medium", thinking=True, max_tokens=48000),
    QUIZ_WRITER: RoleSettings(effort="high", thinking=True, max_tokens=48000),
    QUIZ_FILTER: RoleSettings(),
    CHECKER: RoleSettings(),
    ANSWERER: RoleSettings(),
}


def roles_with(overrides: dict[str, dict]) -> dict[str, RoleSettings]:
    """The default roles with some settings replaced, e.g. {"rewriter": {"model": ...}}."""
    roles = dict(DEFAULT_ROLES)
    for role, changes in overrides.items():
        if role not in roles:
            raise SystemExit(f"unknown role {role!r}; roles: {', '.join(roles)}")
        roles[role] = replace(roles[role], **changes)
    return roles


class ReplyCutOff(RuntimeError):
    """The reply stopped at the output limit."""


class Calls:
    """Makes and logs the calls of one run."""

    def __init__(
        self,
        roles: dict[str, RoleSettings],
        directory: Path,
        budget: Budget,
        provider_factory: Callable[[RoleSettings], Provider] | None = None,
    ):
        self.roles = roles
        self.directory = directory
        self.budget = budget
        self.provider_factory = provider_factory or (
            lambda s: make_provider(s.provider, s.model, max_tokens=s.max_tokens)
        )
        self.providers: dict[str, Provider] = {}

    def _provider(self, role: str) -> Provider:
        if role not in self.providers:
            self.providers[role] = self.provider_factory(self.roles[role])
        return self.providers[role]

    def _save_prompt(self, system: str) -> str:
        digest = hashlib.sha256(system.encode()).hexdigest()[:12]
        path = self.directory / "prompts" / f"{digest}.txt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(system, encoding="utf-8")
        return digest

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
        params: dict = {"max_tokens": settings.max_tokens}
        if system_cache_ttl:
            params["system_cache_ttl"] = system_cache_ttl
        if settings.effort:
            params["effort"] = settings.effort
        if settings.thinking:
            params["thinking"] = True
        if schema is not None:
            params["schema"] = schema
        self.budget.check()
        started = datetime.now(UTC)
        result = call_with_retries(self._provider(role), system, messages, params)
        completion = result.completion
        cost = cost_usd(completion.model, completion.usage)
        if cost is None:
            cost = cost_usd(settings.model, completion.usage) or 0.0
        self.budget.charge(cost)
        record = {
            "time": started.isoformat(timespec="seconds"),
            "section": section,
            "role": role,
            "settings": asdict(settings),
            "system": self._save_prompt(system),
            "messages": messages,
            "schema": schema is not None,
            "reply": completion.text,
            "reasoning": completion.reasoning,
            "model": completion.model,
            "stop_reason": completion.stop_reason,
            "usage": completion.usage,
            "cost_usd": cost,
            "latency_ms": round(result.latency_ms),
            "network_errors": result.network_errors,
            "request_id": completion.request_id,
        }
        with open(self.directory / "calls.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        if completion.stop_reason in CUT_OFF_REASONS:
            raise ReplyCutOff(f"{role} reply for {section} stopped at the output limit")
        return completion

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
