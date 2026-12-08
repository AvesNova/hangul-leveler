"""Build a book's glossary: one run over the book, the automatic re-run of failed steps, the
report, and activation (docs/glossary.md sections 8 and 10).

A run is resumable (same run id: it continues at the first step without a record) and refuses
to resume when a setting, the code commit, the book, a dictionary or the starting glossary
changed. When steps fail, the run is re-run once from the first failed step (a new run with the
first as its base); if steps still fail, the last run is activated anyway and marked degraded.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from leveler.books.annotation.report import run_summary
from leveler.books.annotation.run import Budget, Prices, RunOutcome, run_steps
from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS, book_steps
from leveler.books.annotation.store import (
    RunStore,
    code_version,
    identity_differences,
    new_run_id,
    now,
    set_active,
    sha256_json,
    sha256_text,
)
from leveler.books.glossary.dry_run import estimate_run
from leveler.books.glossary.entries import Glossary
from leveler.books.glossary.prompt import EXAMPLES
from leveler.books.glossary.task import NamesSettings, NamesTask
from leveler.rewrite.providers import Provider
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

DEFAULT_MAX_COST_MULTIPLE = 10  # of the dry-run estimate: a guard against runaway reasoning
ADDED_WARNING = 8  # added items per step above this are a warning


class ResumeRefused(RuntimeError):
    """The stored run was made with other settings, code, book or dictionaries."""


@dataclass
class GlossaryRequest:
    """Everything a glossary run is made with."""

    book_path: Path
    glossary_dir: Path
    provider: str
    model: str
    provider_order: list[str] = field(default_factory=list)
    reasoning_effort: str | None = None
    # None: 0 without reasoning; with reasoning, not sent (the vendor default, since greedy
    # decoding can make reasoning models loop and several providers ignore or refuse it).
    temperature: float | None = None
    seed: int | None = None
    max_output_tokens: int = 16_000
    json_output: bool = True
    occurrences: str = "markers"
    step_characters: int = DEFAULT_STEP_CHARACTERS
    rank_threshold: int = 20_000
    initial_glossary: Path | None = None
    prices: Prices = Prices()
    max_cost: float | None = None  # None: DEFAULT_MAX_COST_MULTIPLE x the estimate
    from_step: int | None = None
    base_run: str | None = None
    resume_run: str | None = None
    activate: bool = False
    rerun_failed: bool = True

    def settings(self) -> dict:
        """The settings that every step's input hash covers."""
        return {
            "provider": self.provider,
            "model": self.model,
            "provider_order": list(self.provider_order),
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.effective_temperature(),
            "seed": self.seed,
            "max_output_tokens": self.max_output_tokens,
            "response_format": "json_object" if self.json_output else None,
            "occurrences": self.occurrences,
            "step_characters": self.step_characters,
            "rank_threshold": self.rank_threshold,
        }

    def effective_temperature(self) -> float | None:
        """The temperature sent with each call; None means not sent."""
        if self.temperature is not None:
            return self.temperature
        reasoning = self.reasoning_effort not in (None, "none")
        return None if reasoning else 0.0

    def call_parameters(self) -> dict:
        params = {"max_tokens": self.max_output_tokens}
        temperature = self.effective_temperature()
        if temperature is not None:
            params["temperature"] = temperature
        return params


def load_initial_glossary(path: Path | None) -> list[dict]:
    """The entries of a starting glossary file (`{"entries": [{"term", "type", ...}]}`)."""
    if path is None:
        return []
    entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
    return [{**entry, "term": normalise(entry["term"])} for entry in entries]


def dictionary_versions(resolver: Resolver) -> dict:
    lexicon = resolver.lexicon
    meta = lexicon.meta or {}
    return {
        "lexicon": meta.get("fingerprint") or sha256_json(sorted(lexicon.entries)),
        "lexicon_entries": len(lexicon),
        "krdict": sha256_json(sorted(lexicon.krdict.levels.items())),
        "krdict_lemmas": len(lexicon.krdict.levels),
    }


def names_report_lines(records: list[dict], glossary: Glossary) -> list[str]:
    """The names task's report lines: added items, word readings, lengths, types."""
    added_per_step = {r["step"]: len((r.get("accepted") or {}).get("added", [])) for r in records}
    readings = Counter(reading["kind"] for reading in glossary.readings)
    too_long = Counter(
        name
        for record in records
        for section in (record.get("accepted") or {}).values()
        for item in section
        for name in item.get("too_long", [])
    )
    final_types = Counter(entry.fields().get("type") for entry in glossary.entries.values())
    flip_flops = [term for term, entry in glossary.entries.items() if entry.type_changes() > 2]
    compared = sum(readings.values()) - readings.get("no_target", 0)
    lines = [
        f"entries {len(glossary.entries)}: "
        + ", ".join(f"{t} {n}" for t, n in sorted(final_types.items(), key=str)),
        f"added items per step: {added_per_step}",
        "word readings: "
        + (", ".join(f"{k} {n}" for k, n in sorted(readings.items())) or "none")
        + (f"; Kiwi agrees in {readings.get('agrees', 0)} of {compared}" if compared else ""),
        f"over-long fields (kept): {dict(too_long) or 'none'}",
        f"occurrence annotations {len(glossary.annotations)}; fold log {len(glossary.log)}",
    ]
    unsure = final_types.get("unsure", 0)
    if glossary.entries:
        lines.append(f"unsure at the end: {unsure / len(glossary.entries):.0%}")
    warnings = [
        f"step {step}: {count} added items"
        for step, count in added_per_step.items()
        if count > ADDED_WARNING
    ]
    if flip_flops:
        warnings.append(f"more than 2 type changes: {flip_flops}")
    return lines + [f"WARNING: {warning}" for warning in warnings] + glossary.log


def format_report(store: RunStore) -> str:
    run, records = store.run(), store.records()
    glossary = Glossary.fold(records, run.get("initial_glossary", {}).get("entries", []))
    return "\n".join(run_summary(run, records) + names_report_lines(records, glossary))


class GlossaryBuilder:
    """Runs the names task for one request."""

    def __init__(
        self,
        request: GlossaryRequest,
        resolver: Resolver,
        provider: Provider | None,
        kiwi_settings: dict,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ):
        self.request = request
        self.resolver = resolver
        self.provider = provider
        self.kiwi_settings = kiwi_settings
        self.sleep = sleep
        self.log = log
        self.markdown = normalise(request.book_path.read_text(encoding="utf-8"))
        self.steps = book_steps(self.markdown, request.step_characters)
        self.initial = load_initial_glossary(request.initial_glossary)
        self.task = NamesTask(
            resolver, NamesSettings(request.occurrences, request.rank_threshold), self.initial
        )

    def identity(self) -> dict:
        """The run.json keys a resume must match."""
        request = self.request
        initial = request.initial_glossary
        return {
            "task": self.task.name,
            "settings": request.settings(),
            "book": {"path": str(request.book_path), "sha256": sha256_text(self.markdown)},
            "code": code_version(),
            "dictionaries": dictionary_versions(self.resolver),
            "kiwi": self.kiwi_settings,
            "prompt": {
                "version": self.task.prompt_version,
                "system_prompt_sha256": sha256_text(self.task.system_prompt),
                "examples": EXAMPLES,
                "occurrences": request.occurrences,
            },
            "initial_glossary": {
                "path": str(initial) if initial else None,
                "sha256": sha256_json(self.initial),
                "entries": self.initial,
            },
        }

    def build(self) -> list[RunOutcome]:
        """Run (or resume), re-run failed steps once, write reports, activate."""
        request = self.request
        estimate = estimate_run(self.steps, self.task)
        prices = request.prices
        estimated_cost = estimate.cost(prices.input_per_million, prices.output_per_million)
        max_cost = request.max_cost
        if max_cost is None and estimated_cost > 0:
            max_cost = DEFAULT_MAX_COST_MULTIPLE * estimated_cost
        budget = Budget(max_cost, prices)
        identity = self.identity()
        if request.resume_run:
            store = RunStore(request.glossary_dir / request.resume_run)
            differences = identity_differences(store.run(), identity)
            if differences:
                raise ResumeRefused(
                    f"run {request.resume_run} was made with other {', '.join(differences)}: "
                    "start a new run (or --from-step with --base)"
                )
            base_id, from_step = store.run().get("base_run"), store.run().get("from_step")
        else:
            store = self._new_store(
                identity,
                estimate.as_dict(),
                estimated_cost,
                max_cost,
                request.base_run,
                request.from_step,
            )
            base_id, from_step = request.base_run, request.from_step
        base = RunStore(request.glossary_dir / base_id) if base_id else None
        outcomes = [self._run(store, budget, base, from_step)]
        first_failed = min(outcomes[-1].failed_steps, default=None)
        if first_failed is not None and request.rerun_failed and not outcomes[-1].stopped:
            self.log(f"re-running from step {first_failed} (failed: {outcomes[-1].failed_steps})")
            rerun = self._new_store(
                identity, estimate.as_dict(), estimated_cost, max_cost, store.run_id, first_failed
            )
            outcomes.append(self._run(rerun, budget, store, first_failed))
            store = rerun
        final = outcomes[-1]
        degraded = bool(final.failed_steps)
        store.update_run(
            outcome={
                "finished": now(),
                "failed_steps": final.failed_steps,
                "stopped": final.stopped,
                "degraded": degraded,
                "rerun_of": outcomes[0].run_id if len(outcomes) > 1 else None,
                "spent_usd": round(budget.spent, 6),
            }
        )
        if len(outcomes) > 1:
            first = RunStore(request.glossary_dir / outcomes[0].run_id)
            first.update_run(
                outcome={
                    "finished": now(),
                    "failed_steps": outcomes[0].failed_steps,
                    "rerun_as": store.run_id,
                }
            )
            first.report_path.write_text(format_report(first) + "\n", "utf-8")
        report = format_report(store)
        store.report_path.write_text(report + "\n", encoding="utf-8")
        self.log(report)
        if request.activate and not final.stopped:
            set_active(request.glossary_dir, store.run_id)
            self.log(f"active run: {store.run_id}" + (" (DEGRADED)" if degraded else ""))
        return outcomes

    def _new_store(
        self,
        identity: dict,
        estimate: dict,
        estimated_cost: float,
        max_cost: float | None,
        base_run: str | None,
        from_step: int | None,
    ) -> RunStore:
        run_id = new_run_id(self.request.model)
        store = RunStore(self.request.glossary_dir / run_id)
        suffix = 1
        while store.exists():
            suffix += 1
            store = RunStore(self.request.glossary_dir / f"{run_id}-{suffix}")
        prices = self.request.prices
        store.create(
            {
                "run_id": store.run_id,
                "created": now(),
                **identity,
                "prices_per_million": {
                    "input": prices.input_per_million,
                    "output": prices.output_per_million,
                },
                "estimate": estimate,
                "estimate_cost_usd": estimated_cost,
                "max_cost_usd": max_cost,
                "base_run": base_run,
                "from_step": from_step,
            }
        )
        return store

    def _run(
        self, store: RunStore, budget: Budget, base: RunStore | None, from_step: int | None
    ) -> RunOutcome:
        def progress(record: dict) -> None:
            accepted = record.get("accepted") or {}
            cost = sum(a.get("cost_usd") or 0 for a in record["attempts"])
            self.log(
                f"step {record['step']} (chapter {record['chapter']}): {record['status']}, "
                f"{len(record['known'])} known, {len(record['candidates'])} new, "
                f"{len(accepted.get('added', []))} added, {len(record['attempts'])} calls, "
                f"${cost:.5f}"
            )

        self.log(f"run {store.run_id}: {len(self.steps)} steps -> {store.directory}")
        return run_steps(
            store,
            self.steps,
            self.task,
            self.provider,
            self.request.settings(),
            self.request.call_parameters(),
            budget,
            from_step=from_step,
            base=base,
            sleep=self.sleep,
            on_step=progress,
        )
