"""Build a book's glossary: one run over the book (two passes per step, names then words), the
automatic re-run of failed steps, the report, and activation (docs/glossary.md sections 8 and
10).

A run is resumable (same run id: it continues at the first step without a record) and refuses
to resume when a setting, the code commit, the book, a dictionary or the starting glossary
changed. When steps fail, the run is re-run once from the first failed step (a new run with the
first as its base); if steps still fail, the last run is activated anyway and marked degraded.

An isolated run (section 13.4, for comparing models) gives every step the state of a sequential
base run before it; it is never activated and has no automatic re-run.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from leveler.books.annotation.batch import OpenRouterBatch
from leveler.books.annotation.report import run_summary
from leveler.books.annotation.run import (
    DEFAULT_PARALLEL,
    Budget,
    Pass,
    Prices,
    RunOutcome,
    run_isolated,
    run_steps,
)
from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS, book_steps
from leveler.books.annotation.store import (
    IDENTITY_KEYS,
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
from leveler.books.glossary.entries import Glossary, glossary_passes
from leveler.books.glossary.prompt import EXAMPLES
from leveler.books.glossary.task import NamesSettings, NamesTask, WordsTask
from leveler.rewrite.providers import Provider
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

PASSES = ("names", "words")  # in step order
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
    # the words pass; None: as the names pass
    words_model: str | None = None
    words_reasoning_effort: str | None = None
    words_temperature: float | None = None
    words_prices: Prices | None = None
    max_cost: float | None = None  # None: DEFAULT_MAX_COST_MULTIPLE x the estimate
    from_step: int | None = None
    base_run: str | None = None
    resume_run: str | None = None
    activate: bool = False
    rerun_failed: bool = True
    steps: tuple[int, int] | None = None  # only steps first..last (inclusive)
    isolated_from: str | None = None  # base run id: an isolated run (section 13.4)
    parallel: int = DEFAULT_PARALLEL  # concurrent calls of an isolated run
    batch: bool = False  # an isolated run's first calls as OpenRouter batch jobs

    def settings(self) -> dict:
        """The settings that every step's input hash covers. The top-level model, reasoning
        and temperature are the names pass's; `passes` gives each pass's."""
        return {
            "provider": self.provider,
            "model": self.model,
            "provider_order": list(self.provider_order),
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.effective_temperature("names"),
            "seed": self.seed,
            "max_output_tokens": self.max_output_tokens,
            "response_format": "json_object" if self.json_output else None,
            "occurrences": self.occurrences,
            "step_characters": self.step_characters,
            "rank_threshold": self.rank_threshold,
            "passes": {name: self.pass_settings(name) for name in PASSES},
        }

    def pass_settings(self, name: str) -> dict:
        """Model, reasoning effort and temperature of one pass (`names` or `words`)."""
        return {
            "model": self.pass_model(name),
            "reasoning_effort": self.pass_reasoning_effort(name),
            "temperature": self.effective_temperature(name),
        }

    def pass_model(self, name: str) -> str:
        return self.words_model or self.model if name == "words" else self.model

    def pass_reasoning_effort(self, name: str) -> str | None:
        if name == "words" and self.words_reasoning_effort is not None:
            return self.words_reasoning_effort
        return self.reasoning_effort

    def pass_prices(self, name: str) -> Prices:
        return self.words_prices or self.prices if name == "words" else self.prices

    def effective_temperature(self, name: str) -> float | None:
        """The temperature sent with each call of a pass; None means not sent."""
        temperature = self.temperature
        if name == "words" and self.words_temperature is not None:
            temperature = self.words_temperature
        if temperature is not None:
            return temperature
        reasoning = self.pass_reasoning_effort(name) not in (None, "none")
        return None if reasoning else 0.0

    def call_parameters(self, name: str) -> dict:
        params = {"max_tokens": self.max_output_tokens}
        temperature = self.effective_temperature(name)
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


def _accepted(record: dict, pass_name: str) -> dict:
    parts = dict(glossary_passes(record))
    return (parts.get(pass_name) or {}).get("accepted") or {}


def glossary_report_lines(records: list[dict], glossary: Glossary) -> list[str]:
    """The glossary's report lines: added names, listed words, word readings, lengths, types."""
    added_per_step = {r["step"]: len(_accepted(r, "names").get("added", [])) for r in records}
    words_per_step = {r["step"]: len(_accepted(r, "words").get("words", [])) for r in records}
    readings = Counter(reading["kind"] for reading in glossary.readings)
    too_long = Counter(
        name
        for record in records
        for pass_name in ("names", "words")
        for section in _accepted(record, pass_name).values()
        for item in section
        for name in item.get("too_long", [])
    )
    final_types = Counter(entry.fields().get("type") for entry in glossary.entries.values())
    flip_flops = [term for term, entry in glossary.entries.items() if entry.type_changes() > 2]
    compared = sum(readings.values()) - readings.get("no_target", 0)
    lines = [
        f"entries {len(glossary.entries)}: "
        + ", ".join(f"{t} {n}" for t, n in sorted(final_types.items(), key=str)),
        f"added names and invented terms per step: {added_per_step}",
        f"words listed per step: {words_per_step}",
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
        f"step {step}: {count} added names and invented terms"
        for step, count in added_per_step.items()
        if count > ADDED_WARNING
    ]
    if flip_flops:
        warnings.append(f"more than 2 type changes: {flip_flops}")
    return lines + [f"WARNING: {warning}" for warning in warnings] + glossary.log


def format_report(store: RunStore) -> str:
    run, records = {**store.run(), "batches": store.batches()}, store.records()
    glossary = Glossary.fold(records, run.get("initial_glossary", {}).get("entries", []))
    lines = run_summary(run, records)
    if run.get("mode") == "isolated":
        lines.append("(isolated: the glossary lines fold this run's steps alone, without the base)")
    return "\n".join(lines + glossary_report_lines(records, glossary))


def base_identity_hash(run: dict) -> str:
    """Hash of a run's identity keys: what an isolated run's inputs were made from."""
    return sha256_json({key: run.get(key) for key in IDENTITY_KEYS})


def isolated_base_problems(base: dict, identity: dict) -> list[str]:
    """Why a run cannot be the base of an isolated run with this identity."""
    problems = []
    if base.get("mode") == "isolated":
        problems.append("it is itself isolated")
    if base.get("book", {}).get("sha256") != identity["book"]["sha256"]:
        problems.append("another book")
    base_size = base.get("settings", {}).get("step_characters")
    if base_size != identity["settings"]["step_characters"]:
        problems.append(f"another step size ({base_size})")
    if base.get("initial_glossary", {}).get("sha256") != identity["initial_glossary"]["sha256"]:
        problems.append("another starting glossary")
    return problems


class GlossaryBuilder:
    """Runs the names task for one request."""

    def __init__(
        self,
        request: GlossaryRequest,
        resolver: Resolver,
        providers: dict[str, Provider] | None,
        kiwi_settings: dict,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ):
        self.request = request
        self.resolver = resolver
        self.providers = providers  # pass name -> provider; None for a dry run
        self.kiwi_settings = kiwi_settings
        self.sleep = sleep
        self.log = log
        self.markdown = normalise(request.book_path.read_text(encoding="utf-8"))
        self.steps = book_steps(self.markdown, request.step_characters)
        if request.steps is not None:
            first, last = request.steps
            self.steps = [step for step in self.steps if first <= step.number <= last]
        self.initial = load_initial_glossary(request.initial_glossary)
        self.names_task = NamesTask(
            resolver, NamesSettings(request.occurrences, request.rank_threshold), self.initial
        )
        self.words_task = WordsTask(resolver, self.initial)
        self.tasks = {"names": self.names_task, "words": self.words_task}

    def identity(self) -> dict:
        """The run.json keys a resume must match."""
        request = self.request
        initial = request.initial_glossary
        return {
            "task": "glossary",
            "settings": request.settings(),
            "book": {"path": str(request.book_path), "sha256": sha256_text(self.markdown)},
            "code": code_version(),
            "dictionaries": dictionary_versions(self.resolver),
            "kiwi": self.kiwi_settings,
            "prompt": {
                **{
                    name: {
                        "version": task.prompt_version,
                        "system_prompt_sha256": sha256_text(task.system_prompt),
                    }
                    for name, task in self.tasks.items()
                },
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
        if request.isolated_from or (
            request.resume_run
            and RunStore(request.glossary_dir / request.resume_run).run().get("mode") == "isolated"
        ):
            return [self.build_isolated()]
        estimate = estimate_run(self.steps, self.names_task, self.words_task)
        estimated_cost = self.estimated_cost(estimate)
        max_cost = request.max_cost
        if max_cost is None and estimated_cost > 0:
            max_cost = DEFAULT_MAX_COST_MULTIPLE * estimated_cost
        budget = Budget(max_cost)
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

    def build_isolated(self) -> RunOutcome:
        """An isolated run on a sequential base run (or its resume): each step from the base
        state before it. Steps whose earlier steps the base run lacks are left out."""
        request = self.request
        resumed = (
            RunStore(request.glossary_dir / request.resume_run) if request.resume_run else None
        )
        base_id = resumed.run()["base_run"] if resumed else request.isolated_from
        base = RunStore(request.glossary_dir / base_id)
        if not base.exists():
            raise ResumeRefused(f"no base run at {base.directory}")
        base_run = base.run()
        identity = {
            **self.identity(),
            "mode": "isolated",
            "base_identity_sha256": base_identity_hash(base_run),
        }
        problems = isolated_base_problems(base_run, identity)
        if problems:
            raise ResumeRefused(f"run {base_id} cannot be the base: {', '.join(problems)}")
        base_records = base.records()
        recorded = {record["step"] for record in base_records}
        steps = [s for s in self.steps if all(n in recorded for n in range(1, s.number))]
        left_out = [s.number for s in self.steps if s not in steps]
        if left_out:
            self.log(f"steps {left_out} left out: the base run lacks steps before them")
        estimate = estimate_run(steps, self.names_task, self.words_task)
        estimated_cost = self.estimated_cost(estimate)
        max_cost = request.max_cost
        if max_cost is None and estimated_cost > 0:
            max_cost = DEFAULT_MAX_COST_MULTIPLE * estimated_cost
        if resumed:
            store = resumed
            differences = identity_differences(store.run(), identity)
            if differences:
                raise ResumeRefused(
                    f"run {request.resume_run} was made with other {', '.join(differences)}: "
                    "start a new isolated run"
                )
        else:
            store = self._new_store(
                identity, estimate.as_dict(), estimated_cost, max_cost, base_id, None
            )
        store.update_run(batch=request.batch, parallel=request.parallel)
        self.log(f"isolated run {store.run_id} on {base_id}: {len(steps)} steps")
        budget = Budget(max_cost)
        batch = OpenRouterBatch(store, self.sleep, self.log) if request.batch else None
        outcome = run_isolated(
            store,
            steps,
            self._passes(),
            base_records,
            budget,
            parallel=request.parallel,
            batch=batch,
            sleep=self.sleep,
            log=self.log,
        )
        store.update_run(
            outcome={
                "finished": now(),
                "failed_steps": outcome.failed_steps,
                "stopped": outcome.stopped,
                "spent_usd": round(budget.spent, 6),
            }
        )
        report = format_report(store)
        store.report_path.write_text(report + "\n", encoding="utf-8")
        self.log(report)
        return outcome

    def _passes(self) -> list[Pass]:
        settings = self.request.settings()
        return [
            Pass(
                self.tasks[name],
                self.providers[name],
                settings,
                self.request.call_parameters(name),
                self.request.pass_prices(name),
            )
            for name in PASSES
        ]

    def estimated_cost(self, estimate) -> float:
        """The estimate's cost before reasoning, each pass at its own prices."""
        return sum(
            estimate.cost(name, prices.input_per_million, prices.output_per_million)
            for name in PASSES
            for prices in [self.request.pass_prices(name)]
        )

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
        store.create(
            {
                "run_id": store.run_id,
                "created": now(),
                **identity,
                "prices_per_million": {
                    name: {"input": prices.input_per_million, "output": prices.output_per_million}
                    for name in PASSES
                    for prices in [self.request.pass_prices(name)]
                },
                "estimate": estimate,
                "estimate_cost_usd": estimated_cost,
                "max_cost_usd": max_cost,
                "base_run": base_run,
                "from_step": from_step,
                "step_range": list(self.request.steps) if self.request.steps else None,
            }
        )
        return store

    def _run(
        self, store: RunStore, budget: Budget, base: RunStore | None, from_step: int | None
    ) -> RunOutcome:
        def progress(record: dict) -> None:
            names, words = record["passes"]["names"], record["passes"]["words"]
            attempts = names["attempts"] + words["attempts"]
            cost = sum(a.get("cost_usd") or 0 for a in attempts)
            self.log(
                f"step {record['step']} (chapter {record['chapter']}): {record['status']}, "
                f"{len(names.get('known', []))} known, {len(names.get('candidates', []))} new, "
                f"{len(_accepted(record, 'names').get('added', []))} added, "
                f"{len(_accepted(record, 'words').get('words', []))} words, "
                f"{len(attempts)} calls, ${cost:.5f}"
            )

        self.log(f"run {store.run_id}: {len(self.steps)} steps -> {store.directory}")
        return run_steps(
            store,
            self.steps,
            self._passes(),
            budget,
            from_step=from_step,
            base=base,
            sleep=self.sleep,
            on_step=progress,
        )
