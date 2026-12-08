"""Score candidate runs against reference labels (docs/glossary.md sections 13.3 and 13.7).

The decisions are rebuilt from the sheet's three reference runs and the scored runs together
(a term only a candidate added is a decision too: if no reference added it, the label is
`not added`, 3-0). A decision's label is, in order:

1. the native speaker's verdict, where she gave one (`verdict`); for an occurrence or word
   whose disagreement follows a term's, the occurrence answer of the references her verdict on
   the term sided with;
2. the references' answer when all three agree (`3-0`);
3. the 2-1 majority, **provisional** (reported apart, until she has seen it).

Split decisions without a verdict have no label and are left out. A run's answer is correct
when it equals the label; an "other" verdict matches an answer equal to its text, or whose
dictionary form is (`real_word: 이야기` matches `이야기`). A run with no answer is wrong.

Repeat runs of one configuration (same models, reasoning, temperatures, variant, step size)
are grouped: accuracy is reported as mean and standard deviation over the repeats. The paired
comparison of two configurations is McNemar's exact test on per-decision correctness, a
configuration being correct on a decision when most of its repeats are.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from leveler.books.annotation.report import usage_totals
from leveler.books.glossary.adjudication import (
    agreement,
    check_same_base,
    follows_term,
    load_isolated_runs,
    read_jsonl,
    steps_of_base,
)
from leveler.books.glossary.compare import LoadedRun
from leveler.books.glossary.decisions import KINDS, Decision, build_decisions
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

CONFIRMED = ("verdict", "3-0")


@dataclass(frozen=True)
class Label:
    source: str  # verdict, 3-0 or provisional
    answer: str | None = None
    other: str | None = None  # a verdict's own answer ("other: ...")

    def matches(self, answer: str | None) -> bool:
        if answer is None:
            return False
        if self.answer is not None:
            return answer == self.answer
        own = normalise(self.other or "").strip()
        return answer == own or answer.split(": ", 1)[-1] == own


@dataclass
class Configuration:
    name: str
    runs: list[LoadedRun] = field(default_factory=list)


def configuration_name(run: LoadedRun) -> str:
    """Model, reasoning and temperature per pass, occurrence variant and step size."""
    settings = run.run.get("settings", {})
    passes = settings.get("passes") or {}
    names, words = passes.get("names", {}), passes.get("words", {})
    name = f"{names.get('model')} [{names.get('reasoning_effort') or '-'}"
    if names.get("temperature") is not None:
        name += f", T{names['temperature']}"
    name += f", {settings.get('occurrences')}, {settings.get('step_characters')}]"
    if words and (words.get("model"), words.get("reasoning_effort")) != (
        names.get("model"),
        names.get("reasoning_effort"),
    ):
        name += f" + words {words.get('model')} [{words.get('reasoning_effort') or '-'}]"
    return name


def family(model: str | None) -> str:
    """A model's family, by vendor (anthropic/..., openai/..., google/...)."""
    return (model or "").split("/")[0]


def labels_of(
    decisions: list[Decision], reference_ids: list[str], verdicts: dict[str, dict]
) -> dict[str, Label]:
    labels = {}
    by_id = {decision.id: decision for decision in decisions}
    for decision in decisions:
        verdict = verdicts.get(decision.id)
        if verdict is not None:
            labels[decision.id] = Label("verdict", verdict.get("answer"), verdict.get("other"))
            continue
        term = follows_term(decision, by_id, reference_ids)
        term_verdict = verdicts.get(term.id) if term is not None else None
        if term_verdict is not None:
            # the occurrence answer of the references she sided with on the term
            sided = Label("verdict", term_verdict.get("answer"), term_verdict.get("other"))
            agreeing = [r for r in reference_ids if sided.matches(term.answers.get(r))]
            if agreeing:
                labels[decision.id] = Label("verdict", decision.answers.get(agreeing[0]))
                continue
        group, majority = agreement([decision.answers.get(r) for r in reference_ids])
        if group == "3-0":
            labels[decision.id] = Label("3-0", majority)
        elif group == "2-1":
            labels[decision.id] = Label("provisional", majority)
    return labels


def latest_verdicts(sheet_dir: Path) -> dict[str, dict]:
    """The last imported verdict of each decision."""
    return {verdict["decision"]: verdict for verdict in read_jsonl(sheet_dir / "verdicts.jsonl")}


def mcnemar(first: list[bool], second: list[bool]) -> tuple[int, int, float]:
    """(first right and second wrong, the reverse, two-sided exact p-value) of McNemar's test
    on paired outcomes: under no difference, each discordant pair is a fair coin."""
    only_first = sum(a and not b for a, b in zip(first, second, strict=True))
    only_second = sum(b and not a for a, b in zip(first, second, strict=True))
    discordant = only_first + only_second
    if discordant == 0:
        return only_first, only_second, 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(only_first, only_second) + 1))
    return only_first, only_second, min(1.0, 2 * tail / 2**discordant)


def _accuracy(correct: list[bool]) -> float | None:
    return sum(correct) / len(correct) if correct else None


def _mean_sd(values: list[float | None]) -> str:
    present = [value for value in values if value is not None]
    if not present:
        return "-"
    mean = statistics.fmean(present)
    sd = statistics.stdev(present) if len(present) > 1 else 0.0
    return f"{mean:.1%} ± {sd:.1%}"


def score_runs(
    glossary_dir: Path,
    sheet_dir: Path,
    run_ids: list[str],
    resolver: Resolver,
    compare: tuple[str, str] | None = None,
) -> str:
    """The score report of these runs against the sheet's labels, as text."""
    meta = json.loads((sheet_dir / "meta.json").read_text(encoding="utf-8"))
    base_id, reference_ids = meta["base_run"], meta["references"]
    references = load_isolated_runs(glossary_dir, reference_ids)
    scored = load_isolated_runs(glossary_dir, run_ids)
    check_same_base(scored, base_id)
    steps, _ = steps_of_base(glossary_dir, base_id)
    others = [run for run in scored if run.store.run_id not in reference_ids]
    decisions = build_decisions(references + others, steps, resolver)
    verdicts = latest_verdicts(sheet_dir)
    labels = labels_of(decisions, reference_ids, verdicts)
    by_id = {decision.id: decision for decision in decisions}
    configurations: dict[str, Configuration] = {}
    for run in scored:
        configurations.setdefault(configuration_name(run), Configuration(configuration_name(run)))
        configurations[configuration_name(run)].runs.append(run)

    def correct(run: LoadedRun, decision_ids: list[str]) -> list[bool]:
        answers = {d: by_id[d].answers.get(run.store.run_id) for d in decision_ids}
        return [labels[d].matches(answers[d]) for d in decision_ids]

    confirmed = [d for d, label in labels.items() if label.source in CONFIRMED]
    provisional = [d for d, label in labels.items() if label.source == "provisional"]
    sources = Counter(label.source for label in labels.values())
    unlabelled = len(decisions) - len(labels)
    lines = [
        f"sheet {meta['sheet_id']}: base {base_id}; references {', '.join(reference_ids)}",
        f"decisions {len(decisions)}: labelled by verdict {sources.get('verdict', 0)}, 3-0 "
        f"{sources.get('3-0', 0)}, provisional 2-1 {sources.get('provisional', 0)}; "
        f"no label (split, no verdict) {unlabelled}",
        "",
        "## Accuracy on confirmed labels (verdict or 3-0), mean ± SD over repeats",
        "configuration | runs | " + " | ".join(KINDS) + " | all | provisional 2-1 | cost/run",
    ]
    for configuration in configurations.values():
        cells = []
        for kind in KINDS:
            ids = [d for d in confirmed if by_id[d].kind == kind]
            cells.append(_mean_sd([_accuracy(correct(run, ids)) for run in configuration.runs]))
        overall = _mean_sd([_accuracy(correct(run, confirmed)) for run in configuration.runs])
        tentative = _mean_sd([_accuracy(correct(run, provisional)) for run in configuration.runs])
        costs = [usage_totals(run.records).get("cost_usd", 0) for run in configuration.runs]
        lines.append(
            f"{configuration.name} | {len(configuration.runs)} | " + " | ".join(cells)
            + f" | {overall} | {tentative} | ${statistics.fmean(costs):.5f}"
        )  # fmt: skip
    lines += ["", "## Sibling rule (a reference's family scored where the other two agree)"]
    reference_families = {
        run.store.run_id: family(run.run["settings"]["passes"]["names"]["model"])
        for run in references
    }
    for configuration in configurations.values():
        model = configuration.runs[0].run["settings"]["passes"]["names"]["model"]
        siblings = [r for r, f in reference_families.items() if f == family(model)]
        for sibling in siblings:
            if sibling in [run.store.run_id for run in configuration.runs]:
                continue  # the reference itself
            rest = [r for r in reference_ids if r != sibling]
            ids = [
                d
                for d in confirmed
                if all(labels[d].matches(by_id[d].answers.get(r)) for r in rest)
            ]
            score = _mean_sd([_accuracy(correct(run, ids)) for run in configuration.runs])
            lines.append(
                f"{configuration.name}: sibling of {sibling}; on {len(ids)} decisions where "
                f"the other two references match the label: {score}"
            )
    lines += ["", "## The majority against her verdicts"]
    for group in ("2-1", "3-0"):
        pairs = []
        for decision_id, verdict in verdicts.items():
            decision = by_id.get(decision_id)
            if decision is None:
                continue
            found, majority = agreement([decision.answers.get(r) for r in reference_ids])
            if found == group:
                label = Label("verdict", verdict.get("answer"), verdict.get("other"))
                pairs.append(label.matches(majority))
        if pairs:
            lines.append(
                f"{group}: the references' {'majority' if group == '2-1' else 'answer'} matched "
                f"her verdict in {sum(pairs)} of {len(pairs)} ({sum(pairs) / len(pairs):.0%})"
            )
        else:
            lines.append(f"{group}: no verdicts yet")
    if compare is None and len(configurations) == 2:
        compare = tuple(configurations)  # type: ignore[assignment]
    if compare is not None:
        first, second = (_find(configurations, name) for name in compare)
        ids = confirmed
        a = _majority_correct(first, ids, correct)
        b = _majority_correct(second, ids, correct)
        only_first, only_second, p_value = mcnemar(a, b)
        lines += [
            "",
            "## McNemar (paired, per-decision correctness on confirmed labels)",
            f"{first.name}: {sum(a)}/{len(a)}; {second.name}: {sum(b)}/{len(b)}",
            f"only the first right {only_first}, only the second right {only_second}; "
            f"exact two-sided p = {p_value:.4f}",
        ]
    return "\n".join(lines)


def _find(configurations: dict[str, Configuration], name: str) -> Configuration:
    found = [c for key, c in configurations.items() if name == key or name in key]
    if len(found) != 1:
        raise SystemExit(f"--compare {name!r} matches {len(found)} configurations")
    return found[0]


def _majority_correct(configuration: Configuration, ids: list[str], correct) -> list[bool]:
    """Per decision: right in most of the configuration's repeats (ties count as wrong)."""
    per_run = [correct(run, ids) for run in configuration.runs]
    return [sum(column) * 2 > len(per_run) for column in zip(*per_run, strict=True)]
