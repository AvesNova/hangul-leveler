"""The run report (docs/glossary.md section 3.1, monitoring): what the run cost and how
reliable the calls were, so a change of host, model or behaviour shows. Times are in KST."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta, timezone

from leveler.books.glossary.acceptance import acceptance_line
from leveler.books.glossary.recall_prompt import VERDICTS
from leveler.books.glossary.store import RunStore

KST = timezone(timedelta(hours=9))


def kst(timestamp: str | None) -> str:
    """A UTC timestamp of the logs as KST."""
    if not timestamp:
        return "-"
    moment = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    return moment.astimezone(KST).strftime("%Y-%m-%d %H:%M KST")


def _sum(attempts: list[dict], name: str) -> float:
    return sum(attempt.get(name) or 0 for attempt in attempts)


def _thinking(attempts: list[dict]) -> int | None:
    """The thinking tokens the replies among `attempts` reported; None when none reported any
    count (which is not the same as 0)."""
    counts = [attempt["reasoning_tokens"] for attempt in attempts if "reply" in attempt]
    reported = [count for count in counts if count is not None]
    return sum(reported) if reported else None


def _thinking_total(attempts: list[dict]) -> str:
    """`_thinking` in words, with how many replies did not report theirs."""
    total = _thinking(attempts)
    if total is None:
        return "not reported"
    replies = [attempt for attempt in attempts if "reply" in attempt]
    silent = sum(reply["reasoning_tokens"] is None for reply in replies)
    return f"{total}, not reported by {silent} of {len(replies)} replies" if silent else f"{total}"


def format_report(store: RunStore) -> str:
    """The terms pass's report, then the recall check's and the ambiguity pass's when the run
    has them."""
    report = _terms_report(store)
    if store.recall_records():
        report += "\n\n" + format_recall_report(store)
    if store.ambiguity_records():
        report += "\n\n" + format_ambiguity_report(store)
    return report


def format_recall_report(store: RunStore) -> str:
    """The recall check: rounds, forms judged by verdict, terms added, and its own cost (apart
    from the terms pass's)."""
    run, records = store.run(), store.recall_records()
    recall = run.get("recall", {})
    attempts = [attempt for record in records for attempt in record["attempts"]]
    ok = [record for record in records if record["status"] == "ok"]
    verdicts = Counter(verdict["is"] for record in ok for verdict in record["verdicts"])
    added = sum(len(record["accepted"]) for record in ok)
    billed = sum(attempt.get("cost_source") == "billed" for attempt in attempts)
    statuses = Counter(attempt["status"] for attempt in attempts)
    dropped = Counter(
        problem.split(": ", 1)[1] for record in records for problem in record["problems"]
    )
    return "\n".join(
        [
            f"Recall check of run {run['run_id']}: started {kst(recall.get('started'))}, "
            f"updated {kst(recall.get('updated'))}",
            f"started with model {recall.get('model')}; settings {recall.get('settings')}; "
            f"prompt {recall.get('prompt_version')}",
            f"rounds: {len({record['round'] for record in records})}; batches recorded: "
            f"{len(records)}; failed: {len(records) - len(ok)}",
            *([f"stopped early: {recall['stopped']}"] if recall.get("stopped") else []),
            f"forms judged: {sum(verdicts.values())} ("
            + ", ".join(f"{kind} x{verdicts[kind]}" for kind in VERDICTS)
            + f"); terms added: {added}",
            "dropped items: "
            + (
                ", ".join(f"{reason} x{count}" for reason, count in dropped.most_common()) or "none"
            ),
            f"cost: ${_sum(attempts, 'cost_usd'):.4f} ({billed} of {len(attempts)} calls billed)",
            f"calls: {len(attempts)}; cut off {statuses['cut_off']}, "
            f"unparseable {statuses['parse_error']}, errors {statuses['error']}",
        ]
    )


def format_ambiguity_report(store: RunStore) -> str:
    """The ambiguity pass: items by kind, the answers and decisions, drops, cost, tokens."""
    run, records = store.run(), store.ambiguity_records()
    ambiguity = run.get("ambiguity", {})
    attempts = [attempt for record in records for attempt in record["attempts"]]
    failed = [
        (record["step"], record["batch"]) for record in records if record["status"] == "failed"
    ]
    items = Counter(item["kind"] for record in records for item in record["items"])
    choices = Counter()
    for record in records:
        choices.update(record["choices"])
    accepted = [item for record in records for item in record["accepted"]]
    decisions = Counter(
        item["problem"] if item["kind"] == "word" else f"term {item['use']}" for item in accepted
    )
    unanswered = sum(record["unanswered"] for record in records)
    billed = sum(attempt.get("cost_source") == "billed" for attempt in attempts)
    statuses = Counter(attempt["status"] for attempt in attempts)
    hosts = Counter(attempt.get("provider") or "?" for attempt in attempts if "reply" in attempt)
    dropped = Counter(
        problem.rsplit(": ", 1)[1] for record in records for problem in record["problems"]
    )
    return "\n".join(
        [
            f"Ambiguity pass of run {run['run_id']}: started {kst(ambiguity.get('started'))}, "
            f"updated {kst(ambiguity.get('updated'))}",
            f"model {ambiguity.get('model')}; settings {ambiguity.get('settings')}; "
            f"prompt {ambiguity.get('prompt_version')}",
            f"batches recorded: {len(records)}; failed: {len(failed)} {failed or ''}".rstrip(),
            *([f"stopped early: {ambiguity['stopped']}"] if ambiguity.get("stopped") else []),
            "items: "
            + (", ".join(f"{kind} x{count}" for kind, count in items.most_common()) or "none"),
            f"answers: A {choices['A']}, B {choices['B']}, neither {choices['neither']}; "
            f"unanswered {unanswered}",
            "decisions: "
            + (", ".join(f"{name} x{count}" for name, count in decisions.most_common()) or "none"),
            "dropped answers: "
            + (
                ", ".join(f"{reason} x{count}" for reason, count in dropped.most_common()) or "none"
            ),
            f"cost: ${_sum(attempts, 'cost_usd'):.4f} ({billed} of {len(attempts)} calls billed)",
            f"tokens: input {_sum(attempts, 'input_tokens'):.0f} "
            f"(cached {_sum(attempts, 'cached_input_tokens'):.0f}), "
            f"output {_sum(attempts, 'output_tokens'):.0f} "
            f"(thinking {_thinking_total(attempts)})",
            f"calls: {len(attempts)}; cut off {statuses['cut_off']}, "
            f"unparseable {statuses['parse_error']}, errors {statuses['error']}",
            "hosts: "
            + (", ".join(f"{host} x{count}" for host, count in hosts.most_common()) or "-"),
        ]
    )


def _terms_report(store: RunStore) -> str:
    run, records = store.run(), store.records()
    attempts = [attempt for record in records for attempt in record["attempts"]]
    # a step failed and asked again has two records: it counts once, by its latest
    latest = {record["step"]: record for record in records}
    failed = [step for step, record in latest.items() if record["status"] == "failed"]
    characters = sum(record["characters"] for record in records if record["status"] == "ok")
    accepted = [item for record in records for item in record["accepted"]]
    added = Counter(item["kind"] for item in accepted)
    new_count = sum(added[kind] for kind in ("name", "invented", "title", "alias"))
    billed = sum(attempt.get("cost_source") == "billed" for attempt in attempts)
    statuses = Counter(attempt["status"] for attempt in attempts)
    hosts = Counter(attempt.get("provider") or "?" for attempt in attempts if "reply" in attempt)
    dropped = Counter(
        problem.split(": ", 1)[1] for record in records for problem in record["problems"]
    )
    warnings = Counter()
    for record in records:
        warnings.update(record["warnings"])
    # the model that answered and the prompt, per successful step: a run may change them
    made = Counter(
        (record["attempts"][-1]["model"], record["prompt_version"])
        for record in records
        if record["status"] == "ok"
    )
    lines = [
        f"Glossary run {run['run_id']} ({run['book']})",
        f"started {kst(run['started'])}, updated {kst(run.get('updated'))}",
        f"started with model {run['model']}; settings {run['settings']}; "
        f"prompt {run['prompt_version']}",
        "steps made by: "
        + (
            ", ".join(f"{model} with {prompt} x{count}" for (model, prompt), count in made.items())
            or "-"
        ),
        f"code {run['code']['commit']}{' (dirty)' if run['code']['dirty'] else ''}",
        "",
        f"steps recorded: {len(latest)}; failed: {len(failed)} {failed or ''}".rstrip(),
    ]
    if run.get("stopped"):
        lines.append(f"stopped early: {run['stopped']}")
    lines.append(
        acceptance_line(run["acceptance"])
        if run.get("acceptance")
        else "acceptance: not judged (the run covers no whole chapter yet, was stopped, or was "
        "made before runs were judged)"
    )
    lines += [
        f"cost: ${_sum(attempts, 'cost_usd'):.4f} ({billed} of {len(attempts)} calls billed)",
        f"tokens: input {_sum(attempts, 'input_tokens'):.0f} "
        f"(cached {_sum(attempts, 'cached_input_tokens'):.0f}), "
        f"output {_sum(attempts, 'output_tokens'):.0f} "
        f"(thinking {_thinking_total(attempts)})",
        f"calls: {len(attempts)}; retried steps: "
        f"{sum(len(record['attempts']) > 1 for record in records)} "
        f"(cut in parts: {sum(record.get('parts', 0) > 0 for record in records)}); "
        f"cut off {statuses['cut_off']}, unparseable {statuses['parse_error']}, "
        f"errors {statuses['error']}",
        "hosts: " + (", ".join(f"{host} x{count}" for host, count in hosts.most_common()) or "-"),
        f"terms listed: {new_count} ({added['name']} names, {added['invented']} invented, "
        f"{added['title']} titles, {added['alias']} aliases), {added['update']} updates; "
        "per 1,000 characters: " + (f"{new_count * 1000 / characters:.2f}" if characters else "-"),
        "dropped items: "
        + (", ".join(f"{reason} x{count}" for reason, count in dropped.most_common()) or "none"),
        "length and language warnings: "
        + (", ".join(f"{name} x{count}" for name, count in warnings.items()) or "none"),
        "",
        "step chapter chars status  thinking  cost      seconds host / new items",
    ]
    for record in records:
        last = record["attempts"][-1]
        step_attempts = record["attempts"]
        host = last.get("provider") or "?"
        thinking = _thinking(step_attempts)
        lines.append(
            f"{record['step']:>4} {record['chapter']:>7} {record['characters']:>5} "
            f"{record['status']:<7} {'-' if thinking is None else thinking:>8}  "
            f"${_sum(step_attempts, 'cost_usd'):<8.4f} "
            f"{_sum(step_attempts, 'latency_ms') / 1000:>7.1f} {host} / {len(record['accepted'])}"
        )
    return "\n".join(lines)
