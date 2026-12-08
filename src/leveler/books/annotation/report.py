"""The per-run report (docs/glossary.md sections 10, 12 and 15): what the run cost and how
reliable the replies were, with warnings. Tasks add their own lines."""

from __future__ import annotations

from collections import Counter

COST_WARNING_RATIO = 1.5  # billed cost above this multiple of the estimate is a warning


def usage_totals(records: list[dict]) -> dict:
    """Token, cost and reliability counts over the records' own attempts (copied records are
    counted: they are part of the run's result, though paid for by the base run)."""
    totals = Counter()
    for record in records:
        totals["steps"] += 1
        totals[f"status_{record['status']}"] += 1
        totals["copied"] += bool(record.get("copied_from"))
        totals["unanswered"] += len(record.get("unanswered", []))
        totals["misaligned"] += len(record.get("misaligned", []))
        totals["dropped"] += len(record.get("dropped", []))
        for attempt in record.get("attempts", []):
            totals["attempts"] += 1
            totals[f"attempts_{attempt['kind']}"] += 1
            totals["errors"] += "error" in attempt
            totals["network_retries"] += len(attempt.get("network_errors", []))
            totals["cut_off"] += bool(attempt.get("cut_off"))
            for name in (
                "input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "cost_usd",
                "latency_ms",
            ):
                totals[name] += attempt.get(name) or 0
            totals["billed_attempts"] += attempt.get("cost_source") == "billed"
    return dict(totals)


def run_summary(run: dict, records: list[dict]) -> list[str]:
    """The shared report lines and warnings."""
    totals = usage_totals(records)
    settings = run.get("settings", {})
    lines = [
        f"run {run.get('run_id')}  task {run.get('task')}  "
        f"prompt {run.get('prompt', {}).get('version')}",
        f"model {settings.get('model')} via {settings.get('provider')} "
        f"(order {settings.get('provider_order') or 'not pinned'}), "
        f"reasoning {settings.get('reasoning_effort')}, occurrences {settings.get('occurrences')}, "
        f"step size {settings.get('step_characters')}",
        f"steps {totals.get('steps', 0)}: ok {totals.get('status_ok', 0)}, "
        f"failed {totals.get('status_failed', 0)}, copied from the base run "
        f"{totals.get('copied', 0)}",
        f"calls {totals.get('attempts', 0)}: first {totals.get('attempts_first', 0)}, "
        f"full retries {totals.get('attempts_full_retry', 0)}, "
        f"repairs {totals.get('attempts_repair', 0)}; network retries "
        f"{totals.get('network_retries', 0)}; failed requests {totals.get('errors', 0)}; "
        f"cut off {totals.get('cut_off', 0)}",
        f"tokens: input {totals.get('input_tokens', 0):,} (cached "
        f"{totals.get('cached_input_tokens', 0):,}), output {totals.get('output_tokens', 0):,} "
        f"(reasoning {totals.get('reasoning_tokens', 0):,})",
        f"cost ${totals.get('cost_usd', 0):.5f} ({totals.get('billed_attempts', 0)} of "
        f"{totals.get('attempts', 0)} calls billed by the provider, the rest from the price "
        f"table); seconds per call "
        f"{totals.get('latency_ms', 0) / 1000 / max(totals.get('attempts', 0), 1):.1f}",
        f"unanswered keys {totals.get('unanswered', 0)}, misaligned echoes "
        f"{totals.get('misaligned', 0)}, dropped fields or items {totals.get('dropped', 0)}",
    ]
    warnings = []
    estimate = run.get("estimate_cost_usd")
    if estimate:
        ratio = totals.get("cost_usd", 0) / estimate
        lines.append(f"estimate before reasoning ${estimate:.5f}: billed is {ratio:.1f}x")
        if ratio > COST_WARNING_RATIO:
            warnings.append(f"billed cost is {ratio:.1f}x the estimate")
    if totals.get("cut_off"):
        warnings.append("replies were cut off: the step size may be too large for this model")
    failed = [r["step"] for r in records if r["status"] == "failed"]
    if failed:
        warnings.append(f"failed steps: {failed}")
    outcome = run.get("outcome") or {}
    if outcome.get("degraded"):
        warnings.append("DEGRADED: steps still failed after the automatic re-run")
    if outcome.get("stopped"):
        warnings.append(f"stopped early: {outcome['stopped']}")
    if not settings.get("provider_order") and settings.get("provider") == "openrouter":
        warnings.append("provider not pinned (no --provider-order)")
    return lines + [f"WARNING: {warning}" for warning in warnings]
