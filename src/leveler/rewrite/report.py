"""Summarise one or more run directories, side by side.

Chunk-level numbers (accepted share, coverage, length ratio, attempts per
chunk) come from chunks.jsonl: the chosen attempt of each finished chunk.
Tokens and cost come from attempts.jsonl: every call made, including calls for
chunks that were interrupted and redone.

Cost is an estimate from the PRICES table (USD per million tokens, Anthropic
first-party list prices as of 2026-11). Cache writes are priced at 1.25x
input (5-minute cache). Models not in the table (local models) cost nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from leveler.text.report import pad, width

from .runlog import RunLog

# model -> (input, output, cache read), USD per 1M tokens
PRICES = {
    "claude-fable-5-2": (8.00, 40.00, 0.20),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),  # cache read assumed 0.1x input
}
CACHE_WRITE_FACTOR = 1.25


def attempt_cost(record: dict) -> float | None:
    """USD for one logged attempt; None if the model has no price."""
    if record.get("provider") != "anthropic":
        return 0.0
    model = record.get("served_model") or record.get("model")
    if model not in PRICES:
        return None
    p_in, p_out, p_read = PRICES[model]
    u = record.get("usage") or {}
    return (
        u.get("input_tokens", 0) * p_in
        + u.get("output_tokens", 0) * p_out
        + u.get("cache_read_input_tokens", 0) * p_read
        + u.get("cache_creation_input_tokens", 0) * p_in * CACHE_WRITE_FACTOR
    ) / 1e6


def summarise(run_dir: Path) -> dict:
    log = RunLog(run_dir)
    cfg = log.config()
    chunks = list(log.chunks().values())
    attempts = log.attempts()
    costs = [attempt_cost(a) for a in attempts]

    def m(key: str) -> float | None:
        vals = [c[key] for c in chunks]
        return mean(vals) if vals else None

    return {
        "run": run_dir.name,
        "dir": str(run_dir),
        "condition": cfg["condition"],
        "provider": cfg["provider"],
        "model": cfg["model"],
        "known_model": cfg["known_model"],
        "target_coverage": cfg["criteria"]["target_coverage"],
        "chunks_total": cfg["n_chunks"],
        "chunks_done": len(chunks),
        "accepted_share": (sum(c["accepted"] for c in chunks) / len(chunks)) if chunks else None,
        "baseline_coverage_mean": m("baseline_coverage"),
        "coverage_mean": m("coverage"),
        "coverage_min": min((c["coverage"] for c in chunks), default=None),
        "length_ratio_mean": m("length_ratio"),
        "attempts_per_chunk": m("attempts"),
        "calls": len(attempts),
        "errors": sum("error" in a for a in attempts),
        "input_tokens": sum(a.get("usage", {}).get("input_tokens", 0) for a in attempts),
        "output_tokens": sum(a.get("usage", {}).get("output_tokens", 0) for a in attempts),
        "cache_read_tokens": sum(
            a.get("usage", {}).get("cache_read_input_tokens", 0) for a in attempts
        ),
        "cost_usd": None if any(c is None for c in costs) else sum(costs),
        "latency_s": sum(a.get("latency_s", 0) for a in attempts),
        "failed_checks": _failed_counts(chunks),
    }


def _failed_counts(chunks: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in chunks:
        for f in c["failed"]:
            out[f] = out.get(f, 0) + 1
    return out


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _num(x, fmt: str = "{:.2f}") -> str:
    return "-" if x is None else fmt.format(x)


ROWS = [
    ("condition", lambda s: s["condition"]),
    ("model", lambda s: f"{s['provider']}:{s['model']}"),
    ("known model", lambda s: s["known_model"]),
    ("target coverage", lambda s: _pct(s["target_coverage"])),
    ("chunks done", lambda s: f"{s['chunks_done']}/{s['chunks_total']}"),
    ("accepted", lambda s: _pct(s["accepted_share"])),
    ("baseline coverage", lambda s: _pct(s["baseline_coverage_mean"])),
    ("coverage mean", lambda s: _pct(s["coverage_mean"])),
    ("coverage min", lambda s: _pct(s["coverage_min"])),
    ("length ratio mean", lambda s: _num(s["length_ratio_mean"])),
    ("attempts / chunk", lambda s: _num(s["attempts_per_chunk"])),
    (
        "failed checks",
        lambda s: ", ".join(f"{k} {v}" for k, v in s["failed_checks"].items()) or "-",
    ),
    ("calls (errors)", lambda s: f"{s['calls']} ({s['errors']})"),
    ("tokens in / out", lambda s: f"{s['input_tokens']:,} / {s['output_tokens']:,}"),
    ("cache read tokens", lambda s: f"{s['cache_read_tokens']:,}"),
    ("est. cost", lambda s: "unknown" if s["cost_usd"] is None else f"${s['cost_usd']:.4f}"),
    ("model time", lambda s: f"{s['latency_s']:.1f}s"),
]


def format_report(summaries: list[dict]) -> str:
    cells = [[name] + [f(s) for s in summaries] for name, f in ROWS]
    header = [""] + [s["run"] for s in summaries]
    table = [header] + cells
    widths = [max(width(row[i]) for row in table) for i in range(len(header))]
    return "\n".join(
        "  ".join(pad(cell, widths[i]) for i, cell in enumerate(row)).rstrip() for row in table
    )


def report_json(summaries: list[dict]) -> str:
    return json.dumps(summaries, ensure_ascii=False, indent=2)
