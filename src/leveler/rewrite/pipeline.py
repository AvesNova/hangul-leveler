"""The rewrite loop: for each chunk, call the model under one condition, check
every attempt, pick the best, log everything.

  level-only / plan   one attempt
  feedback            one plan attempt, then up to `rounds` revisions, each sent
                      the verdict on the previous one; stops at the first
                      accepted attempt. The best-scoring attempt is kept.
  best-of-n           `samples` independent plan attempts; best score kept.

A chunk whose model calls all failed (exception) gets no chunk record, so a
rerun on the same run directory tries it again.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .check import Criteria, Verdict, check
from .chunking import Chunk
from .plan import ChunkPlan, Plans, TextScorer
from .prompts import (
    BEST_OF_N,
    FEEDBACK,
    clean_output,
    feedback_message,
    prompt_hash,
    system_prompt,
    user_message,
)
from .providers import Provider
from .runlog import RunLog

USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


@dataclass
class Settings:
    condition: str
    level_n: int
    criteria: Criteria = field(default_factory=Criteria)
    rounds: int = 3  # feedback rounds after the first attempt
    samples: int = 4  # best-of-n
    params: dict = field(default_factory=dict)  # passed to provider.complete


@dataclass
class Attempt:
    record: dict
    verdict: Verdict | None
    output: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Pipeline:
    def __init__(
        self,
        provider: Provider,
        scorer: TextScorer,
        plans: Plans,
        settings: Settings,
        log: RunLog,
        progress: Callable[[str], None] | None = None,
    ):
        self.provider = provider
        self.scorer = scorer
        self.plans = plans
        self.settings = settings
        self.log = log
        self.system = system_prompt(settings.level_n)
        self.progress = progress or (lambda msg: print(msg, file=sys.stderr))

    # --- one model call ---------------------------------------------------------

    def _attempt(
        self, chunk: Chunk, plan: ChunkPlan, messages: list[dict], n: int, round_: int, sample: int
    ) -> Attempt:
        s = self.settings
        record = {
            "chunk_id": chunk.id,
            "chunk_index": chunk.index,
            "condition": s.condition,
            "attempt": n,
            "round": round_,
            "sample": sample,
            "prompt_hash": prompt_hash(self.system, messages),
            "provider": self.provider.name,
            "model": self.provider.model,
            "time": _now(),
        }
        if len(messages) > 1:  # a feedback round: log what the model was told
            record["feedback"] = messages[-1]["content"]
        t0 = time.perf_counter()
        try:
            comp = self.provider.complete(self.system, messages, **s.params)
        except Exception as e:  # network, rate limit, refusal raised by the SDK ...
            record.update(latency_s=round(time.perf_counter() - t0, 3), error=repr(e))
            self.log.log_attempt(record)
            return Attempt(record, None, "")
        latency = time.perf_counter() - t0
        output = clean_output(comp.text)
        verdict = check(output, plan, self.scorer, self.plans.allowed, s.criteria)
        record.update(
            served_model=comp.model,
            stop_reason=comp.stop_reason,
            request_id=comp.request_id,
            raw_output=comp.text,
            output=output,
            accepted=verdict.accepted,
            score=verdict.score,
            verdict=verdict.to_json(),
            usage=comp.usage,
            latency_s=round(latency, 3),
        )
        self.log.log_attempt(record)
        return Attempt(record, verdict, output)

    # --- one chunk --------------------------------------------------------------

    def run_chunk(self, chunk: Chunk, plan: ChunkPlan) -> dict | None:
        s = self.settings
        first = [{"role": "user", "content": user_message(s.condition, chunk.text, plan)}]
        attempts: list[Attempt] = []
        if s.condition == BEST_OF_N:
            for i in range(s.samples):
                attempts.append(self._attempt(chunk, plan, first, i, 0, i))
        elif s.condition == FEEDBACK:
            messages = list(first)
            for r in range(s.rounds + 1):
                a = self._attempt(chunk, plan, messages, r, r, 0)
                attempts.append(a)
                if a.verdict is None or a.verdict.accepted or r == s.rounds:
                    break
                messages = messages + [
                    {"role": "assistant", "content": a.output},
                    {"role": "user", "content": feedback_message(a.verdict, plan, s.criteria)},
                ]
        else:
            attempts.append(self._attempt(chunk, plan, first, 0, 0, 0))

        usage = {k: sum(a.record.get("usage", {}).get(k, 0) for a in attempts) for k in USAGE_KEYS}
        scored = [a for a in attempts if a.verdict is not None]
        if not scored:
            self.progress(f"{chunk.id}: every model call failed; rerun to retry")
            return None
        best = max(scored, key=lambda a: a.verdict.score)  # first one wins ties
        v = best.verdict
        record = {
            "chunk_id": chunk.id,
            "chunk_index": chunk.index,
            "condition": s.condition,
            "attempts": len(attempts),
            "errors": len(attempts) - len(scored),
            "chosen_attempt": best.record["attempt"],
            "accepted": v.accepted,
            "score": v.score,
            "coverage": v.coverage,
            "raw_coverage": v.raw_coverage,
            "baseline_coverage": plan.baseline_coverage,
            "length_ratio": v.length_ratio,
            "missing": v.missing,
            "failed": v.failed,
            "usage": usage,
            "latency_s": round(sum(a.record.get("latency_s", 0) for a in attempts), 3),
            "output": best.output,
            "time": _now(),
        }
        self.log.log_chunk(record)
        mark = "ok " if v.accepted else "NO "
        self.progress(
            f"{chunk.id}: {mark} coverage {plan.baseline_coverage:.1%} -> {v.coverage:.1%}, "
            f"length x{v.length_ratio:.2f}, {len(attempts)} attempt(s)"
            + (f", failed: {', '.join(v.failed)}" if v.failed else "")
        )
        return record

    # --- whole run ----------------------------------------------------------------

    def run(self, chunks: list[Chunk], separator: str, limit: int | None = None) -> dict:
        done = self.log.chunks()
        by_id = {p.chunk_id: p for p in self.plans.chunks}
        todo = [c for c in chunks if c.id not in done]
        skipped = len(chunks) - len(todo)
        if skipped:
            self.progress(f"resuming: {skipped} of {len(chunks)} chunks already done")
        if limit is not None:
            todo = todo[:limit]

        def write() -> None:
            texts = [done[c.id]["output"] if c.id in done else c.text for c in chunks]
            self.log.write_output(texts, separator)

        write()
        for c in todo:
            rec = self.run_chunk(c, by_id[c.id])
            if rec:
                done[c.id] = rec
                write()
        return {
            "chunks": len(chunks),
            "done": sum(c.id in done for c in chunks),
            "accepted": sum(done[c.id]["accepted"] for c in chunks if c.id in done),
        }
