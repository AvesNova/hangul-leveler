"""The first calls of an isolated run's pass as one OpenRouter batch job (docs/glossary.md
sections 11, 12 and 13.4; https://openrouter.ai/docs/guides/features/batch-api).

    POST /batches                  {endpoint, model, provider, requests: [{custom_id, body}]}
    GET  /batches/{id}             status, request_counts, usage (cost for the whole batch)
    GET  /batches/{id}/results     {data: [{custom_id, response: {status_code, body}, error}],
                                    has_more, next_cursor}, in no particular order

A job is kept in the run's batches.json as soon as it is submitted, so a resume polls it
instead of submitting again; its results are kept whole in batch-<id>.jsonl. A request the
batch answered with an error, or did not answer (an expired or cancelled job), is called
synchronously. A job that failed as a whole stops the run; a resume submits a new one.
Repairs and full retries are synchronous calls (section 13.4 says why).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable

from leveler.books.annotation.run import (
    BATCH_PRICE_FACTOR,
    BatchAnswer,
    Budget,
    Pass,
    PreparedStep,
)
from leveler.books.annotation.store import RunStore, now
from leveler.rewrite.providers import ProviderError, parse_chat_completion

ENDPOINT = "/v1/chat/completions"
FINISHED = ("completed", "expired", "cancelled")  # results (all, or some) can be collected
TERMINAL = (*FINISHED, "failed")
POLL_FIRST = 15.0  # seconds before the first status check
POLL_FACTOR = 1.5  # each wait this much longer than the last
POLL_MAX = 300.0  # at most this long between checks
RESULTS_PAGE = 500


class OpenRouterBatch:
    """Submits, polls and collects one batch job per pass of an isolated run."""

    def __init__(
        self,
        store: RunStore,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.store = store
        self.sleep = sleep
        self.log = log
        self.clock = clock

    def first_answers(
        self, one_pass: Pass, requests: dict[str, PreparedStep], budget: Budget
    ) -> dict[str, BatchAnswer]:
        name = one_pass.task.name
        provider = one_pass.provider
        jobs = self.store.batches().get(name, [])
        job = jobs[-1] if jobs and jobs[-1]["status"] != "failed" else None
        if job is None:
            job = self._submit(one_pass, requests, budget)
        if job["status"] not in TERMINAL:
            job = self._poll(name, job, provider)
        if job["status"] == "failed":
            raise ProviderError(
                f"batch {job['id']} failed: {job.get('error')}; a resume submits a new batch",
                retryable=False,
            )
        rows = self._results(name, job, provider)
        answers = {}
        for row in rows:
            custom_id = row.get("custom_id")
            if custom_id in requests:
                answers[custom_id] = _answer(job["id"], row, provider.model)
        missing = [custom_id for custom_id in requests if custom_id not in answers]
        if missing:
            self.log(f"{name} batch {job['id']} ({job['status']}): no result for {missing}")
            for custom_id in missing:
                answers[custom_id] = BatchAnswer(job["id"], custom_id, error="no result")
        return answers

    def _save(self, name: str, job: dict) -> None:
        batches = self.store.batches()
        jobs = batches.setdefault(name, [])
        if jobs and jobs[-1]["id"] == job["id"]:
            jobs[-1] = job
        else:
            jobs.append(job)
        self.store.write_batches(batches)

    def _submit(self, one_pass: Pass, requests: dict[str, PreparedStep], budget: Budget) -> dict:
        name = one_pass.task.name
        provider = one_pass.provider
        expected = BATCH_PRICE_FACTOR * sum(
            one_pass.prices.cost(prepared.estimated_input_tokens, budget.output_guess())
            for prepared in requests.values()
        )
        budget.check_cost(expected, f"the {name} batch of {len(requests)} requests")
        routing: dict = {}
        items = []
        for custom_id, prepared in requests.items():
            messages = [{"role": "user", "content": prepared.user_message}]
            body, routing = provider.batch_request(
                one_pass.task.system_prompt, messages, **one_pass.params
            )
            items.append({"custom_id": custom_id, "body": body})
        # scalar fields first: OpenRouter reads the body as a stream and refuses `requests` first
        payload: dict = {"endpoint": ENDPOINT, "model": provider.model}
        if routing:
            payload["provider"] = routing
        payload["requests"] = items
        created = provider.http("POST", "/batches", payload)
        job = {
            "id": created["id"],
            "submitted": now(),
            "model": provider.model,
            "custom_ids": list(requests),
            "estimated_cost_usd": round(expected, 6),
            **_status(created),
        }
        self._save(name, job)
        self.log(f"{name} batch {job['id']}: submitted {len(items)} requests")
        return job

    def _poll(self, name: str, job: dict, provider) -> dict:
        """Wait for the job to end, checking its status with growing pauses."""
        started = self.clock()
        wait = POLL_FIRST
        last = None
        while job["status"] not in TERMINAL:
            self.sleep(wait)
            wait = min(wait * POLL_FACTOR, POLL_MAX)
            try:
                current = provider.http("GET", f"/batches/{job['id']}")
            except ProviderError as error:
                if not error.retryable:
                    raise
                self.log(f"{name} batch {job['id']}: status check failed ({error}); waiting")
                continue
            job = {**job, **_status(current)}
            self._save(name, job)
            counts = job["request_counts"]
            progress = (
                f"{job['status']}, {counts.get('completed', 0)}/{counts.get('total', 0)} done, "
                f"{counts.get('failed', 0)} failed"
            )
            if progress != last:
                minutes = (self.clock() - started) / 60
                self.log(f"{name} batch {job['id']}: {progress} ({minutes:.1f} min)")
                last = progress
        return job

    def _results(self, name: str, job: dict, provider) -> list[dict]:
        """Every result row of a finished job: from batch-<id>.jsonl once collected."""
        path = self.store.directory / f"batch-{job['id']}.jsonl"
        if job.get("collected") and path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            return [json.loads(line) for line in lines if line.strip()]
        rows: list[dict] = []
        cursor = None
        while True:
            query = f"?limit={RESULTS_PAGE}" + (f"&cursor={cursor}" if cursor else "")
            page = provider.http("GET", f"/batches/{job['id']}/results{query}")
            rows += page.get("data") or []
            cursor = page.get("next_cursor")
            if not page.get("has_more") or not cursor:
                break
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        path.write_text(text, encoding="utf-8")
        self._save(name, {**job, "collected": now()})
        return rows


def _status(batch: dict) -> dict:
    return {
        "status": batch.get("status"),
        "request_counts": batch.get("request_counts") or {},
        "usage": batch.get("usage"),
        "error": batch.get("error"),
    }


def _answer(batch_id: str, row: dict, model: str) -> BatchAnswer:
    custom_id = row["custom_id"]
    error = row.get("error")
    response = row.get("response")
    if error or not response:
        detail = f"{error.get('type')}: {error.get('message')}" if error else "no response"
        return BatchAnswer(batch_id, custom_id, error=detail)
    if response.get("status_code") != 200:
        return BatchAnswer(batch_id, custom_id, error=f"status {response.get('status_code')}")
    try:
        completion = parse_chat_completion(response.get("body") or {}, model)
    except ProviderError as failure:
        return BatchAnswer(batch_id, custom_id, error=str(failure))
    if completion.request_id is None:
        completion.request_id = response.get("request_id")
    return BatchAnswer(batch_id, custom_id, completion=completion)
