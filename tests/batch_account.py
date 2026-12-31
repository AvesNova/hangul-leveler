"""An account of the Message Batches API without a network: the real SDK client on a transport that
keeps the batches it is sent and answers as the API is documented to."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pytest

from leveler.rewrite.providers import AnthropicProvider

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

MODEL = "claude-haiku-5-5"
USAGE = {"input_tokens": 1000, "output_tokens": 2000}
COST = (1000 * 0.10 + 2000 * 0.50) / 1e6 / 2  # US dollars of a reply with USAGE in a batch
ERRORED, EXPIRED = "errored", "expired"  # what `reply` may return instead of a text


class Killed(BaseException):
    """The process is stopped here."""


@dataclass
class Account:
    """`reply(body)` gives the text of the reply to one request, or how it ended without one."""

    reply: Callable[[dict], str]
    looks: int = 1  # how often a batch is found under way before it has ended
    batches: list[dict] = field(default_factory=list)  # as created: id, created, requests, looks
    on_submission: Callable[[], None] = lambda: None  # may raise: the batch is made, no answer
    before_submission: Callable[[], None] = lambda: None  # may raise: no batch is made
    on_look: Callable[[], None] = lambda: None
    archived: bool = False
    unlisted: int = 0  # how many listings still leave out the newest batch
    results: Callable[[list[dict]], list[dict]] = lambda results: results  # what is handed out
    asked: list[str] = field(default_factory=list)  # "GET /v1/messages/batches/batch_1", ...
    slept: int = 0

    @property
    def sent(self) -> list[int]:
        """The number of calls of each batch."""
        return [len(batch["requests"]) for batch in self.batches]

    @property
    def requests(self) -> list[dict]:
        return [request for batch in self.batches for request in batch["requests"]]

    def provider(self, settings) -> AnthropicProvider:
        client = anthropic.Anthropic(
            api_key="test",
            max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(self._answer)),
        )
        return AnthropicProvider(settings.model, client=client, sleep=self._sleep)

    def _sleep(self, _seconds: float) -> None:
        self.slept += 1

    def add(self, requests: list[dict], created: datetime | None = None) -> None:
        self.batches.append(
            {
                "id": f"batch_{len(self.batches) + 1}",
                "created": created or datetime.now(UTC),
                "requests": requests,
                "looks": self.looks,
            }
        )

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        self.asked.append(f"{request.method} {path}")
        if request.method == "POST":
            self.before_submission()
            self.add(json.loads(request.content)["requests"])
            self.on_submission()
            return httpx2.Response(200, json=self._state(self.batches[-1]))
        if path.endswith("/batches"):
            listed = self.batches[:-1] if self.unlisted > 0 else self.batches
            self.unlisted -= 1
            newest_first = [self._state(batch) for batch in reversed(listed)]
            page = {"data": newest_first, "has_more": False, "first_id": None, "last_id": None}
            return httpx2.Response(200, json=page)
        id, _, results = path.partition("/batches/")[2].partition("/")
        batch = next(batch for batch in self.batches if batch["id"] == id)
        if results:
            handed_out = self.results([self._result(r) for r in reversed(batch["requests"])])
            return httpx2.Response(200, content="\n".join(map(json.dumps, handed_out)))
        self.on_look()
        state = self._state(batch)
        batch["looks"] -= 1
        return httpx2.Response(200, json=state)

    def _state(self, batch: dict) -> dict:
        ended = batch["looks"] <= 0
        counts = dict.fromkeys(("processing", "succeeded", "errored", "expired", "canceled"), 0)
        for request in batch["requests"]:
            counts[self._result(request)["result"]["type"] if ended else "processing"] += 1
        created = batch["created"]
        return {
            "id": batch["id"],
            "type": "message_batch",
            "processing_status": "ended" if ended else "in_progress",
            "request_counts": counts,
            "created_at": created.isoformat(),
            "expires_at": (created + timedelta(days=1)).isoformat(),
            "ended_at": created.isoformat() if ended else None,
            "archived_at": created.isoformat() if self.archived else None,
            "cancel_initiated_at": None,
            "results_url": f"https://api.anthropic.com/v1/messages/batches/{batch['id']}/results"
            if ended
            else None,
        }

    def _result(self, request: dict) -> dict:
        text = self.reply(request["params"])
        if text == ERRORED:
            error = {"type": "invalid_request_error", "message": "no"}
            error = {"type": "error", "error": error, "request_id": None}
            result = {"type": "errored", "error": error}
        elif text == EXPIRED:
            result = {"type": "expired"}
        else:
            message = {
                "id": "msg_1", "type": "message", "role": "assistant", "model": MODEL,
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                "stop_sequence": None, "usage": USAGE,
            }  # fmt: skip
            result = {"type": "succeeded", "message": message}
        return {"custom_id": request["custom_id"], "result": result}
