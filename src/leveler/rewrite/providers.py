"""LLM providers behind one small interface.

  provider.complete(system, messages, **params) -> Completion

`messages` is a list of {"role": "user"|"assistant", "content": str}. A
Completion carries the text, token usage, the model that actually answered and
the stop reason, so every attempt can be logged and costed.

  anthropic          official SDK (`uv sync --extra anthropic`); key from
                     ANTHROPIC_API_KEY (or any credential the SDK resolves). Given a
                     `direct_needed` callable it calls through the Message Batches API at half
                     price and calls directly only while that callable says so. A batch
                     submitted by a process that was stopped is collected by the next one
                     (`BatchSlot`). It is also the one `BatchProvider`: many requests that do
                     not depend on each other as one batch (rewrite/paid_batch.py).
  openai-compatible  POST {base_url}/chat/completions with urllib; for Ollama,
                     LM Studio, llama.cpp server, vLLM ... Optional key from
                     OPENAI_API_KEY
  openrouter         the openai-compatible provider pointed at OpenRouter, key from
                     OPENROUTER_API_KEY, with OpenRouter's request extras (routing by
                     settings, no data collection, reasoning effort, usage with billed
                     cost)
  fake               deterministic, for tests and dry runs

A failed request raises `ProviderError` with its `kind` (`FAILURE_KINDS`), and is never asked
again here (the SDK's own retries are off, so nothing is retried twice over): the preparation
decides when to try again (preparation/retry.py).

  free           nothing was paid: no connection, a name not resolved, a connection refused or
                 timed out, HTTP 408, 409, 425, 429 (with its retry-after), 5xx, 529, and any
                 failed request about a batch already submitted (its state, its results)
  possibly_paid  the request was sent and its answer lost: a read timeout, the connection
                 broken while the reply came (a direct call, or a batch's submission), or a
                 streamed reply ended by an overloaded, API or rate-limit `error` event
  permanent      the request itself is refused: 400 (a billing or credit error among them),
                 401, 403, 404 (an unknown model), 413, any other status
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable

from leveler.errors import Refusal

# US dollars per million tokens: input, output, cache read, 5-minute cache write.
# Haiku 5.5's rate is for prompts of at most 100K tokens; a call with a longer prompt costs
# `LONG_PROMPT_FACTOR` times as much, input and output.
# A 1-hour cache write costs twice the input price.
ANTHROPIC_PRICES = {
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}


LONG_PROMPT_TOKENS = {"claude-haiku-5-5": 100_000}
LONG_PROMPT_FACTOR = 5


BATCH_DISCOUNT = 0.5  # a Message Batches call costs half the standard price, every token kind


BATCH_PROVIDERS = ("anthropic", "fake")  # those with batch calls (fake: made as any call)
BILLING_PROVIDERS = ("openrouter",)  # every reply says what it was billed (`cost_usd`)


class NoListedPrice(Refusal):
    """A model whose calls cannot be costed, so no spending ceiling would hold for it."""

    def __init__(self, model: str):
        super().__init__(
            f"no price is listed for {model!r}: add it to ANTHROPIC_PRICES in "
            "rewrite/providers.py (a model that costs nothing, with zeros)"
        )


def check_price(provider: str, model: str) -> None:
    """Raises NoListedPrice unless the cost of a call to `model` of `provider` can be known: asked
    before a call is made."""
    if provider != "fake" and provider not in BILLING_PROVIDERS and model not in ANTHROPIC_PRICES:
        raise NoListedPrice(model)


def cost_usd(model: str, usage: dict[str, float], batch: bool = False) -> float:
    """The cost of one call: the provider's billed cost when reported (OpenRouter), else
    computed from Anthropic usage and `ANTHROPIC_PRICES` (`batch`: the call was served by the
    Message Batches API, at `BATCH_DISCOUNT`). Raises NoListedPrice for a model not listed."""
    if "cost_usd" in usage:
        return float(usage["cost_usd"])
    prices = ANTHROPIC_PRICES.get(model)
    if prices is None:
        raise NoListedPrice(model)
    input_price, output_price, read_price, write_price = prices
    long_writes = usage.get("cache_creation_1h_input_tokens", 0)
    prompt = sum(
        usage.get(key, 0)
        for key in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    )
    factor = LONG_PROMPT_FACTOR if prompt > LONG_PROMPT_TOKENS.get(model, prompt) else 1
    return (
        factor
        * (BATCH_DISCOUNT if batch else 1)
        * (
            usage.get("input_tokens", 0) * input_price
            + usage.get("output_tokens", 0) * output_price
            + usage.get("cache_read_input_tokens", 0) * read_price
            + (usage.get("cache_creation_input_tokens", 0) - long_writes) * write_price
            + long_writes * 2 * input_price
        )
        / 1e6
    )


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


@dataclass
class Completion:
    text: str
    model: str  # the model that answered, as the API reports it
    stop_reason: str | None = None
    # input_tokens, output_tokens; anthropic: cache_read_input_tokens,
    # cache_creation_input_tokens (all writes), cache_creation_1h_input_tokens (the 1-hour
    # writes among them, when any); openai-compatible when reported: cached_input_tokens,
    # cost_usd (billed US dollars, OpenRouter); both, when reported: reasoning_tokens (the
    # thinking among output_tokens)
    usage: dict[str, float] = field(default_factory=dict)
    request_id: str | None = None
    provider: str | None = None  # the host that served it (OpenRouter reports it)
    reasoning: str | None = None  # reasoning text, when the API returns it
    batch: bool = False  # served by the Message Batches API (half price: see `cost_usd`)


def reply_cost(completion: Completion, provider: str, asked_model: str) -> float:
    """US dollars of a reply of `provider`, by the model that answered, or by the one asked when
    the reply names it otherwise (a dated version). The fake provider's cost nothing unless
    they say so. Raises NoListedPrice when neither says what it cost."""
    listed = completion.model in ANTHROPIC_PRICES
    if provider == "fake" and not listed and "cost_usd" not in completion.usage:
        return 0.0
    model = completion.model if listed else asked_model
    return cost_usd(model, completion.usage, completion.batch)


FREE = "free"
POSSIBLY_PAID = "possibly_paid"
PERMANENT = "permanent"
FAILURE_KINDS = (FREE, POSSIBLY_PAID, PERMANENT)


class ProviderError(RuntimeError):
    """A failed request, of `kind` (one of `FAILURE_KINDS`, see the module docstring).
    `retry_after`: the seconds the server asked to wait (429, 503), when it said."""

    def __init__(
        self, message: str, kind: str, status: int | None = None, retry_after: float | None = None
    ):
        if kind not in FAILURE_KINDS:
            raise ValueError(f"unknown failure kind {kind!r}")
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.retry_after = retry_after
        self.provider: str | None = None  # the provider's name, set by `paid.paid_call`


class FaultAfterSending(RuntimeError):
    """A fault of the code after a direct request was sent (`paid.paid_call`): a permanent
    failure that may have been paid for once."""


def kind_of_status(status: int) -> str:
    """The kind of a failed HTTP request by its status."""
    return FREE if status in _RETRYABLE_STATUS or 500 <= status < 600 else PERMANENT


def retry_after_of(headers) -> float | None:
    """The seconds a `retry-after` header asks for (a number of seconds; a date is not used)."""
    value = headers.get("retry-after") if headers is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class Provider(Protocol):
    name: str
    model: str

    def complete(self, system: str, messages: list[dict], **params) -> Completion: ...


@dataclass(frozen=True)
class BatchRequest:
    """One request of a batch; `id` is its own in the batch and comes back with its result."""

    id: str  # 1 to 64 letters, digits, hyphens and underscores
    system: str
    messages: list[dict]
    params: dict  # as `Provider.complete` takes them


@dataclass(frozen=True)
class BatchState:
    """A batch as its provider reports it."""

    id: str
    created: datetime
    ended: bool
    results_gone: bool  # archived: its results can no longer be read (29 days after `created`)
    counts: dict[str, int]  # requests by state; all are `processing` until the whole batch ended

    @property
    def size(self) -> int:
        return sum(self.counts.values())


@runtime_checkable
class BatchProvider(Protocol):
    """A provider that takes many independent requests as one batch, at `BATCH_DISCOUNT`."""

    name: str
    model: str
    sleep: Callable[[float], None]

    def submit_batch(self, requests: list[BatchRequest]) -> str:
        """Send the batch, which commits its cost; its id."""

    def batch_state(self, batch_id: str) -> BatchState: ...

    def batch_results(self, batch_id: str) -> list[tuple[str, Completion | str]]:
        """Of a batch that ended, each result with its request's id, in any order: the reply (its
        `request_id` is the batch's id), or why there is none (`errored: ...`, `expired`,
        `canceled`), which costs nothing."""

    def batches_since(self, time: datetime) -> list[BatchState]:
        """The account's batches created at `time` or later."""


# --- anthropic ---------------------------------------------------------------


BATCH_POLL_SECONDS = 10
# What one batch may hold (platform.claude.com, "Batch processing").
BATCH_MAX_REQUESTS = 100_000
BATCH_MAX_BYTES = 256_000_000


# The error types of an `error` event in a streamed reply that are worth trying again.
_STREAM_RETRYABLE_ERROR_TYPES = {"overloaded_error", "api_error", "rate_limit_error"}
_REFUSED_ERROR_TYPES = {
    "invalid_request_error",
    "authentication_error",
    "permission_error",
    "billing_error",
    "not_found_error",
}


def sdk_failure(
    error: Exception, sent_is_paid: bool, content_begun: bool = True
) -> ProviderError | None:
    """The `ProviderError` of an SDK request's failure, None for an error that is no request's
    failure (a fault of the code). `sent_is_paid`: whether a request that reached the server and
    lost its answer may have been paid for (a direct call, a batch's submission; not a question
    about a submitted batch). `content_begun`: of a streamed reply, whether the model had begun
    a content block before its `error` event (before that, nothing was made: free). A connection
    lost in the middle of a streamed reply can surface as the HTTP library's own error."""
    import anthropic
    import httpx2 as httpx  # the SDK's HTTP library: not the `httpx` package

    text = f"{type(error).__name__}: {error}"
    if isinstance(error, anthropic.APIStatusError) and error.status_code < 400:
        # an `error` event in a reply that had begun (HTTP 200): its kind is its error's type
        body = error.body if isinstance(error.body, dict) else {}
        error_type = (body.get("error") or {}).get("type")
        if error_type in _STREAM_RETRYABLE_ERROR_TYPES:  # paid if tokens may have been made
            paid = sent_is_paid and content_begun
            return ProviderError(text, POSSIBLY_PAID if paid else FREE)
        return ProviderError(text, PERMANENT)
    if isinstance(error, anthropic.APIStatusError):
        status = error.status_code
        return ProviderError(
            text, kind_of_status(status), status, retry_after_of(error.response.headers)
        )
    if isinstance(error, anthropic.APIConnectionError | httpx.TransportError):
        cause = error.__cause__ if isinstance(error, anthropic.APIConnectionError) else error
        # nothing reached the server: no connection, no name, refused, timed out connecting,
        # or the request could not be written whole
        unsent = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.WriteError)
        unsent = unsent + (httpx.WriteTimeout,)
        sent = not isinstance(cause, unsent)
        return ProviderError(text, POSSIBLY_PAID if sent and sent_is_paid else FREE)
    return None


class BatchSlot:
    """Where one call keeps the batch it is waiting for, so that a process started after this
    one was stopped collects the batch instead of paying for the request again. This one keeps
    nothing; `rewrite/paid.py` has the one that writes to the run's directory."""

    batch_id: str | None = None  # a batch submitted earlier for this very request, not yet used

    def submitted(self, batch_id: str) -> None:
        """A batch was submitted for the call."""

    def ended(self, batch_id: str, how: str) -> None:
        """The batch will not be asked about again: its reply is safely stored (said by the
        caller that stores replies), or it ended without one."""


class AnthropicProvider:
    """Messages API via the `anthropic` SDK (2.x).

    The system prompt is sent as one text block with a cache_control
    breakpoint, so the fixed instructions are cached across the calls of a run
    (only if they are longer than the model's minimum cacheable prefix; check
    `cache_read_input_tokens` in the log); `system_cache_ttl="1h"` keeps that
    entry an hour instead of five minutes. `thinking=True` turns on adaptive
    thinking (billed as output tokens) and asks for its summary, which is logged.
    `effort` maps to output_config.effort and
    `schema` (a JSON schema) to output_config.format, which guarantees the reply
    is JSON matching it. No temperature: current models reject sampling parameters.

    `direct_needed`: when given, a call is one request of the Message Batches API (half price,
    no time limit: it is polled every `BATCH_POLL_SECONDS` until it has ended) unless this
    callable says a direct call is needed. It is asked before the call and at every poll; when it
    turns true the batch is cancelled and, unless it had already been processed, the call is
    made directly. A request cancelled before it started is not billed. `sleep` waits between
    polls. A call may be given a `batch_slot` (`BatchSlot`): a batch it holds is waited for
    first, and a batch submitted is noted in it.
    """

    name = "anthropic"

    def __init__(
        self,
        model: str,
        max_tokens: int = 16000,
        effort: str | None = None,
        client=None,
        direct_needed: Callable[[], bool] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.direct_needed = direct_needed
        self.sleep = sleep
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise Refusal(
                    "the anthropic provider needs the SDK: uv sync --extra anthropic"
                ) from e
            client = anthropic.Anthropic(max_retries=0)  # retries are the preparation's
        self.client = client

    def complete(self, system: str, messages: list[dict], **params) -> Completion:
        kwargs = self.request(system, messages, **params)
        note = params.get("direct_note")
        if self.direct_needed is None:
            return self._complete_directly(kwargs, note)
        return self._complete_in_batch(kwargs, params.get("batch_slot") or BatchSlot(), note)

    def request(self, system: str, messages: list[dict], **params) -> dict:
        """The keyword arguments of one Messages request."""
        cache_control = {"type": "ephemeral"}
        if ttl := params.get("system_cache_ttl"):
            cache_control["ttl"] = ttl
        kwargs = {
            "model": self.model,
            "max_tokens": params.get("max_tokens", self.max_tokens),
            "system": [{"type": "text", "text": system, "cache_control": cache_control}],
            "messages": messages,
        }
        output_config = {}
        effort = params.get("effort", self.effort)
        if effort:
            output_config["effort"] = effort
        if schema := params.get("schema"):
            output_config["format"] = {"type": "json_schema", "schema": schema}
        if output_config:
            kwargs["output_config"] = output_config
        if params.get("thinking"):
            kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
        return kwargs

    def _complete_directly(self, kwargs: dict, note=None) -> Completion:
        """One streamed request; `note` (`preparation.ledger.DirectCallNote`), given, is
        written just before it is sent."""

        begun = []  # an event of the reply's content arrived (the model had begun to make it)

        def streamed():
            # streaming avoids HTTP timeouts on long thinking + output
            with self.client.messages.stream(**kwargs) as stream:
                for event in stream:
                    if not begun and event.type in _CONTENT_EVENTS:
                        begun.append(event.type)
                return stream.get_final_message()

        if note is not None:
            note.sending()
        message = _sending(streamed, content_begun=lambda: bool(begun))
        return completion_of(message, getattr(message, "_request_id", None), batch=False)

    def _complete_in_batch(self, kwargs: dict, slot: BatchSlot, note=None) -> Completion:
        batch_id = slot.batch_id  # submitted by a process that was stopped while it waited
        while True:
            if batch_id is None:
                if self.direct_needed():
                    return self._complete_directly(kwargs, note)
                batch_id = self._submit([{"custom_id": "call", "params": kwargs}])
                slot.submitted(batch_id)
                cancelled = self._wait_for_end(batch_id)
                outcome = self._only_result(batch_id)
            else:
                try:
                    cancelled = self._wait_for_end(batch_id)
                    outcome = self._only_result(batch_id)
                except ProviderError:
                    raise  # the network: the batch stays in the slot for the next try
                except Exception as error:
                    # the earlier process's batch cannot be collected: the request is made anew
                    slot.ended(batch_id, f"not collected: {error!r}"[:300])
                    batch_id = None
                    continue
            if outcome.type == "succeeded":
                return completion_of(outcome.message, batch_id, batch=True)
            slot.ended(batch_id, outcome.type)
            if cancelled:
                return self._complete_directly(kwargs, note)
            if outcome.type == "errored":
                error = outcome.error.error
                raise ProviderError(
                    f"batch request failed: {error.type}: {error.message}",
                    PERMANENT if error.type in _REFUSED_ERROR_TYPES else FREE,
                )
            if outcome.type != "expired":  # cancelled by someone else
                raise ProviderError(f"batch {batch_id} ended as {outcome.type}", FREE)
            batch_id = None  # expired unprocessed after a day: the same request again

    def _submit(self, requests: list[dict]) -> str:
        return _sending(lambda: self.client.messages.batches.create(requests=requests)).id

    def _results(self, batch_id: str) -> list:
        return self._asking(lambda: list(self.client.messages.batches.results(batch_id)))

    def submit_batch(self, requests: list[BatchRequest]) -> str:
        return self._submit(
            [
                {"custom_id": r.id, "params": self.request(r.system, r.messages, **r.params)}
                for r in requests
            ]
        )

    def batch_state(self, batch_id: str) -> BatchState:
        return batch_state_of(self._asking(lambda: self.client.messages.batches.retrieve(batch_id)))

    def batch_results(self, batch_id: str) -> list[tuple[str, Completion | str]]:
        return [
            (entry.custom_id, _reply_or_reason(entry.result, batch_id))
            for entry in self._results(batch_id)
        ]

    def batches_since(self, time: datetime) -> list[BatchState]:
        def listed() -> list[BatchState]:
            states = []
            for batch in self.client.messages.batches.list(limit=100):  # the newest first
                if batch.created_at < time:
                    break
                states.append(batch_state_of(batch))
            return states

        return self._asking(listed)

    def _wait_for_end(self, batch_id: str) -> bool:
        """Poll until the batch has ended; cancel it as soon as a direct call is needed.
        Returns whether it was cancelled."""
        cancelled = False
        while True:
            batch = self._asking(lambda: self.client.messages.batches.retrieve(batch_id))
            if batch.processing_status == "ended":
                return cancelled
            if not cancelled and self.direct_needed():
                self._asking(lambda: self.client.messages.batches.cancel(batch_id))
                cancelled = True
            self.sleep(BATCH_POLL_SECONDS)

    def _only_result(self, batch_id: str):
        """The result of the batch's one request."""
        entries = self._results(batch_id)
        if len(entries) != 1:
            raise ProviderError(f"batch {batch_id} has {len(entries)} results", PERMANENT)
        return entries[0].result

    def _asking(self, ask: Callable):
        """`ask()` about a submitted batch. Its failure is free (the batch is paid for once and
        noted in its slot, so the next try collects it and submits nothing)."""
        try:
            return ask()
        except Exception as error:
            failure = sdk_failure(error, sent_is_paid=False)
            if failure is None:
                raise
            raise failure from error


def batch_state_of(batch) -> BatchState:
    """The SDK's `MessageBatch` as a BatchState."""
    counts = batch.request_counts
    return BatchState(
        id=batch.id,
        created=batch.created_at,
        ended=batch.processing_status == "ended",
        results_gone=batch.archived_at is not None,
        counts={
            state: getattr(counts, state)
            for state in ("processing", "succeeded", "errored", "expired", "canceled")
        },
    )


def _reply_or_reason(result, batch_id: str) -> Completion | str:
    if result.type == "succeeded":
        return completion_of(result.message, batch_id, batch=True)
    if result.type == "errored":
        return f"errored: {result.error.error.type}: {result.error.error.message}"
    return result.type


# The events of a streamed reply that show the model had begun its content (a block, thinking
# included): an `error` event before any of them came before anything was made.
_CONTENT_EVENTS = {"content_block_start", "content_block_delta", "text", "thinking"}


def _sending(send: Callable, content_begun: Callable[[], bool] = lambda: True):
    """`send()`, a request that starts a call (a direct call, a batch's submission): its failure
    as a `ProviderError` of its kind; a lost answer may have been paid for. `content_begun`: of
    a streamed reply, whether its content had begun when it failed."""
    try:
        return send()
    except Exception as error:
        failure = sdk_failure(error, sent_is_paid=True, content_begun=content_begun())
        if failure is None:
            raise
        raise failure from error


def completion_of(message, request_id: str | None, batch: bool) -> Completion:
    """A Messages API message as a Completion."""
    text = "".join(b.text for b in message.content if b.type == "text")
    reasoning = "\n\n".join(
        b.thinking for b in message.content if b.type == "thinking" and b.thinking
    )
    u = message.usage
    usage = {
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_read_input_tokens": u.cache_read_input_tokens or 0,
        "cache_creation_input_tokens": u.cache_creation_input_tokens or 0,
    }
    if getattr(u, "cache_creation", None) and u.cache_creation.ephemeral_1h_input_tokens:
        usage["cache_creation_1h_input_tokens"] = u.cache_creation.ephemeral_1h_input_tokens
    thinking_tokens = getattr(getattr(u, "output_tokens_details", None), "thinking_tokens", None)
    if thinking_tokens is not None:
        usage["reasoning_tokens"] = thinking_tokens
    return Completion(
        text=text,
        model=message.model,
        stop_reason=message.stop_reason,
        usage=usage,
        request_id=request_id,
        reasoning=reasoning or None,
        batch=batch,
    )


# --- openai-compatible -------------------------------------------------------


class OpenAICompatibleProvider:
    """Chat Completions over plain HTTP. base_url ends before /chat/completions,
    e.g. http://localhost:11434/v1 (Ollama), http://localhost:1234/v1 (LM Studio),
    http://localhost:8080/v1 (llama.cpp server), `OPENROUTER_BASE_URL`.

    `extra_body` is merged into every request (OpenRouter's `provider`, `reasoning`,
    `usage`, `response_format`, `seed`). The key is read from the environment variable
    `api_key_env` at call time and never stored or logged."""

    name = "openai-compatible"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        max_tokens: int = 4096,
        temperature: float | None = None,
        timeout: float = 600.0,
        api_key_env: str = "OPENAI_API_KEY",
        extra_body: dict | None = None,
        name: str = "openai-compatible",
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.api_key_env = api_key_env
        self.extra_body = extra_body or {}
        self.name = name

    def request_body(self, system: str, messages: list[dict], **params) -> dict:
        """The JSON body of one request."""
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "max_tokens": params.get("max_tokens", self.max_tokens),
            "stream": False,
            **self.extra_body,
        }
        temperature = params.get("temperature", self.temperature)
        if temperature is not None:
            body["temperature"] = temperature
        # Per-call settings of a role (roles.Calls), as the Anthropic provider takes them.
        if schema := params.get("schema"):
            body["response_format"] = json_schema_format("reply", schema)
        if effort := params.get("effort"):
            body["reasoning"] = {"effort": effort}
        elif params.get("thinking"):
            body["reasoning"] = {"enabled": True}
        return body

    def complete(self, system: str, messages: list[dict], **params) -> Completion:
        if note := params.get("direct_note"):
            note.sending()
        data = self.http("POST", "/chat/completions", self.request_body(system, messages, **params))
        return parse_chat_completion(data, self.model)

    def http(self, method: str, path: str, body: dict | None = None) -> dict:
        """One JSON request to `{base_url}{path}`."""
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get(self.api_key_env):
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(body).encode("utf-8") if body is not None else None,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            raise ProviderError(
                f"HTTP {error.code}: {detail}",
                kind_of_status(error.code),
                error.code,
                retry_after_of(error.headers),
            ) from None
        except urllib.error.URLError as error:  # before an answer began: nothing was sent
            raise ProviderError(f"network: {error}", FREE) from None
        except (TimeoutError, ConnectionError) as error:  # the request was sent, the answer lost
            raise ProviderError(f"network: {error}", POSSIBLY_PAID) from None
        except json.JSONDecodeError as error:
            raise ProviderError(f"unreadable response: {error}", POSSIBLY_PAID) from None


def parse_chat_completion(data: dict, requested_model: str) -> Completion:
    """A Chat Completions response as a Completion. An `error` object in the body (OpenRouter
    returns some upstream failures with status 200) raises ProviderError."""
    error = data.get("error")
    if error:
        code = error.get("code") if isinstance(error, dict) else None
        message = error.get("message") if isinstance(error, dict) else str(error)
        status = code if isinstance(code, int) else None
        kind = kind_of_status(status) if status is not None else POSSIBLY_PAID
        raise ProviderError(f"API error {code}: {message}", kind, status)
    if not data.get("choices"):
        raise ProviderError("response without choices", POSSIBLY_PAID)
    choice = data["choices"][0]
    if choice.get("error"):
        raise ProviderError(f"choice error: {choice['error']}", POSSIBLY_PAID)
    message = choice.get("message") or {}
    u = data.get("usage") or {}
    usage: dict[str, float] = {
        "input_tokens": u.get("prompt_tokens", 0),
        "output_tokens": u.get("completion_tokens", 0),
    }
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is not None:
        usage["cached_input_tokens"] = cached
    reasoning_tokens = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if reasoning_tokens is not None:
        usage["reasoning_tokens"] = reasoning_tokens
    if u.get("cost") is not None:
        usage["cost_usd"] = u["cost"]
    return Completion(
        text=message.get("content") or "",
        model=data.get("model", requested_model),
        stop_reason=choice.get("finish_reason"),
        usage=usage,
        request_id=data.get("id"),
        provider=data.get("provider"),
        reasoning=message.get("reasoning") or None,
    )


def json_schema_format(name: str, schema: dict) -> dict:
    """A `response_format` that constrains decoding to `schema` (strict)."""
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}


def openrouter_extras(
    reasoning_effort: str | None = None,
    seed: int | None = None,
    response_format: dict | None = None,
    ignore: list[str] | None = None,
    quantizations: list[str] | None = None,
) -> dict:
    """OpenRouter's request extras. Hosts are chosen by settings, not by name: only hosts that
    support every parameter sent (`require_parameters`, so a schema or reasoning setting is
    enforced), never one that may train on the prompt, only the stated precisions in
    `quantizations` (none given: any precision; many hosts state "unknown"), and
    `allow_fallbacks` so a refused or overloaded host is skipped, not waited for. `ignore` lists
    hosts to avoid. Also the reasoning effort, `response_format` and usage with the billed cost."""
    routing: dict = {"allow_fallbacks": True, "require_parameters": True, "data_collection": "deny"}
    if quantizations:
        routing["quantizations"] = list(quantizations)
    if ignore:
        routing["ignore"] = list(ignore)
    extras: dict = {"provider": routing, "usage": {"include": True}}
    if reasoning_effort:
        extras["reasoning"] = {"effort": reasoning_effort}
    if seed is not None:
        extras["seed"] = seed
    if response_format is not None:
        extras["response_format"] = response_format
    return extras


# --- fake --------------------------------------------------------------------

_SOURCE = re.compile(r"<source>\n?(.*?)\n?</source>", re.S)


def content_text(content: str | list[dict]) -> str:
    """A message's text, whether plain or a list of content blocks."""
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content)


def source_of(messages: list[dict]) -> str:
    """The text between <source> tags in the first user message."""
    m = _SOURCE.search(content_text(messages[0]["content"]))
    return m.group(1) if m else ""


class FakeProvider:
    """Deterministic provider. Default behaviour echoes the source passage.

    `script` is a list of replies used in order (then repeated from the last);
    a reply may contain {source}, replaced by the chunk's source text. `fn`, if
    given, is called as fn(system, messages) instead. A reply may also be a whole
    Completion (to script a finish reason, usage or cost); `fn` may raise
    ProviderError to simulate a failed request.
    """

    name = "fake"

    def __init__(
        self,
        model: str = "echo",
        script: list[str | Completion] | None = None,
        fn: Callable[[str, list[dict]], str | Completion] | None = None,
    ):
        self.model = model
        self.script = script or []
        self.fn = fn
        self.calls: list[tuple[str, list[dict]]] = []
        self.params: list[dict] = []  # the parameters of each call

    def complete(self, system: str, messages: list[dict], **params) -> Completion:
        self.calls.append((system, messages))
        # the request's parameters, not the plumbing of the call (its note of being under way)
        self.params.append({k: v for k, v in params.items() if k != "direct_note"})
        src = source_of(messages)
        if self.fn:
            text = self.fn(system, messages)
        elif self.script:
            reply = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
            text = reply if isinstance(reply, Completion) else reply.replace("{source}", src)
        else:
            text = src
        if isinstance(text, Completion):
            return text
        usage = {
            "input_tokens": sum(len(content_text(m["content"])) for m in messages) + len(system),
            "output_tokens": len(text),
        }
        return Completion(text=text, model=self.model, stop_reason="end_turn", usage=usage)


def make_provider(name: str, model: str | None, **opts) -> Provider:
    if name == "anthropic":
        if not model:
            raise Refusal("--model is required for the anthropic provider")
        return AnthropicProvider(
            model,
            max_tokens=opts.get("max_tokens") or 16000,
            effort=opts.get("effort"),
            direct_needed=opts.get("direct_needed"),
        )
    if opts.get("direct_needed") is not None and name not in BATCH_PROVIDERS:
        raise Refusal(f"the {name} provider has no batch calls (only anthropic does)")
    if name == "openai-compatible":
        if not model:
            raise Refusal("--model is required for the openai-compatible provider")
        return OpenAICompatibleProvider(
            model,
            base_url=opts.get("base_url") or "http://localhost:11434/v1",
            max_tokens=opts.get("max_tokens") or 4096,
            temperature=opts.get("temperature"),
        )
    if name == "openrouter":
        if not model:
            raise Refusal("--model is required for the openrouter provider")
        return OpenAICompatibleProvider(
            model,
            base_url=opts.get("base_url") or OPENROUTER_BASE_URL,
            max_tokens=opts.get("max_tokens") or 4096,
            temperature=opts.get("temperature"),
            api_key_env="OPENROUTER_API_KEY",
            extra_body=openrouter_extras(
                opts.get("effort"),
                opts.get("seed"),
                opts.get("response_format"),
                opts.get("ignore"),
                opts.get("quantizations"),
            ),
            name="openrouter",
        )
    if name == "fake":
        return FakeProvider(model or "echo")
    raise Refusal(f"unknown provider {name!r}")


# those a setting may name: all but the fake one
PROVIDERS = ("anthropic", "openai-compatible", "openrouter")
