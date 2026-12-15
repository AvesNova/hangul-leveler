"""LLM providers behind one small interface.

  provider.complete(system, messages, **params) -> Completion

`messages` is a list of {"role": "user"|"assistant", "content": str}. A
Completion carries the text, token usage, the model that actually answered and
the stop reason, so every attempt can be logged and costed.

  anthropic          official SDK (`uv sync --extra anthropic`); key from
                     ANTHROPIC_API_KEY (or any credential the SDK resolves)
  openai-compatible  POST {base_url}/chat/completions with urllib; for Ollama,
                     LM Studio, llama.cpp server, vLLM ... Optional key from
                     OPENAI_API_KEY
  openrouter         the openai-compatible provider pointed at OpenRouter, key from
                     OPENROUTER_API_KEY, with OpenRouter's request extras (routing by
                     settings, no data collection, reasoning effort, usage with billed
                     cost)
  fake               deterministic, for tests and dry runs

Network, rate-limit and server failures of the HTTP providers raise `ProviderError` with
`retryable=True`; callers decide how to back off.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

ANTHROPIC_MODELS = ("claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")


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


def cost_usd(model: str, usage: dict[str, float]) -> float | None:
    """The cost of one call: the provider's billed cost when reported (OpenRouter), else
    computed from Anthropic usage and `ANTHROPIC_PRICES`; None for an unknown model."""
    if "cost_usd" in usage:
        return float(usage["cost_usd"])
    prices = ANTHROPIC_PRICES.get(model)
    if prices is None:
        return None
    input_price, output_price, read_price, write_price = prices
    long_writes = usage.get("cache_creation_1h_input_tokens", 0)
    prompt = sum(
        usage.get(key, 0)
        for key in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    )
    factor = LONG_PROMPT_FACTOR if prompt > LONG_PROMPT_TOKENS.get(model, prompt) else 1
    return (
        factor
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
    # reasoning_tokens, cost_usd (billed US dollars, OpenRouter)
    usage: dict[str, float] = field(default_factory=dict)
    request_id: str | None = None
    provider: str | None = None  # the host that served it (OpenRouter reports it)
    reasoning: str | None = None  # reasoning text, when the API returns it
    # anthropic: the reply's content blocks as returned (thinking blocks with their
    # signatures, then the text), to send back unchanged as the assistant turn of a
    # conversation that goes on: the model then has its earlier reasoning
    content: list[dict] | None = None


class ProviderError(RuntimeError):
    """A failed request. `retryable`: network, rate limit or server trouble, worth retrying
    after a pause; otherwise the request itself is wrong."""

    def __init__(self, message: str, retryable: bool, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class Provider(Protocol):
    name: str
    model: str

    def complete(self, system: str, messages: list[dict], **params) -> Completion: ...


# --- anthropic ---------------------------------------------------------------


class AnthropicProvider:
    """Messages API via the `anthropic` SDK (2.x).

    The system prompt is sent as one text block with a cache_control
    breakpoint, so the fixed instructions are cached across the calls of a run
    (only if they are longer than the model's minimum cacheable prefix; check
    `cache_read_input_tokens` in the log); `system_cache_ttl="1h"` keeps that
    entry an hour instead of five minutes. `thinking=True` turns on adaptive
    thinking (billed as output tokens) and asks for its summary, which is logged; the
    thinking itself is not returned, only a signed block (`Completion.content`) that a
    later turn of the same conversation can carry. `effort` maps to output_config.effort and
    `schema` (a JSON schema) to output_config.format, which guarantees the reply
    is JSON matching it. No temperature: current models reject sampling parameters.
    """

    name = "anthropic"

    def __init__(self, model: str, max_tokens: int = 16000, effort: str | None = None, client=None):
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise SystemExit(
                    "the anthropic provider needs the SDK: uv sync --extra anthropic"
                ) from e
            client = anthropic.Anthropic()
        self.client = client

    def complete(self, system: str, messages: list[dict], **params) -> Completion:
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
        # streaming avoids HTTP timeouts on long thinking + output
        with self.client.messages.stream(**kwargs) as stream:
            msg = stream.get_final_message()
        text = "".join(b.text for b in msg.content if b.type == "text")
        content = [reply_block(b) for b in msg.content]
        reasoning = "\n\n".join(
            b.thinking for b in msg.content if b.type == "thinking" and b.thinking
        )
        u = msg.usage
        usage = {
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "cache_read_input_tokens": u.cache_read_input_tokens or 0,
            "cache_creation_input_tokens": u.cache_creation_input_tokens or 0,
        }
        if getattr(u, "cache_creation", None) and u.cache_creation.ephemeral_1h_input_tokens:
            usage["cache_creation_1h_input_tokens"] = u.cache_creation.ephemeral_1h_input_tokens
        return Completion(
            text=text,
            model=msg.model,
            stop_reason=msg.stop_reason,
            usage=usage,
            request_id=getattr(msg, "_request_id", None),
            reasoning=reasoning or None,
            content=content,
        )


def reply_block(block) -> dict:
    """One content block of a reply as the request form of the same block. A thinking block
    keeps its (possibly empty) text and its signature exactly: a block that is changed or
    left out of the middle of a conversation makes the later ones invalid."""
    if block.type == "thinking":
        return {"type": "thinking", "thinking": block.thinking, "signature": block.signature}
    if block.type == "redacted_thinking":
        return {"type": "redacted_thinking", "data": block.data}
    if block.type == "text":
        return {"type": "text", "text": block.text}
    raise ValueError(f"a reply block of type {block.type} cannot be sent back")


def assistant_turn(completion: Completion) -> dict:
    """The reply as the assistant message of the conversation's next request."""
    content = completion.content or [{"type": "text", "text": completion.text}]
    return {"role": "assistant", "content": content}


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
                f"HTTP {error.code}: {detail}", error.code in _RETRYABLE_STATUS, error.code
            ) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise ProviderError(f"network: {error}", retryable=True) from None
        except json.JSONDecodeError as error:
            raise ProviderError(f"unreadable response: {error}", retryable=True) from None


def parse_chat_completion(data: dict, requested_model: str) -> Completion:
    """A Chat Completions response as a Completion. An `error` object in the body (OpenRouter
    returns some upstream failures with status 200) raises ProviderError."""
    error = data.get("error")
    if error:
        code = error.get("code") if isinstance(error, dict) else None
        message = error.get("message") if isinstance(error, dict) else str(error)
        status = code if isinstance(code, int) else None
        raise ProviderError(f"API error {code}: {message}", status in _RETRYABLE_STATUS, status)
    if not data.get("choices"):
        raise ProviderError("response without choices", retryable=True)
    choice = data["choices"][0]
    if choice.get("error"):
        raise ProviderError(f"choice error: {choice['error']}", retryable=True)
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
        self.params.append(params)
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
        return AnthropicProvider(
            model or "claude-opus-5-5",
            max_tokens=opts.get("max_tokens") or 16000,
            effort=opts.get("effort"),
        )
    if name == "openai-compatible":
        if not model:
            raise SystemExit("--model is required for the openai-compatible provider")
        return OpenAICompatibleProvider(
            model,
            base_url=opts.get("base_url") or "http://localhost:11434/v1",
            max_tokens=opts.get("max_tokens") or 4096,
            temperature=opts.get("temperature"),
        )
    if name == "openrouter":
        if not model:
            raise SystemExit("--model is required for the openrouter provider")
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
        script = None
        if path := opts.get("fake_script"):
            with open(path, encoding="utf-8") as f:
                script = json.load(f)
        return FakeProvider(model or ("script" if script else "echo"), script=script)
    raise SystemExit(f"unknown provider {name!r}")


PROVIDERS = ("anthropic", "openai-compatible", "openrouter", "fake")
