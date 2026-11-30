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
  fake               deterministic, for tests and dry runs
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

ANTHROPIC_MODELS = ("claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")


@dataclass
class Completion:
    text: str
    model: str
    stop_reason: str | None = None
    # input_tokens, output_tokens, cache_read_input_tokens, cache_creation_input_tokens
    usage: dict[str, int] = field(default_factory=dict)
    request_id: str | None = None


class Provider(Protocol):
    name: str
    model: str

    def complete(self, system: str, messages: list[dict], **params) -> Completion: ...


# --- anthropic ---------------------------------------------------------------


class AnthropicProvider:
    """Messages API via the `anthropic` SDK (2.x).

    The system prompt is sent as one text block with a cache_control
    breakpoint, so the fixed instructions are cached across the chunks of a run
    (only if they are longer than the model's minimum cacheable prefix; check
    `cache_read_input_tokens` in the log). Thinking is left at the model's
    default (adaptive on current models; it is billed as output tokens).
    `effort` maps to output_config.effort. No temperature: current models
    reject sampling parameters.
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
        kwargs = {
            "model": self.model,
            "max_tokens": params.get("max_tokens", self.max_tokens),
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
        }
        effort = params.get("effort", self.effort)
        if effort:
            kwargs["output_config"] = {"effort": effort}
        # streaming avoids HTTP timeouts on long thinking + output
        with self.client.messages.stream(**kwargs) as stream:
            msg = stream.get_final_message()
        text = "".join(b.text for b in msg.content if b.type == "text")
        u = msg.usage
        usage = {
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "cache_read_input_tokens": u.cache_read_input_tokens or 0,
            "cache_creation_input_tokens": u.cache_creation_input_tokens or 0,
        }
        return Completion(
            text=text,
            model=msg.model,
            stop_reason=msg.stop_reason,
            usage=usage,
            request_id=getattr(msg, "_request_id", None),
        )


# --- openai-compatible -------------------------------------------------------


class OpenAICompatibleProvider:
    """Chat Completions over plain HTTP. base_url ends before /chat/completions,
    e.g. http://localhost:11434/v1 (Ollama), http://localhost:1234/v1 (LM Studio),
    http://localhost:8080/v1 (llama.cpp server)."""

    name = "openai-compatible"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        max_tokens: int = 4096,
        temperature: float | None = None,
        timeout: float = 600.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout

    def complete(self, system: str, messages: list[dict], **params) -> Completion:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "max_tokens": params.get("max_tokens", self.max_tokens),
            "stream": False,
        }
        temperature = params.get("temperature", self.temperature)
        if temperature is not None:
            body["temperature"] = temperature
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("OPENAI_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choice = data["choices"][0]
        u = data.get("usage") or {}
        return Completion(
            text=choice["message"].get("content") or "",
            model=data.get("model", self.model),
            stop_reason=choice.get("finish_reason"),
            usage={
                "input_tokens": u.get("prompt_tokens", 0),
                "output_tokens": u.get("completion_tokens", 0),
            },
            request_id=data.get("id"),
        )


# --- fake --------------------------------------------------------------------

_SOURCE = re.compile(r"<source>\n?(.*?)\n?</source>", re.S)


def source_of(messages: list[dict]) -> str:
    """The text between <source> tags in the first user message."""
    m = _SOURCE.search(messages[0]["content"])
    return m.group(1) if m else ""


class FakeProvider:
    """Deterministic provider. Default behaviour echoes the source passage.

    `script` is a list of replies used in order (then repeated from the last);
    a reply may contain {source}, replaced by the chunk's source text. `fn`, if
    given, is called as fn(system, messages) -> str instead.
    """

    name = "fake"

    def __init__(
        self,
        model: str = "echo",
        script: list[str] | None = None,
        fn: Callable[[str, list[dict]], str] | None = None,
    ):
        self.model = model
        self.script = script or []
        self.fn = fn
        self.calls: list[tuple[str, list[dict]]] = []

    def complete(self, system: str, messages: list[dict], **params) -> Completion:
        self.calls.append((system, messages))
        src = source_of(messages)
        if self.fn:
            text = self.fn(system, messages)
        elif self.script:
            reply = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
            text = reply.replace("{source}", src)
        else:
            text = src
        usage = {
            "input_tokens": sum(len(m["content"]) for m in messages) + len(system),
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
    if name == "fake":
        script = None
        if path := opts.get("fake_script"):
            with open(path, encoding="utf-8") as f:
                script = json.load(f)
        return FakeProvider(model or ("script" if script else "echo"), script=script)
    raise SystemExit(f"unknown provider {name!r}")


PROVIDERS = ("anthropic", "openai-compatible", "fake")
