"""Provider adapters, without a network."""

import json
from types import SimpleNamespace

import pytest

from leveler.rewrite.providers import NoListedPrice, completion_of, cost_usd

# --- providers without a network -------------------------------------------------


def _sse(events: list[tuple[str, dict]]) -> bytes:
    return "".join(
        f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n" for name, data in events
    ).encode("utf-8")


def test_anthropic_provider_request_and_usage():
    anthropic = pytest.importorskip("anthropic")
    import httpx2

    from leveler.rewrite.providers import AnthropicProvider

    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["path"] = request.url.path
        msg = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 12,
                "output_tokens": 1,
                "cache_read_input_tokens": 900,
                "cache_creation_input_tokens": 0,
            },
        }
        body = _sse(
            [
                ("message_start", {"type": "message_start", "message": msg}),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "민지는 집에 갔다."},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                        "usage": {
                            "output_tokens": 7,
                            "output_tokens_details": {"thinking_tokens": 3},
                        },
                    },
                ),
                ("message_stop", {"type": "message_stop"}),
            ]
        )
        return httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})

    client = anthropic.Anthropic(
        api_key="test-key",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    p = AnthropicProvider("claude-haiku-5-5", effort="low", client=client)
    comp = p.complete("SYSTEM", [{"role": "user", "content": "<source>\n가\n</source>"}])
    assert comp.text == "민지는 집에 갔다." and comp.stop_reason == "end_turn"
    assert comp.usage == {
        "input_tokens": 12,
        "output_tokens": 7,
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": 0,
        "reasoning_tokens": 3,
    }
    body = seen["body"]
    assert seen["path"] == "/v1/messages" and body["stream"] is True
    assert body["model"] == "claude-haiku-5-5" and body["max_tokens"] == 16000
    assert body["system"] == [
        {"type": "text", "text": "SYSTEM", "cache_control": {"type": "ephemeral"}}
    ]
    assert body["output_config"] == {"effort": "low"}
    assert "temperature" not in body and "thinking" not in body

    schema = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    p.complete(
        "SYSTEM",
        [{"role": "user", "content": "가"}],
        schema=schema,
        thinking=True,
        system_cache_ttl="1h",
    )
    body = seen["body"]
    assert body["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert body["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": schema},
    }
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}


@pytest.mark.parametrize(
    ("details", "recorded"),
    [
        ({}, {}),  # the usage has no details
        ({"output_tokens_details": None}, {}),
        ({"output_tokens_details": SimpleNamespace(thinking_tokens=None)}, {}),
        ({"output_tokens_details": SimpleNamespace(thinking_tokens=0)}, {"reasoning_tokens": 0}),
        ({"output_tokens_details": SimpleNamespace(thinking_tokens=5)}, {"reasoning_tokens": 5}),
    ],
)
def test_the_thinking_of_an_anthropic_reply_is_kept_only_when_it_is_reported(details, recorded):
    usage = SimpleNamespace(
        input_tokens=12,
        output_tokens=7,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        **details,
    )
    message = SimpleNamespace(
        content=[], model="claude-haiku-5-5", stop_reason="end_turn", usage=usage
    )
    kept = completion_of(message, None, batch=False).usage
    assert {key: kept[key] for key in kept if key == "reasoning_tokens"} == recorded


def test_cost_from_usage_and_prices():
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000, "cache_read_input_tokens": 0}
    assert cost_usd("claude-sonnet-5-5", usage) == pytest.approx(2.0 + 1.0)
    with pytest.raises(NoListedPrice, match="claude-unknown"):
        cost_usd("claude-unknown", usage)
    assert cost_usd("any/model", {"cost_usd": 0.25}) == 0.25
    # cache writes: 5-minute ones at the write price, 1-hour ones at twice the input price
    writes = {"cache_creation_input_tokens": 3_000_000, "cache_creation_1h_input_tokens": 1_000_000}
    assert cost_usd("claude-opus-5-5", writes) == pytest.approx(2 * 5.0 + 1 * 8.0)


def test_openai_compatible_provider_roundtrip():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from leveler.rewrite.providers import OpenAICompatibleProvider

    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = {
                "id": "x",
                "model": "qwen-local",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "<think>…</think>안녕."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 5},
            }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        p = OpenAICompatibleProvider("qwen-local", base_url=url, temperature=0.7)
        comp = p.complete("SYS", [{"role": "user", "content": "hi"}])
    finally:
        server.shutdown()
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "SYS"}
    assert seen["body"]["temperature"] == 0.7
    assert comp.usage == {"input_tokens": 30, "output_tokens": 5}
    assert comp.text == "<think>…</think>안녕."


def test_openai_compatible_request_takes_a_role_s_schema_and_reasoning_settings():
    from leveler.rewrite.providers import OpenAICompatibleProvider

    provider = OpenAICompatibleProvider("some/model")
    schema = {"type": "object", "properties": {}}
    plain = provider.request_body("system", [])
    assert "response_format" not in plain and "reasoning" not in plain
    body = provider.request_body("system", [], schema=schema, effort="high", thinking=True)
    assert body["response_format"]["json_schema"]["schema"] == schema
    assert body["reasoning"] == {"effort": "high"}
    assert provider.request_body("system", [], thinking=True)["reasoning"] == {"enabled": True}


def test_a_haiku_call_with_a_prompt_over_100k_tokens_costs_five_times_as_much():
    usage = {"input_tokens": 10, "cache_read_input_tokens": 100_000, "output_tokens": 1_000}
    short = {**usage, "cache_read_input_tokens": 99_990}
    assert cost_usd("claude-haiku-5-5", usage) == pytest.approx(5 * (1 + 1000 + 500) / 1e6)
    assert cost_usd("claude-haiku-5-5", short) == pytest.approx((1 + 999.9 + 500) / 1e6)
    assert cost_usd("claude-opus-5-5", usage) == pytest.approx((40 + 20_000 + 20_000) / 1e6)
