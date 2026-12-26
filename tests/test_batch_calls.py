"""Message Batches calls of the Anthropic provider, against a fake client (no network)."""

import json
from types import SimpleNamespace

import pytest

from leveler.errors import Refusal
from leveler.rewrite.providers import (
    BATCH_POLL_SECONDS,
    FREE,
    PERMANENT,
    POSSIBLY_PAID,
    AnthropicProvider,
    BatchSlot,
    Completion,
    ProviderError,
    cost_usd,
    make_provider,
)

anthropic = pytest.importorskip("anthropic")


def message(text="답"):
    usage = SimpleNamespace(
        input_tokens=1_000_000,
        output_tokens=100_000,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        cache_creation=None,
    )
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        model="claude-sonnet-5-5",
        stop_reason="end_turn",
        usage=usage,
    )


def succeeded():
    return SimpleNamespace(type="succeeded", message=message("batch"))


class FakeClient:
    """`messages.stream` and `messages.batches`. `statuses`: what each poll returns, the last
    one repeating; `results_by_batch`: the results of each batch created, in order."""

    def __init__(self, statuses, results_by_batch, on_poll=None):
        self.statuses = list(statuses)
        self.results_by_batch = list(results_by_batch)
        self.on_poll = on_poll
        self.created, self.polls, self.cancelled, self.streams = [], [], [], []
        batches = SimpleNamespace(
            create=self.create, retrieve=self.retrieve, results=self.results, cancel=self.cancel
        )
        self.messages = SimpleNamespace(batches=batches, stream=self.stream)

    def create(self, requests):
        self.created.append(requests)
        return SimpleNamespace(id=f"batch_{len(self.created)}")

    def retrieve(self, batch_id):
        self.polls.append(batch_id)
        if self.on_poll:
            self.on_poll(len(self.polls))
        status = self.statuses[min(len(self.polls), len(self.statuses)) - 1]
        if isinstance(status, Exception):
            raise status
        return SimpleNamespace(processing_status=status)

    def results(self, batch_id):
        return [
            SimpleNamespace(custom_id="call", result=self.results_by_batch[int(batch_id[-1]) - 1])
        ]

    def cancel(self, batch_id):
        self.cancelled.append(batch_id)

    def stream(self, **kwargs):
        self.streams.append(kwargs)
        return Stream(message("direct"))


class Stream:
    def __init__(self, final):
        self.final = final

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        return False

    def __iter__(self):
        return iter(())  # its events: none are looked at here

    def get_final_message(self):
        return self.final


def provider(client, direct_needed, sleeps=None):
    sleeps = [] if sleeps is None else sleeps
    return AnthropicProvider(
        "claude-sonnet-5-5", client=client, direct_needed=direct_needed, sleep=sleeps.append
    )


def ask(p):
    return p.complete("SYSTEM", [{"role": "user", "content": "가"}], effort="low")


def test_a_batch_call_waits_for_the_batch_and_costs_half():
    client = FakeClient(["in_progress", "in_progress", "ended"], [succeeded()])
    sleeps = []
    completion = ask(provider(client, lambda: False, sleeps))
    assert completion.text == "batch" and completion.batch and completion.request_id == "batch_1"
    assert sleeps == [BATCH_POLL_SECONDS] * 2 and not client.streams and not client.cancelled
    (requests,) = client.created
    (request,) = requests
    assert request["params"]["model"] == "claude-sonnet-5-5"
    assert request["params"]["output_config"] == {"effort": "low"}
    assert request["params"]["system"][0]["text"] == "SYSTEM"
    standard = cost_usd("claude-sonnet-5-5", completion.usage)
    assert standard == pytest.approx(3.0)
    assert cost_usd("claude-sonnet-5-5", completion.usage, completion.batch) == pytest.approx(1.5)
    assert cost_usd("any", {"cost_usd": 0.25}, True) == 0.25  # a billed cost is the cost


def test_a_batch_result_carries_the_thinking_it_reports():
    result = succeeded()
    result.message.usage.output_tokens_details = SimpleNamespace(thinking_tokens=60_000)
    completion = ask(provider(FakeClient(["ended"], [result]), lambda: False))
    assert completion.batch and completion.usage["reasoning_tokens"] == 60_000


def test_a_direct_call_is_not_flagged_as_a_batch():
    client = FakeClient([], [])
    completion = ask(provider(client, lambda: True))
    assert completion.text == "direct" and not completion.batch
    assert not client.created and len(client.streams) == 1


def test_a_batch_cancelled_before_it_ran_is_called_directly():
    needed = {"now": False}
    client = FakeClient(
        ["in_progress", "in_progress", "ended"],
        [SimpleNamespace(type="canceled")],
        on_poll=lambda poll: needed.update(now=poll >= 2),
    )
    completion = ask(provider(client, lambda: needed["now"]))
    assert client.cancelled == ["batch_1"] and len(client.streams) == 1
    assert completion.text == "direct" and not completion.batch


def test_a_batch_that_finished_before_the_cancel_is_used():
    client = FakeClient(["in_progress", "ended"], [succeeded()])
    needed = iter([False, True])
    completion = ask(provider(client, lambda: next(needed)))
    assert client.cancelled == ["batch_1"] and not client.streams
    assert completion.text == "batch" and completion.batch


def test_an_errored_request_raises_with_its_kind():
    def errored(kind):
        error = SimpleNamespace(type=kind, message="no")
        return SimpleNamespace(type="errored", error=SimpleNamespace(error=error))

    for kind, failure in (("invalid_request_error", PERMANENT), ("overloaded_error", FREE)):
        client = FakeClient(["ended"], [errored(kind)])
        with pytest.raises(ProviderError, match=kind) as raised:
            ask(provider(client, lambda: False))
        assert raised.value.kind == failure


def test_an_expired_request_is_submitted_again():
    client = FakeClient(["ended"], [SimpleNamespace(type="expired"), succeeded()])
    completion = ask(provider(client, lambda: False))
    assert len(client.created) == 2 and completion.text == "batch"


def test_a_polling_error_is_free_and_the_next_try_collects_the_batch_it_left():
    client = FakeClient([anthropic.APIConnectionError(request=None), "ended"], [succeeded()])
    slot = NotedSlot()
    with pytest.raises(ProviderError) as raised:
        ask_with(provider(client, lambda: False), slot)
    # not retried here: the preparation decides when (no try twice over), and nothing was paid
    assert raised.value.kind == FREE and len(client.polls) == 1
    assert slot.told == [("submitted", "batch_1")]
    completion = ask_with(provider(client, lambda: False), NotedSlot("batch_1"))
    assert completion.text == "batch" and len(client.created) == 1


def overloaded():
    import httpx

    request = httpx.Request("POST", "https://api.example/v1")
    response = httpx.Response(529, request=request, headers={"retry-after": "30"})
    return anthropic.APIStatusError("overloaded", response=response, body=None)


def test_a_failure_when_a_call_is_sent_has_its_kind():
    import httpx2 as httpx

    unsent = anthropic.APIConnectionError(request=None)
    unsent.__cause__ = httpx.ConnectError("refused")  # as the SDK raises it: from the cause
    failures = [
        (unsent, FREE),
        (anthropic.APIConnectionError(request=None), POSSIBLY_PAID),  # what was sent: unknown
        (httpx.ConnectError("refused"), FREE),
        (httpx.ReadError("cut"), POSSIBLY_PAID),  # sent, and the answer lost
        (overloaded(), FREE),
    ]
    for failure, kind in failures:
        client = FakeClient(["ended"], [succeeded()])

        def failing(*args, failure=failure, **kwargs):
            raise failure

        client.messages.batches.create = failing  # a batch's submission
        client.messages.stream = failing  # a direct call
        for direct in (False, True):
            with pytest.raises(ProviderError) as raised:
                ask(provider(client, lambda direct=direct: direct))
            assert raised.value.kind == kind, failure
            assert raised.value.status == (529 if failure is failures[-1][0] else None)
    assert raised.value.retry_after == 30


def test_a_failure_of_the_real_sdk_client_has_its_kind():
    import httpx2

    for failure, kind in (
        (httpx2.ConnectError("refused"), FREE),
        (httpx2.ReadError("cut"), POSSIBLY_PAID),
    ):

        def handler(request, failure=failure):
            raise failure

        client = anthropic.Anthropic(
            api_key="test",
            max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
        )
        for direct in (False, True):
            with pytest.raises(ProviderError) as raised:
                ask(provider(client, lambda direct=direct: direct))
            assert raised.value.kind == kind, (failure, direct)


def test_a_streamed_reply_ended_by_an_error_event_has_the_kind_of_its_error():
    import httpx2

    start = {
        "type": "message_start",
        "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 1},
        },
    }  # fmt: skip
    block = {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    }
    delta = {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "a"},
    }
    begun = [("content_block_start", block), ("content_block_delta", delta)]
    for error_type, before, kind in (
        ("overloaded_error", begun, POSSIBLY_PAID),  # tokens were made before it
        ("api_error", begun[:1], POSSIBLY_PAID),
        ("overloaded_error", [], FREE),  # before any content: nothing was made
        ("api_error", [], FREE),
        ("invalid_request_error", [], PERMANENT),
    ):
        error = {"type": "error", "error": {"type": error_type, "message": "no"}}
        events = [("message_start", start), *before, ("error", error)]
        body = "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events)

        def handler(request, body=body):
            return httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})

        client = anthropic.Anthropic(
            api_key="test",
            max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
        )
        with pytest.raises(ProviderError) as raised:
            ask(provider(client, lambda: True))  # a direct call: streamed
        assert raised.value.kind == kind, (error_type, before)


def test_the_sdk_retries_nothing_itself(monkeypatch):
    made = {}

    class Client:
        def __init__(self, **options):
            made.update(options)

    monkeypatch.setattr(anthropic, "Anthropic", Client)
    AnthropicProvider("claude-sonnet-5-5")
    assert made == {"max_retries": 0}


def test_a_request_the_api_refuses_when_it_is_sent_is_permanent():
    import httpx

    response = httpx.Response(400, request=httpx.Request("POST", "https://api.example/v1"))
    refusal = anthropic.BadRequestError("bad request", response=response, body=None)
    client = FakeClient(["ended"], [succeeded()])

    def refusing(*args, **kwargs):
        raise refusal

    client.messages.batches.create = refusing
    with pytest.raises(ProviderError) as raised:
        ask(provider(client, lambda: False))
    assert (raised.value.kind, raised.value.status) == (PERMANENT, 400)


class NotedSlot(BatchSlot):
    """A slot that lists what it was told."""

    def __init__(self, batch_id=None):
        self.batch_id = batch_id
        self.told = []

    def submitted(self, batch_id):
        self.told.append(("submitted", batch_id))

    def ended(self, batch_id, how):
        self.told.append(("ended", batch_id, how.split(":")[0]))


def ask_with(p, slot):
    return p.complete("SYSTEM", [{"role": "user", "content": "가"}], batch_slot=slot)


def test_a_call_notes_its_batch_in_its_slot_and_how_a_batch_without_a_reply_ended():
    client = FakeClient(["ended"], [succeeded()])
    slot = NotedSlot()
    ask_with(provider(client, lambda: False), slot)
    # a batch with a reply is ended by whoever stores the reply, once it is stored
    assert slot.told == [("submitted", "batch_1")]
    assert "batch_slot" not in client.created[0][0]["params"]

    client = FakeClient(["ended"], [SimpleNamespace(type="expired"), succeeded()])
    slot = NotedSlot()
    ask_with(provider(client, lambda: False), slot)
    assert slot.told == [
        ("submitted", "batch_1"),
        ("ended", "batch_1", "expired"),
        ("submitted", "batch_2"),
    ]

    client = FakeClient(["in_progress", "ended"], [SimpleNamespace(type="canceled")])
    needed = iter([False, True])
    slot = NotedSlot()
    assert ask_with(provider(client, lambda: next(needed)), slot).text == "direct"
    assert slot.told == [("submitted", "batch_1"), ("ended", "batch_1", "canceled")]


def test_a_batch_left_in_the_slot_by_a_stopped_process_is_collected_not_submitted_again():
    client = FakeClient(["in_progress", "ended"], [succeeded()])
    slot = NotedSlot("batch_1")
    completion = ask_with(provider(client, lambda: False), slot)
    assert completion.text == "batch" and completion.request_id == "batch_1"
    assert not client.created and client.polls == ["batch_1", "batch_1"] and slot.told == []


def test_a_left_batch_that_cannot_be_collected_is_ended_and_the_request_made_anew():
    def gone(poll):
        if client.polls[-1] == "batch_9":
            raise ValueError("no such batch")

    client = FakeClient(["ended"], [succeeded()], on_poll=gone)
    slot = NotedSlot("batch_9")
    completion = ask_with(provider(client, lambda: False), slot)
    assert completion.request_id == "batch_1" and len(client.created) == 1
    assert slot.told == [("ended", "batch_9", "not collected"), ("submitted", "batch_1")]


def test_a_left_batch_stays_in_its_slot_while_the_network_is_down():
    client = FakeClient([anthropic.APIConnectionError(request=None)], [])
    slot = NotedSlot("batch_1")
    with pytest.raises(ProviderError):
        ask_with(provider(client, lambda: False), slot)
    assert slot.told == [] and not client.created


def test_a_request_the_api_refuses_while_polling_is_raised():
    refusal = ValueError("not a network error")
    client = FakeClient([refusal], [])
    with pytest.raises(ValueError):
        ask(provider(client, lambda: False))


def test_other_providers_refuse_batch_calls():
    for name in ("openai-compatible", "openrouter"):
        with pytest.raises(Refusal, match="no batch calls"):
            make_provider(name, "some-model", direct_needed=lambda: False)
    assert isinstance(
        make_provider("fake", None, direct_needed=lambda: False).complete(
            "s", [{"role": "user", "content": "x"}]
        ),
        Completion,
    )


def test_calls_from_worker_threads_go_through_batches_unless_a_direct_call_is_needed(monkeypatch):
    """`calling_in_batches` is a process-wide switch: providers made in worker threads read it,
    and the direct-needed callable is asked per call."""
    from leveler.rewrite import roles
    from leveler.rewrite.roles import RoleSettings, calling_in_batches, provider_for
    from leveler.rewrite.together import run_together

    def three_calls(direct):
        client = FakeClient(["ended"], [succeeded()] * 3)
        monkeypatch.setattr(
            roles,
            "make_provider",
            lambda name, model, **options: AnthropicProvider(
                model,
                client=client,
                sleep=lambda seconds: None,
                **{"direct_needed": options["direct_needed"]},
            ),
        )
        with calling_in_batches(lambda: direct):
            completions = run_together(
                [lambda: ask(provider_for(RoleSettings())) for _ in range(3)]
            )
        return client, completions

    client, completions = three_calls(direct=False)
    assert len(client.created) == 3 and not client.streams and all(c.batch for c in completions)
    client, completions = three_calls(direct=True)
    assert len(client.streams) == 3 and not client.created and not any(c.batch for c in completions)
