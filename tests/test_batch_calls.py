"""Message Batches calls of the Anthropic provider, against a fake client (no network)."""

from types import SimpleNamespace

import pytest

from leveler.rewrite.providers import (
    BATCH_POLL_SECONDS,
    AnthropicProvider,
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


def test_an_errored_request_raises_with_the_right_retryability():
    def errored(kind):
        error = SimpleNamespace(type=kind, message="no")
        return SimpleNamespace(type="errored", error=SimpleNamespace(error=error))

    for kind, retryable in (("invalid_request_error", False), ("overloaded_error", True)):
        client = FakeClient(["ended"], [errored(kind)])
        with pytest.raises(ProviderError, match=kind) as raised:
            ask(provider(client, lambda: False))
        assert raised.value.retryable is retryable


def test_an_expired_request_is_submitted_again():
    client = FakeClient(["ended"], [SimpleNamespace(type="expired"), succeeded()])
    completion = ask(provider(client, lambda: False))
    assert len(client.created) == 2 and completion.text == "batch"


def test_a_polling_error_is_polled_again_not_submitted_again():
    failure = anthropic.APIConnectionError(request=None)
    client = FakeClient([failure, "in_progress", failure, "ended"], [succeeded()])
    sleeps = []
    completion = ask(provider(client, lambda: False, sleeps))
    assert len(client.created) == 1 and completion.text == "batch"
    assert len(client.polls) == 4 and len(sleeps) == 3


def test_a_request_the_api_refuses_while_polling_is_raised():
    refusal = ValueError("not a network error")
    client = FakeClient([refusal], [])
    with pytest.raises(ValueError):
        ask(provider(client, lambda: False))


def test_other_providers_refuse_batch_calls():
    for name in ("openai-compatible", "openrouter"):
        with pytest.raises(SystemExit, match="no batch calls"):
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
