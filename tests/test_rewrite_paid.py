"""A run's call log as the memory of what was paid for (rewrite/paid.py, roles.Calls)."""

import json

import pytest

from leveler.books.glossary.calls import Budget, CostCeilingReached
from leveler.rewrite.paid import (
    BATCHES_FILE,
    CALLS_FILE,
    COLLECTED,
    request_digest,
    reusing_paid_work,
)
from leveler.rewrite.providers import AnthropicProvider, Completion, FakeProvider
from leveler.rewrite.roles import Calls, ReplyCutOff, RoleSettings
from leveler.stored import read_jsonl

ROLES = {"writer": RoleSettings(provider="fake", model="m")}
COST = 0.25


def reply(text: str, stop_reason: str = "end_turn") -> Completion:
    return Completion(text=text, model="m", stop_reason=stop_reason, usage={"cost_usd": COST})


def process(directory, replies, max_cost=None) -> tuple[Calls, FakeProvider]:
    """The `Calls` of a newly started process whose model gives `replies` in order."""
    provider = FakeProvider(script=[reply(text) for text in replies])
    return Calls(ROLES, directory, Budget(max_cost), lambda settings: provider), provider


def ask(calls: Calls, question: str, label: str = "section-1") -> str:
    return calls.text("writer", "SYSTEM", [{"role": "user", "content": question}], label).text


def test_a_request_is_made_again_when_paid_work_is_not_reused(tmp_path):
    for _ in range(2):
        calls, provider = process(tmp_path, ["one"])
        assert ask(calls, "가") == "one" and len(provider.calls) == 1 and calls.reused == 0
    first, second = read_jsonl(tmp_path / CALLS_FILE)
    messages = [{"role": "user", "content": "가"}]
    digest = request_digest(first["settings"], "SYSTEM", messages, None)
    assert first["request"] == second["request"] == digest
    assert digest != request_digest(first["settings"], "SYSTEM", messages, {"type": "object"})
    assert not (tmp_path / BATCHES_FILE).exists()


def test_a_process_started_again_reuses_the_replies_of_the_one_before_in_their_order(tmp_path):
    with reusing_paid_work():
        calls, provider = process(tmp_path, ["a1", "a2", "b1"])
        # the same request twice on purpose: a process is never answered from its own calls
        assert [ask(calls, "A"), ask(calls, "A"), ask(calls, "B")] == ["a1", "a2", "b1"]
        assert len(provider.calls) == 3 and calls.reused == 0 and calls.reuse_note() == ""

    with reusing_paid_work():  # the next process, after the first one was stopped
        calls, provider = process(tmp_path, ["new1", "new2", "new3"])
        assert [ask(calls, "A"), ask(calls, "A"), ask(calls, "B")] == ["a1", "a2", "b1"]
        assert provider.calls == []
        assert ask(calls, "A") == "new1"  # a third time: no stored reply is left for it
        assert ask(calls, "C") == "new2"
        assert ask(calls, "A", label="section-2") == "new3"  # another section's request
        assert calls.reused == 3 and calls.budget.spent == pytest.approx(6 * COST)
        assert calls.reuse_note() == "; 3 replies paid for earlier were reused ($0.750)"
    records = read_jsonl(tmp_path / CALLS_FILE)
    assert [record["reply"] for record in records] == ["a1", "a2", "b1", "new1", "new2", "new3"]


def test_a_reused_reply_counts_against_the_cost_ceiling(tmp_path):
    with reusing_paid_work():
        calls, _ = process(tmp_path, ["a", "b"])
        ask(calls, "A"), ask(calls, "B")
    with reusing_paid_work():
        calls, provider = process(tmp_path, ["c"], max_cost=0.6)
        ask(calls, "A"), ask(calls, "B")
        with pytest.raises(CostCeilingReached):  # 0.50 spent by the process before: no room
            ask(calls, "C")
        assert provider.calls == []


def test_a_reply_cut_off_at_the_output_limit_is_asked_for_again(tmp_path):
    with reusing_paid_work():
        provider = FakeProvider(script=[reply("half", "max_tokens")])
        calls = Calls(ROLES, tmp_path, Budget(None), lambda settings: provider)
        with pytest.raises(ReplyCutOff):
            ask(calls, "A")
    with reusing_paid_work():
        calls, provider = process(tmp_path, ["whole"])
        assert ask(calls, "A") == "whole" and len(provider.calls) == 1


def test_calls_of_one_process_to_one_directory_never_reuse_each_other_s_replies(tmp_path):
    with reusing_paid_work():
        first, _ = process(tmp_path, ["one"])
        assert ask(first, "A") == "one"
        second, provider = process(tmp_path, ["two"])  # made after `first` logged its call
        assert ask(second, "A") == "two" and len(provider.calls) == 1


@pytest.fixture
def FakeClient():
    """The fake Message Batches client of the batch-call tests (which need the SDK)."""
    pytest.importorskip("anthropic")
    import test_batch_calls

    return test_batch_calls.FakeClient


def succeeded():
    import test_batch_calls

    return test_batch_calls.succeeded()


def batch_calls(directory, client) -> Calls:
    provider = AnthropicProvider(
        "claude-haiku-5-5", client=client, direct_needed=lambda: False, sleep=lambda seconds: None
    )
    return Calls(ROLES, directory, Budget(None), lambda settings: provider)


def killed(poll):
    raise KeyboardInterrupt  # the process is stopped while it waits for its batch


def test_a_batch_left_by_a_stopped_process_is_collected_by_the_next(tmp_path, FakeClient):
    with reusing_paid_work():
        client = FakeClient(["in_progress"], [], on_poll=killed)
        with pytest.raises(KeyboardInterrupt):
            ask(batch_calls(tmp_path, client), "A")
    (line,) = read_jsonl(tmp_path / BATCHES_FILE)
    assert line["batch"] == "batch_1" and "ended" not in line
    assert not (tmp_path / CALLS_FILE).exists()  # paid for, and no reply yet

    with reusing_paid_work():
        client = FakeClient(["ended"], [succeeded()])
        assert ask(batch_calls(tmp_path, client), "A") == "batch"
        assert client.created == [] and client.polls == ["batch_1"]
    (record,) = read_jsonl(tmp_path / CALLS_FILE)
    assert record["request_id"] == "batch_1" and record["request"] == line["request"]
    assert read_jsonl(tmp_path / BATCHES_FILE)[1] | {"time": ""} == {
        "time": "",
        "batch": "batch_1",
        "ended": COLLECTED,
    }

    with reusing_paid_work():  # a third process: the reply is in the log, nothing is asked
        client = FakeClient([], [])
        assert ask(batch_calls(tmp_path, client), "A") == "batch"
        assert client.created == [] and client.polls == []


def test_two_calls_with_one_request_do_not_collect_the_same_left_batch(tmp_path, FakeClient):
    with reusing_paid_work():
        client = FakeClient(["in_progress"], [], on_poll=killed)
        with pytest.raises(KeyboardInterrupt):
            ask(batch_calls(tmp_path, client), "A")
    with reusing_paid_work():
        client = FakeClient(["ended"], [succeeded(), succeeded()])
        client.created.append("the first process's batch_1")
        calls = batch_calls(tmp_path, client)
        ask(calls, "A"), ask(calls, "A")
        assert client.polls == ["batch_1", "batch_2"] and len(client.created) == 2


def test_a_batch_whose_reply_is_in_the_log_is_not_collected_a_second_time(tmp_path, FakeClient):
    with reusing_paid_work():
        client = FakeClient(["ended"], [succeeded()])
        ask(batch_calls(tmp_path, client), "A")
    submitted, ended = (tmp_path / BATCHES_FILE).read_text().splitlines()
    assert json.loads(ended)["ended"] == COLLECTED
    # as if the process had been stopped between storing the reply and noting the batch's end
    (tmp_path / BATCHES_FILE).write_text(submitted + "\n")

    with reusing_paid_work():
        client = FakeClient(["ended"], [None, succeeded()])
        client.created.append("the first process's batch_1")
        calls = batch_calls(tmp_path, client)
        assert ask(calls, "A") == "batch" and client.polls == []  # the stored reply
        ask(calls, "A")  # a second answer is a new batch, not the first one read again
        assert client.polls == ["batch_2"]
