"""A run's call log as the memory of what was paid for (rewrite/paid.py, roles.Calls)."""

import argparse
import json

import pytest

from call_logs import logged_calls
from leveler.books.glossary.calls import Budget, CostCeilingReached
from leveler.rewrite import cli
from leveler.rewrite.paid import (
    BATCHES_FILE,
    COLLECTED,
    calls_path,
    paid_work_of,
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
    first, second = logged_calls(tmp_path)
    messages = [{"role": "user", "content": "가"}]
    digest = request_digest(first["settings"], "SYSTEM", messages, None)
    assert first["request"] == second["request"] == digest
    assert digest != request_digest(first["settings"], "SYSTEM", messages, {"type": "object"})
    assert not (tmp_path / BATCHES_FILE).exists()


def test_every_section_has_a_log_of_its_own_and_a_label_with_slashes_is_a_folder(tmp_path):
    calls, _ = process(tmp_path, ["one", "two", "three"])
    ask(calls, "가", "ch01-s01-aaaa"), ask(calls, "나", "ch01-s02-bbbb")
    ask(calls, "다", "story-rewrite/3/words")
    folder = tmp_path / "calls"
    assert sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()) == [
        "ch01-s01-aaaa.jsonl",
        "ch01-s02-bbbb.jsonl",
        "story-rewrite/3/words.jsonl",
    ]
    (record,) = read_jsonl(calls_path(tmp_path, "ch01-s02-bbbb"))
    assert record["section"] == "ch01-s02-bbbb" and record["reply"] == "two"


@pytest.mark.parametrize("label", ["", None, "/", "a//b", "../outside", "a/../b", "/etc/x", ".a"])
def test_a_call_without_a_usable_section_is_refused_before_it_is_paid_for(tmp_path, label):
    calls, provider = process(tmp_path, ["one"])
    with pytest.raises(ValueError, match="label"):
        ask(calls, "가", label)
    assert provider.calls == [] and logged_calls(tmp_path) == []


def test_a_log_that_holds_another_sections_call_is_refused(tmp_path):
    calls, _ = process(tmp_path, ["one"])
    ask(calls, "가", "section-1")
    calls_path(tmp_path, "section-1").rename(calls_path(tmp_path, "section-2"))
    with reusing_paid_work(), pytest.raises(ValueError, match="holds a call of 'section-1'"):
        ask(process(tmp_path, [])[0], "가", "section-2")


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
    records = logged_calls(tmp_path)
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


def test_a_command_run_as_a_step_of_reusing_work_goes_on_with_the_same_paid_work(tmp_path):
    with reusing_paid_work():
        calls, _ = process(tmp_path, ["one"])
        assert ask(calls, "A") == "one"
        with reusing_paid_work():  # its own process's reply is still not played back to it
            calls, provider = process(tmp_path, ["two"])
            assert ask(calls, "A") == "two" and len(provider.calls) == 1


@pytest.mark.parametrize(
    ("command", "reuses"),
    [
        ("breaks book --max-cost 1", True),
        ("breaks book --max-cost 1 --again", False),
        ("meanings book --chapter 0 --max-cost 1", True),
        ("meanings book --chapter 0 --max-cost 1 --remake", False),
        ("ambiguity book-rewrite --max-cost 1", True),
        ("run book --max-cost 1 --publish", True),
        ("run book --max-cost 1", False),  # an experiment
        ("quiz-filter directory --max-cost 1", False),
    ],
)
def test_a_typed_command_reuses_paid_work_unless_it_asks_for_new_answers(
    tmp_path, monkeypatch, command, reuses
):
    seen = []
    for name in ("_breaks", "_meanings", "_ambiguity", "_run", "_quiz_filter"):
        monkeypatch.setattr(cli, name, lambda args: seen.append(paid_work_of(tmp_path)))
    parser = argparse.ArgumentParser()
    cli.add_parser(parser.add_subparsers())
    args = parser.parse_args(["rewrite", *command.split()])
    args.handler(args)
    assert [work is not None for work in seen] == [reuses]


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
    assert logged_calls(tmp_path) == []  # paid for, and no reply yet

    with reusing_paid_work():
        client = FakeClient(["ended"], [succeeded()])
        assert ask(batch_calls(tmp_path, client), "A") == "batch"
        assert client.created == [] and client.polls == ["batch_1"]
    (record,) = logged_calls(tmp_path)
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
