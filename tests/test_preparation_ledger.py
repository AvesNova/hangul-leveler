"""The ledger of paid calls (preparation/ledger.py), and paid replies of the glossary passes kept
as soon as they are in hand (rewrite/paid.py `paid_call`, glossary/attempts.py `ask`)."""

import pytest

from call_logs import logged_calls
from leveler.books.glossary.attempts import ask
from leveler.books.glossary.calls import Budget, Prices
from leveler.preparation.ledger import Booking, is_booked, ledger_path, read_ledger, spent
from leveler.preparation.parts import BREAKS, TERM_LIST
from leveler.rewrite.paid import BATCHES_FILE, CallLog, reusing_paid_work
from leveler.rewrite.providers import AnthropicProvider, Completion, FakeProvider
from leveler.rewrite.roles import Calls, RoleSettings
from leveler.stored import read_jsonl

ROLES = {"segmenter": RoleSettings(provider="fake", model="m")}
USAGE = {"input_tokens": 1000, "output_tokens": 200, "cost_usd": 0.01}


def reply(text: str) -> Completion:
    return Completion(text=text, model="m", stop_reason="end_turn", usage=USAGE)


def calls_of(private_repo, directory, provider) -> Calls:
    booking = Booking(private_repo, "invented-book", BREAKS, queued="2026-01-01T00:00:00+00:00")
    return Calls(ROLES, directory, Budget(None), lambda settings: provider, booking=booking)


def test_a_paid_call_is_booked_once_and_a_reused_reply_is_not_booked_again(tmp_path):
    directory = tmp_path / "books" / "invented-book" / "breaks"
    messages = [{"role": "user", "content": "문단"}]
    with reusing_paid_work():
        calls = calls_of(tmp_path, directory, FakeProvider(script=[reply("one")]))
        calls.text("segmenter", "SYSTEM", messages, "invented-book/0/breaks")
    (line,) = read_ledger(ledger_path(tmp_path, "invented-book"))
    assert line["book"] == "invented-book" and line["part"] == BREAKS
    assert line["label"] == "invented-book/0/breaks" and line["role"] == "segmenter"
    assert (line["input_tokens"], line["output_tokens"], line["cost_usd"]) == (1000, 200, 0.01)
    assert line["reasoning_tokens"] is None  # the reply did not report its thinking
    assert line["route"] == "direct" and line["queued"] == "2026-01-01T00:00:00+00:00"
    assert line["started"] <= line["finished"]
    assert line["log"] == "books/invented-book/breaks/calls/invented-book/0/breaks.jsonl"

    with reusing_paid_work():  # a process started again: the reply comes from the log
        provider = FakeProvider(script=[reply("never asked")])
        calls = calls_of(tmp_path, directory, provider)
        assert calls.text("segmenter", "SYSTEM", messages, "invented-book/0/breaks").text == "one"
        assert provider.calls == [] and calls.reused == 1
    assert len(read_ledger(ledger_path(tmp_path, "invented-book"))) == 1
    assert spent(read_ledger(ledger_path(tmp_path, "invented-book")), BREAKS) == 0.01


def test_a_call_is_looked_up_in_the_ledger_as_it_stands_now(tmp_path):
    """Also when the file was put back to an earlier state while the process ran."""
    directory = tmp_path / "books" / "invented-book" / "breaks"
    booking = Booking(tmp_path, "invented-book", BREAKS)
    ledger = ledger_path(tmp_path, "invented-book")

    def booked(line: dict) -> bool:
        log = tmp_path / line["log"]
        return is_booked(
            booking, request_id=None, log=log, label=line["label"], started=line["started"]
        )

    for section in range(2):
        messages = [{"role": "user", "content": f"문단 {section}"}]
        calls = calls_of(tmp_path, directory, FakeProvider(script=[reply("one")]))
        calls.text("segmenter", "SYSTEM", messages, f"invented-book/{section}/breaks")
    first, second = read_ledger(ledger)
    assert booked(first) and booked(second)
    ledger.write_text(ledger.read_text(encoding="utf-8").splitlines(True)[0], encoding="utf-8")
    assert booked(first) and not booked(second)


def test_the_thinking_a_reply_reports_is_in_the_call_log_the_ledger_and_the_attempt(tmp_path):
    log = CallLog(tmp_path / "run", Booking(tmp_path, "invented-book", TERM_LIST))
    thought = Completion("목록", "m", "end_turn", USAGE | {"reasoning_tokens": 150})
    attempt = glossary_ask(log, FakeProvider(script=[thought]))
    assert attempt["reasoning_tokens"] == 150
    (record,) = logged_calls(tmp_path / "run")
    assert record["usage"]["reasoning_tokens"] == 150
    (line,) = read_ledger(ledger_path(tmp_path, "invented-book"))
    assert (line["output_tokens"], line["reasoning_tokens"]) == (200, 150)


def test_a_reported_zero_and_no_report_of_the_thinking_stay_apart(tmp_path):
    """0 is a count the provider gave; null in the attempt and the ledger says it gave none."""
    log = CallLog(tmp_path / "run", Booking(tmp_path, "invented-book", TERM_LIST))
    script = [Completion("목록", "m", "end_turn", USAGE | {"reasoning_tokens": 0}), reply("목록")]
    provider = FakeProvider(script=script)
    attempts = [glossary_ask(log, provider) for _ in script]
    assert [attempt["reasoning_tokens"] for attempt in attempts] == [0, None]
    lines = read_ledger(ledger_path(tmp_path, "invented-book"))
    assert [line["reasoning_tokens"] for line in lines] == [0, None]


def test_a_reply_stored_without_its_thinking_is_reused_and_booked_as_not_reported(
    tmp_path, monkeypatch
):
    """A reply logged before the thinking was recorded, whose process stopped before booking it."""
    from leveler.rewrite import paid

    log = CallLog(tmp_path / "run", Booking(tmp_path, "invented-book", TERM_LIST))

    def stopped(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, reusing_paid_work(), pytest.raises(KeyboardInterrupt):
        patch.setattr(paid, "book_call", stopped)
        glossary_ask(log, FakeProvider(script=[reply("목록")]))
    (record,) = logged_calls(tmp_path / "run")
    assert "reasoning_tokens" not in record["usage"]

    with reusing_paid_work():
        attempt = glossary_ask(log, FakeProvider(script=[]))
    assert attempt["reply"] == "목록" and attempt["reasoning_tokens"] is None
    (line,) = read_ledger(ledger_path(tmp_path, "invented-book"))
    assert line["reasoning_tokens"] is None


def test_a_reply_logged_and_never_booked_is_booked_when_it_is_reused(tmp_path, monkeypatch):
    """A process stopped between the call log and the ledger leaves a paid reply unbooked; the
    next process that reuses it books it, once."""
    from leveler.rewrite import paid

    directory = tmp_path / "books" / "invented-book" / "breaks"
    messages = [{"role": "user", "content": "문단"}]

    def stopped(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, reusing_paid_work(), pytest.raises(KeyboardInterrupt):
        patch.setattr(paid, "book_call", stopped)
        calls_of(tmp_path, directory, FakeProvider(script=[reply("one")])).text(
            "segmenter", "SYSTEM", messages, "invented-book/0/breaks"
        )
    assert len(logged_calls(directory)) == 1
    assert read_ledger(ledger_path(tmp_path, "invented-book")) == []

    for _ in range(2):  # two later processes: the first books it, the second finds it booked
        with reusing_paid_work():
            calls = calls_of(tmp_path, directory, FakeProvider(script=[]))
            calls.text("segmenter", "SYSTEM", messages, "invented-book/0/breaks")
    (line,) = read_ledger(ledger_path(tmp_path, "invented-book"))
    assert line["label"] == "invented-book/0/breaks" and line["cost_usd"] == 0.01


def glossary_ask(log: CallLog, provider, parse=lambda text: text):
    return ask("first", "SYSTEM", "단계", provider, Budget(None), Prices(), parse,
               None, log=log, label="step-1", role="terms")  # fmt: skip


def test_an_attempt_is_logged_and_booked_before_its_step_is_recorded(tmp_path):
    """A crash after an attempt and before its step's record loses no paid reply: the reply is
    in the run's call log, and the next process (reusing paid work) is answered from it."""
    run_dir = tmp_path / "books" / "invented-book" / "glossary" / "run-1"
    log = CallLog(run_dir, Booking(tmp_path, "invented-book", TERM_LIST))

    def crash(text):
        raise KeyboardInterrupt  # the process is stopped after the reply came, before any record

    with reusing_paid_work(), pytest.raises(KeyboardInterrupt):
        glossary_ask(log, FakeProvider(script=[reply("목록")]), crash)
    (record,) = logged_calls(run_dir)
    assert record["reply"] == "목록" and record["section"] == "step-1"
    assert record["role"] == "terms" and record["cost_usd"] == 0.01
    (line,) = read_ledger(ledger_path(tmp_path, "invented-book"))
    assert (
        line["part"] == TERM_LIST
        and line["log"] == "books/invented-book/glossary/run-1/calls/step-1.jsonl"
    )

    with reusing_paid_work():
        provider = FakeProvider(script=[reply("never asked")])
        attempt = glossary_ask(log, provider)
    assert provider.calls == [] and attempt["status"] == "ok" and attempt["reply"] == "목록"
    assert attempt["cost_usd"] == 0.01  # charged again to this process's ceiling, not booked
    assert len(read_ledger(ledger_path(tmp_path, "invented-book"))) == 1


@pytest.fixture
def FakeClient():
    """The fake Message Batches client of the batch-call tests (which need the SDK)."""
    pytest.importorskip("anthropic")
    import test_batch_calls

    return test_batch_calls.FakeClient


def killed(poll):
    raise KeyboardInterrupt  # the process is stopped while it waits for its batch


def test_a_batch_an_attempt_submits_is_noted_and_collected_by_the_next_process(
    tmp_path, FakeClient
):
    """The ambiguity pass calls in batches inside the writer: a batch it submitted and never
    read is owed a reply, which the next process collects instead of paying again."""
    import test_batch_calls

    log = CallLog(tmp_path / "glossary")

    def batch_provider(client):
        return AnthropicProvider("claude-haiku-5-5", client=client, direct_needed=lambda: False,
                                 sleep=lambda seconds: None)  # fmt: skip

    with reusing_paid_work(), pytest.raises(KeyboardInterrupt):
        glossary_ask(log, batch_provider(FakeClient(["in_progress"], [], on_poll=killed)))
    (line,) = read_jsonl(tmp_path / "glossary" / BATCHES_FILE)
    assert line["batch"] == "batch_1" and "ended" not in line

    with reusing_paid_work():
        client = FakeClient(["ended"], [test_batch_calls.succeeded()])
        attempt = glossary_ask(log, batch_provider(client))
    assert client.created == [] and attempt["status"] == "ok" and attempt["batch"] is True
    (record,) = logged_calls(tmp_path / "glossary")
    assert record["request_id"] == "batch_1"


def test_a_direct_call_is_noted_while_it_is_under_way_and_a_note_left_behind_is_found(tmp_path):
    import json
    import subprocess
    import sys

    import anthropic
    import httpx2

    from leveler.preparation.ledger import IN_FLIGHT_DIR, left_behind

    in_flight = tmp_path / "rewrites" / "invented-book" / IN_FLIGHT_DIR
    seen = []
    message = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": "다 됐다"}], "stop_reason": "end_turn",
        "stop_sequence": None, "usage": {"input_tokens": 3, "output_tokens": 2},
    }  # fmt: skip
    events = [
        ("message_start", {"type": "message_start", "message": {**message, "content": []}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": "다 됐다"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                           "usage": {"output_tokens": 2}}),
        ("message_stop", {"type": "message_stop"}),
    ]  # fmt: skip

    def handler(request):
        seen.extend(json.loads(path.read_text())["label"] for path in in_flight.glob("*.json"))
        body = "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events)
        return httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})

    client = anthropic.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    provider = AnthropicProvider("claude-haiku-5-5", client=client)
    calls = calls_of(tmp_path, tmp_path / "breaks", provider)
    calls.text("segmenter", "SYSTEM", [{"role": "user", "content": "문단"}], "b/0/breaks")
    assert seen == ["b/0/breaks"]  # written before the request went
    assert list(in_flight.glob("*.json")) == []  # removed once the reply was stored and booked

    gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)  # fmt: skip
    note = {"part": BREAKS, "label": "b/0/breaks", "log": "x", "pid": int(gone.stdout),
            "started": "2026-01-01T00:00:00+00:00"}  # fmt: skip
    (in_flight / "left.json").write_text(json.dumps(note))
    assert [found for _, found in left_behind(tmp_path, "invented-book")] == [note]


def test_a_fault_of_the_code_after_a_direct_request_went_leaves_no_note_and_says_it_was_sent(
    tmp_path,
):
    from leveler.preparation.ledger import IN_FLIGHT_DIR
    from leveler.rewrite.providers import FaultAfterSending

    class Faulty:  # sends its request, then cannot read the reply
        name, model = "anthropic", "claude-haiku-5-5"

        def __init__(self, sent: bool):
            self.sent = sent

        def complete(self, system, messages, **params):
            if self.sent:
                params["direct_note"].sending()
            raise KeyError("content")

    in_flight = tmp_path / "rewrites" / "invented-book" / IN_FLIGHT_DIR
    messages = [{"role": "user", "content": "문단"}]
    for sent, raised in ((True, FaultAfterSending), (False, KeyError)):
        calls = calls_of(tmp_path, tmp_path / "breaks", Faulty(sent))
        with pytest.raises(raised) as fault:
            calls.text("segmenter", "SYSTEM", messages, "b/0/breaks")
        assert "content" in str(fault.value)
        assert list(in_flight.glob("*.json")) == []  # not counted again as left behind


def test_notes_left_behind_are_counted_once_by_two_checks_at_once(tmp_path):
    import json
    import subprocess
    import sys
    import threading
    import time

    from leveler.preparation.ledger import IN_FLIGHT_DIR, count_left_behind

    gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)  # fmt: skip
    in_flight = tmp_path / "rewrites" / "invented-book" / IN_FLIGHT_DIR
    in_flight.mkdir(parents=True)
    note = {"part": BREAKS, "label": "b/0/breaks", "log": "x", "pid": int(gone.stdout),
            "started": "2026-01-01T00:00:00+00:00"}  # fmt: skip
    (in_flight / "left.json").write_text(json.dumps(note))
    counted = []

    def count(found):
        time.sleep(0.05)  # the other check looks meanwhile
        counted.append(found)

    checks = [
        threading.Thread(target=count_left_behind, args=(tmp_path, "invented-book", count))
        for _ in range(2)
    ]
    for check in checks:
        check.start()
    for check in checks:
        check.join()
    assert counted == [note] and list(in_flight.glob("*.json")) == []
    assert count_left_behind(tmp_path, "invented-book", count) == 0
