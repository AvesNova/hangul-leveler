"""The batches of a directory (`rewrite/paid_batch.py`) by themselves: what is refused before it is
sent, and results that are not one for each call. The rest is in test_phrase_translation.py."""

from dataclasses import replace

import pytest

from batch_account import EXPIRED, Account, httpx2
from call_logs import logged_calls
from leveler.rewrite import paid_batch
from leveler.rewrite.paid_batch import OPEN_BATCH_FILE, PaidBatches
from leveler.rewrite.providers import BATCH_POLL_SECONDS, NoListedPrice
from leveler.rewrite.roles import RoleSettings

SETTINGS = RoleSettings(max_tokens=100)
TEXTS = ("a", "b", "c")


@pytest.fixture
def account() -> Account:
    return Account(lambda body: f"reply to {body['messages'][0]['content']}")


@pytest.fixture
def batches(account, tmp_path) -> PaidBatches:
    return PaidBatches(tmp_path, account.provider)


def submit(batches, texts=TEXTS, settings=SETTINGS) -> str:
    asked = [[{"role": "user", "content": text}] for text in texts]
    return batches.submit("run", "a role", settings, "SYSTEM", asked, {"type": "object"}, 1.0)


def logged(batches) -> list[tuple[str, str]]:
    records = logged_calls(batches.directory)
    return sorted((r["messages"][0]["content"], r["reply"]) for r in records)


def test_nothing_is_sent_while_a_batch_is_open(batches, account):
    submit(batches)
    with pytest.raises(RuntimeError, match="still to be collected"):
        submit(batches, ("d",))
    assert account.sent == [3] and len(batches.open.calls) == 3


def test_nothing_is_sent_while_a_batch_may_be_open(batches, account):
    def cut():
        raise httpx2.ReadError("cut")

    account.on_submission = cut
    with pytest.raises(Exception, match="Connection error"):
        submit(batches)
    with pytest.raises(RuntimeError, match="still to be collected"):
        submit(batches, ("d",))
    assert account.sent == [3]


def test_a_batch_without_calls_is_refused(batches, account):
    with pytest.raises(ValueError, match="without calls"):
        submit(batches, ())
    assert not account.asked and batches.open is None


def test_the_same_request_twice_is_refused(batches, account):
    with pytest.raises(ValueError, match="same request twice"):
        submit(batches, ("a", "a"))
    assert not account.asked and batches.open is None


def test_a_model_without_a_price_is_refused_before_anything_is_sent(batches, account):
    with pytest.raises(NoListedPrice):
        submit(batches, settings=replace(SETTINGS, model="no-such-model"))
    assert not account.asked and not (batches.directory / OPEN_BATCH_FILE).exists()


def missing(results):
    return results[1:]


def doubled(results):
    return [*results, results[0]]


def unknown(results):
    return [{**results[0], "custom_id": "stranger"}, *results[1:]]


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (missing, ["no result for {id}"]),
        (doubled, ["more than one for {id}"]),
        (unknown, ["no result for {id}", "not a call of it stranger"]),
    ],
)
def test_of_results_that_do_not_match_the_calls_the_others_are_kept(batches, account, change, said):
    submit(batches)
    first = account.requests[-1]["custom_id"]  # results come in reverse order
    account.results = change
    for _ in range(2):  # a second run stops there too, and logs nothing twice
        with pytest.raises(ValueError, match="not one for each of its calls") as raised:
            batches.collect()
        assert all(part.format(id=first) in str(raised.value) for part in said)
        assert logged(batches) == [("a", "reply to a"), ("b", "reply to b")]
        assert batches.open is not None
    account.results = lambda results: results  # whole at last
    assert len(batches.collect().costs) == 3 and batches.open is None
    assert logged(batches) == [(text, f"reply to {text}") for text in TEXTS]
    assert account.sent == [3]


def test_a_lost_batch_with_a_result_missing_is_still_the_lost_one(batches, account, monkeypatch):
    monkeypatch.setattr(paid_batch, "monotonic", lambda: account.slept * BATCH_POLL_SECONDS)

    def cut():
        raise httpx2.ReadError("cut")

    account.on_submission = cut
    with pytest.raises(Exception, match="Connection error"):
        submit(batches)
    account.results = missing
    with pytest.raises(ValueError, match="no result for"):
        batches.collect()
    assert batches.open.batch == "batch_1" and len(logged(batches)) == 2


def test_a_call_without_a_reply_is_a_result_too(batches, account):
    account.reply = lambda body: EXPIRED
    submit(batches)
    collected = batches.collect()
    assert not collected.costs and set(collected.failures.values()) == {EXPIRED}
    assert batches.open is None and not logged(batches)
