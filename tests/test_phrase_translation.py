"""The English of card phrases: what is asked and in which order, what of a reply counts, what is
paid for, the store, and the back of a card. Made-up entries, and an account of the Batches API
without a network (`batch_account.py`)."""

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from batch_account import COST, ERRORED, EXPIRED, MODEL, USAGE, Account, Killed, anthropic, httpx2
from call_logs import logged_calls
from leveler.app import phrase_translation, word_sets
from leveler.app.phrase_english import PHRASE_ENGLISH_FILE, PhraseEnglish, PhraseEnglishError
from leveler.app.phrase_prompt import PHRASE_PROMPT, PHRASE_PROMPT_VERSION, PHRASE_REPLY_SCHEMA
from leveler.app.phrase_translation import (
    CALLS_FOLDER,
    PhraseToTranslate,
    PhraseTranslation,
    checked_reply,
    mixed,
    phrase_line,
)
from leveler.app.study_replay import replay_block
from leveler.app.word_fronts import WordFronts
from leveler.books.glossary.calls import Budget, CostCeilingReached
from leveler.cli import main
from leveler.errors import Refusal
from leveler.preparation.locks import working_on
from leveler.rewrite import paid_batch
from leveler.rewrite.paid_batch import OPEN_BATCH_FILE
from leveler.rewrite.providers import BATCH_POLL_SECONDS, FakeProvider, cost_usd
from leveler.rewrite.roles import DEFAULT_ROLES, PHRASE_TRANSLATOR, call_params
from leveler.stored import append_jsonl, read_jsonl
from leveler.study.fronts import PHRASE, Phrase, Sense
from test_fronts import easy, two_senses  # noqa: F401
from test_study_blocks import lines, session  # noqa: F401
from test_study_numbers import CHILD, COME, LAUGH, reader  # noqa: F401
from test_word_record import EYE, SNOW

SETTINGS = DEFAULT_ROLES[PHRASE_TRANSLATOR]
WORDS = {EYE, SNOW, LAUGH, COME}  # five phrases in all
PLENTY = 1.0


def reply(numbers_and_english) -> str:
    items = [{"n": number, "english": english} for number, english in numbers_and_english]
    return json.dumps({"items": items})


def lines_asked(body) -> dict[int, str]:
    rows = (line.split(" | ", 1) for line in body["messages"][0]["content"].split("\n"))
    return {int(number): line for number, line in rows}


def english_of(line: str) -> str:
    return f"English of {line.rsplit(' | ', 1)[-1]}".rstrip(".")


def whole(body) -> str:
    return reply((n, english_of(line)) for n, line in lines_asked(body).items())


class Translator:
    """Runs of the command on one reader, each as a process of its own."""

    def __init__(self, reader):  # noqa: F811
        self.reader = reader
        self.account = Account(whole)
        self.store = reader.settings.private_repo / PHRASE_ENGLISH_FILE
        self.calls_folder = reader.settings.private_repo / CALLS_FOLDER
        self.open_batch = self.calls_folder / OPEN_BATCH_FILE
        self.told: list[str] = []

    def translation(self, label="run", settings=SETTINGS) -> PhraseTranslation:
        fronts = WordFronts(self.reader)
        return PhraseTranslation(fronts, settings, label, self.account.provider, self.told.append)

    def run(self, words=WORDS, max_cost=PLENTY, **options):
        return self.translation(**options).run(words, max_cost)

    def most(self) -> float:
        translation = self.translation()
        return translation.most_a_call_can_cost(translation.work(WORDS))

    @property
    def rows(self) -> list[dict]:
        return read_jsonl(self.store)

    @property
    def paid(self) -> int:
        """The number of calls sent."""
        return sum(self.account.sent)


@pytest.fixture
def translator(reader) -> Translator:  # noqa: F811
    return Translator(reader)


@pytest.fixture
def two_a_call(monkeypatch):
    monkeypatch.setattr(phrase_translation, "PHRASES_PER_CALL", 2)


# ---- what is asked -----------------------------------------------------------------------------


def test_a_line_is_the_headword_the_meaning_the_definition_and_the_phrase(translator):
    translator.run()
    (request,) = translator.account.requests
    assert request["params"]["system"][0]["text"] == PHRASE_PROMPT
    asked = lines_asked(request["params"])
    assert list(asked) == [1, 2, 3, 4, 5]
    entry = translator.reader.dictionary.entries("웃다")["105"].senses[1]
    assert f"웃다 | {entry.equivalent} | {entry.definition} | 웃는 아이." in asked.values()


def test_a_cell_that_would_break_the_line_apart_raises(translator):
    fronts = WordFronts(translator.reader)
    phrase = replace(fronts.phrases(LAUGH)[0], text="웃는 | 아이.")
    with pytest.raises(ValueError, match="separator"):
        phrase_line(fronts, LAUGH, phrase)


def test_the_phrases_of_a_word_are_spread_and_the_order_is_always_the_same():
    def of(word, count):
        phrase = Phrase("a b", 0, 1, (), Sense("1", 1, "a"))
        return [PhraseToTranslate(word, phrase, f"{word} {n}") for n in range(count)]

    by_word = {f"w{number}": of(f"w{number}", 1 + number % 7) for number in range(40)}
    order = mixed(by_word)
    assert sorted(p.line for p in order) == sorted(p.line for ps in by_word.values() for p in ps)
    assert mixed(dict(reversed(by_word.items()))) == order
    assert not any(a.word == b.word for a, b in zip(order, order[1:], strict=False))


def test_a_request_of_the_batch_is_the_one_a_direct_call_would_send(translator):
    translator.run()
    (request,) = translator.account.requests
    params = call_params(SETTINGS, PHRASE_REPLY_SCHEMA)
    provider = translator.account.provider(SETTINGS)
    messages = request["params"]["messages"]
    direct = provider.request(PHRASE_PROMPT, messages, **params)
    assert request["params"] == direct
    assert direct["thinking"]["type"] == "adaptive" and direct["model"] == SETTINGS.model
    assert direct["output_config"]["effort"] == "high" and direct["max_tokens"] == 32_000
    assert direct["output_config"]["format"]["schema"] == PHRASE_REPLY_SCHEMA
    assert direct["system"][0]["cache_control"] == {"type": "ephemeral"}
    (record,) = logged_calls(translator.calls_folder)
    assert request["custom_id"] == record["request"]


# ---- what of a reply counts --------------------------------------------------------------------


def test_a_reply_is_whole_when_every_number_came_back_once_with_a_text():
    def checked(*pairs):
        return checked_reply(reply(pairs), {1, 2})

    assert checked((2, " b "), (1, "a")) == {1: "a", 2: "b"}
    assert checked((1, "a")) is None
    assert checked((1, "a"), (2, " ")) is None
    assert checked((1, "a"), (2, None)) is None
    assert checked((1, "a"), (2, "b"), (2, "c")) is None
    assert checked((1, "a"), (1, "a")) is None
    assert checked((1, "a"), (3, "c")) is None
    assert checked((1, "a"), (2, "b"), (3, "c")) is None
    for text in ("", "[]", '{"items": 1}', '{"items": [{"n": 1}]}', '{"items": [{"n": 1, "eng'):
        assert checked_reply(text, {1}) is None


def skips_a_line(body) -> str:
    """The second line is left out and the rest numbered without a gap: from there on each number
    has the English of the next line."""
    asked = list(lines_asked(body).values())
    return reply(enumerate(map(english_of, asked[:1] + asked[2:]), start=1))


def test_a_reply_that_is_not_whole_is_asked_for_once_more_in_the_next_round(translator, two_a_call):
    def second_call_skips_once(body):
        account = translator.account
        skips = len(account.batches) == 1 and body == account.requests[1]["params"]
        return skips_a_line(body) if skips else whole(body)

    translator.account.reply = second_call_skips_once
    outcome = translator.run()
    assert translator.account.sent == [3, 1] and outcome.replies == 4 and not outcome.unanswered
    assert translator.account.batches[1]["requests"] == [translator.account.requests[1]]
    assert outcome.spent == pytest.approx(4 * COST)
    assert len(translator.rows) == 5
    assert all(row["english"] == english_of(row["phrase"]) for row in translator.rows)
    (again,) = outcome.second_asks
    assert (again.call, again.phrases, again.whole) == (2, 2, True)
    assert sum(row["request"] == again.request for row in translator.rows) == 2
    assert [line for line in translator.told if "second ask," in line] == [str(again)]


def test_of_replies_that_skip_a_line_and_renumber_nothing_is_stored(translator):
    translator.account.reply = skips_a_line
    outcome = translator.run()
    assert translator.account.sent == [1, 1]  # and no third ask
    assert len(outcome.unanswered) == 5 and not translator.rows
    assert [again.whole for again in outcome.second_asks] == [False]
    # nor from the log; a later run asks them all again
    translator.account.reply = whole
    outcome = translator.run()
    assert outcome.from_log == 0 and translator.paid == 3 and not outcome.unanswered
    assert len(translator.rows) == 5
    assert all(row["english"] == english_of(row["phrase"]) for row in translator.rows)


def test_a_second_ask_the_ceiling_stops_is_named_too(translator):
    translator.account.reply = skips_a_line
    outcome = translator.run(max_cost=translator.most() + COST / 2)
    assert translator.paid == 1 and outcome.not_asked == 5 and "ceiling" in outcome.stopped
    assert [again.whole for again in outcome.second_asks] == [None]


def test_brackets_and_full_stops_are_counted_and_stay(translator):
    odd = {1: "(one)", 2: "two."}
    translator.account.reply = lambda body: reply((n, odd.get(n, "a")) for n in lines_asked(body))
    outcome = translator.run()
    assert (outcome.with_bracket, outcome.with_full_stop) == (1, 1)
    assert [row["english"] for row in translator.rows] == ["(one)", "two.", "a", "a", "a"]


def test_a_reply_cut_off_at_the_limit_is_asked_for_once_more(translator):
    translator.account.reply = lambda body: (
        whole(body) if len(translator.account.batches) == 2 else '{"items": [{"n": 1, "engl'
    )
    assert not translator.run().unanswered and translator.account.sent == [1, 1]


# ---- what is paid for --------------------------------------------------------------------------


def test_the_calls_go_out_in_one_batch_and_cost_half(translator, two_a_call):
    outcome = translator.run()
    assert translator.account.sent == [3] and outcome.stopped is None
    assert outcome.spent == pytest.approx(3 * COST)
    assert COST == pytest.approx(cost_usd(MODEL, USAGE) / 2)
    records = logged_calls(translator.calls_folder)
    assert [(r["batch"], r["request_id"]) for r in records] == [(True, "batch_1")] * 3
    assert all(r["cost_usd"] == pytest.approx(COST) for r in records)
    assert not translator.open_batch.exists()
    # each reply went to its own call, though the results come in another order
    assert all(row["english"] == english_of(row["phrase"]) for row in translator.rows)
    assert len(translator.rows) == 5
    assert any("batch_1 sent: 3 calls, at most $" in line for line in translator.told)


def test_the_most_a_call_can_cost_is_at_the_batch_price(translator):
    whole_reply_of_thinking = SETTINGS.max_tokens * 0.5 / 1e6 / 2
    assert whole_reply_of_thinking < translator.most() < 1.5 * whole_reply_of_thinking


def test_no_batch_is_sent_that_could_pass_the_ceiling(translator, two_a_call):
    most = translator.most()
    outcome = translator.run(max_cost=most * 0.99)
    assert not translator.account.asked  # nothing went out at all
    assert outcome.not_asked == 5 and "ceiling" in outcome.stopped and not outcome.spent

    outcome = translator.run(max_cost=2.99 * most)  # two fit; then, by what they cost, the third
    assert translator.account.sent == [2, 1] and outcome.stopped is None
    assert len(translator.rows) == 5


def test_a_round_is_sized_by_what_was_really_spent(translator, two_a_call):
    outcome = translator.run(max_cost=translator.most() + 1.5 * COST)
    assert translator.account.sent == [1, 1] and "ceiling" in outcome.stopped
    assert outcome.not_asked == 1 and len(translator.rows) == 4


def test_the_ceiling_that_is_named_for_one_batch_is_enough_for_it(translator, two_a_call):
    translation = translator.translation()
    said = translation.description(translation.work(WORDS))
    ceiling = float(said.rpartition("--max-cost ")[2])
    assert 3 * translator.most() <= ceiling < 3 * translator.most() + 0.01
    translator.run(max_cost=ceiling)
    assert translator.account.sent == [3]


def test_calls_that_fit_is_the_rule_of_check():
    for spent, largest, ceiling in ((0.0, 0.1, 0.3), (0.05, 0.1, 0.35), (0.0, 0.007, 4.893)):
        budget = Budget(ceiling, spent, largest)
        fit = budget.calls_that_fit(10_000)
        assert spent + fit * largest <= ceiling < spent + (fit + 1) * largest + 1e-9
        assert budget.calls_that_fit(1) == 1
    with pytest.raises(CostCeilingReached):
        Budget(0.1, 0.2, 0.1).calls_that_fit(3)


def test_a_ceiling_met_to_the_last_bit_sends_no_empty_batch(translator, two_a_call, monkeypatch):
    # after one reply `spent + most` is the ceiling, and yet the division says that none fits
    spent = cost_usd(MODEL, USAGE, batch=True)
    most = next(
        most
        for most in (0.0152 + step * 1e-7 for step in range(10_000))
        if int((spent + most - spent) / most) == 0
    )
    monkeypatch.setattr(PhraseTranslation, "most_a_call_can_cost", lambda *_: most)
    outcome = translator.run(max_cost=spent + most)
    assert translator.account.sent == [1] and "ceiling" in outcome.stopped
    assert outcome.not_asked == 3 and not translator.open_batch.exists()


def test_a_batch_holds_no_more_than_the_provider_takes(translator, two_a_call, monkeypatch):
    monkeypatch.setattr(phrase_translation, "BATCH_MAX_REQUESTS", 2)
    translator.run()
    assert translator.account.sent == [2, 1]


def test_a_request_that_errored_or_expired_costs_nothing_and_is_left_for_a_later_run(
    translator, two_a_call
):
    ends = iter([ERRORED, EXPIRED])
    odd = {}  # the state of the batch and its results tell the same

    def reply_of(body):
        key = json.dumps(body["messages"])
        if key not in odd:
            odd[key] = next(ends, None)
        return odd[key] or whole(body)

    translator.account.reply = reply_of
    outcome = translator.run()
    assert translator.account.sent == [3] and not outcome.second_asks and outcome.stopped is None
    assert outcome.replies == 1 and outcome.spent == pytest.approx(COST)
    assert sorted(outcome.failures) == ["errored: invalid_request_error: no", "expired"]
    assert len(outcome.unanswered) + len(translator.rows) == 5 and len(translator.rows) in (1, 2)
    translator.account.reply = whole
    outcome = translator.run()
    assert len(translator.rows) == 5 and translator.account.sent == [3, 2]


def test_no_answer_on_disk_is_paid_for_again(translator, two_a_call):
    translator.run({EYE, SNOW, LAUGH})
    before = translator.paid
    outcome = translator.run()  # more words: other calls than those in the log
    assert translator.paid == before + 1 and len(translator.rows) == 5
    # the store is lost, as after a mistake in writing it: everything comes from the log
    rows = translator.rows
    translator.store.unlink()
    outcome = translator.run(label="another-day")
    assert translator.paid == before + 1 and outcome.spent == 0 and outcome.from_log == 5
    assert sorted(map(json.dumps, translator.rows)) == sorted(map(json.dumps, rows))
    assert translator.run().english == []


def test_a_fault_after_the_reply_costs_no_second_call(translator, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(phrase_translation, "checked_reply", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            translator.run()
    assert translator.paid == 1 and not translator.rows
    assert translator.run().from_log == 5 and translator.paid == 1


def test_answers_of_other_settings_are_not_taken_from_the_log(translator):
    translator.run()
    translator.store.unlink()
    translator.run(settings=replace(SETTINGS, effort="medium"))
    assert translator.paid == 2
    assert {row["effort"] for row in translator.rows} == {"medium"}


def test_answers_of_another_prompt_are_not_taken_from_the_log(translator, monkeypatch):
    translator.run()
    translator.store.unlink()
    prompt = PHRASE_PROMPT + " Be brief."
    version = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    monkeypatch.setattr(phrase_translation, "PHRASE_PROMPT", prompt)
    monkeypatch.setattr(phrase_translation, "PHRASE_PROMPT_VERSION", version)
    assert translator.run().from_log == 0 and translator.paid == 2
    assert {row["prompt"] for row in translator.rows} == {version}


def test_a_provider_without_batches_is_refused_before_anything_is_sent(translator):
    translator.account.provider = lambda _settings: FakeProvider()
    with pytest.raises(Refusal, match="no batch calls"):
        translator.run()
    assert not translator.open_batch.exists()


# ---- stopped while a batch is under way --------------------------------------------------------


def raising(error):
    def fail():
        raise error

    return fail


def stopped_while_waiting(translator) -> None:
    translator.account.on_look = raising(Killed())
    with pytest.raises(Killed):
        translator.run()
    translator.account.on_look = lambda: None


def test_a_batch_left_by_a_stopped_run_is_collected_and_nothing_is_sent_again(
    translator, two_a_call
):
    stopped_while_waiting(translator)
    assert translator.account.sent == [3] and not translator.rows
    translation = translator.translation()
    work = translation.work(WORDS)
    assert (work.under_way, work.to_translate) == (5, 0)
    assert "5 (batch batch_1, 3 calls" in translation.description(work)
    outcome = translator.run(label="another-day")
    assert translator.account.sent == [3] and len(translator.rows) == 5
    assert outcome.spent == pytest.approx(3 * COST) and outcome.from_log == 5
    assert {row["log"] for row in translator.rows} == {"run"}  # the run that sent it
    assert not translator.open_batch.exists()


def test_a_batch_is_collected_also_by_a_run_for_other_words_or_settings(translator):
    stopped_while_waiting(translator)
    medium = replace(SETTINGS, effort="medium")
    assert translator.run({LAUGH}, settings=medium).replies == 2
    assert translator.account.sent == [1, 1]
    translator.store.unlink()
    assert translator.run().from_log == 5 and translator.account.sent == [1, 1]


def test_the_cost_of_a_collected_batch_counts_against_the_ceiling(translator, two_a_call):
    translator.account.on_look = raising(Killed())
    with pytest.raises(Killed):
        translator.run({EYE, SNOW})
    translator.account.on_look = lambda: None
    outcome = translator.run(max_cost=translator.most() + COST / 2)
    assert len(translator.account.batches) == 1 and "ceiling" in outcome.stopped
    assert outcome.spent == pytest.approx(COST) and outcome.not_asked == 3


def test_a_run_stopped_between_two_records_logs_none_twice(translator, two_a_call, monkeypatch):
    written = []

    def stop_at_the_second(path, record):
        if len(written) == 1:
            raise Killed
        written.append(append_jsonl(path, record))

    with monkeypatch.context() as patch:
        patch.setattr(paid_batch, "append_jsonl", stop_at_the_second)
        with pytest.raises(Killed):
            translator.run()
    assert len(logged_calls(translator.calls_folder)) == 1
    outcome = translator.run()
    assert len(logged_calls(translator.calls_folder)) == 3 and translator.account.sent == [3]
    assert outcome.spent == pytest.approx(3 * COST) and len(translator.rows) == 5


def test_the_wait_outlasts_a_network_that_is_down_for_a_while(translator, monkeypatch):
    failures = iter([httpx2.ConnectError("down"), httpx2.ReadError("cut")])

    def look():
        if error := next(failures, None):
            raise error

    translator.account.on_look = look
    assert translator.run().stopped is None and translator.account.sent == [1]
    # down for longer: the run ends, and the next collects the batch
    translator.store.unlink()
    monkeypatch.setattr(paid_batch, "FAILED_LOOKS", 3)
    translator.account.on_look = raising(httpx2.ConnectError("down"))
    medium = replace(SETTINGS, effort="medium")
    outcome = translator.run(settings=medium)
    assert "batch_2 is paid for" in outcome.stopped
    assert (outcome.under_way, outcome.not_asked) == (5, 0)
    translator.account.on_look = lambda: None
    assert len(translator.run(settings=medium).english) == 5
    assert translator.account.sent == [1, 1]


def test_results_that_are_gone_are_said_before_anything_is_paid_again(translator):
    stopped_while_waiting(translator)
    translator.account.archived = True
    outcome = translator.run()
    assert "batch_1" in outcome.stopped and "pays for, these calls again" in outcome.stopped
    assert translator.account.sent == [1] and outcome.not_asked == 5
    translator.account.archived = False
    assert len(translator.run().english) == 5 and translator.account.sent == [1, 1]


# ---- the answer to a submission is lost --------------------------------------------------------


def lose_the_answer(translator, error=None):
    translator.account.on_submission = raising(error or httpx2.ReadError("cut"))
    try:
        return translator.run()
    finally:
        translator.account.on_submission = lambda: None


def test_a_batch_whose_submission_got_no_answer_is_found_and_not_sent_again(translator, two_a_call):
    outcome = lose_the_answer(translator)
    assert "may have been created all the same" in outcome.stopped
    assert (outcome.under_way, outcome.not_asked) == (5, 0)
    # another batch of the same size, of other calls and newer
    others = [{**r, "custom_id": f"other-{n}"} for n, r in enumerate(translator.account.requests)]
    translator.account.add(others)
    outcome = translator.run()
    assert len(translator.account.batches) == 2  # that one and the first
    assert len(translator.rows) == 5 and outcome.spent == pytest.approx(3 * COST)
    assert {r["request_id"] for r in logged_calls(translator.calls_folder)} == {"batch_1"}


def test_a_process_killed_before_the_answer_to_its_submission_is_as_a_lost_answer(translator):
    with pytest.raises(Killed):
        lose_the_answer(translator, Killed())
    assert len(translator.run().english) == 5 and translator.account.sent == [1]


@pytest.fixture
def clock(translator, monkeypatch):
    """Time passes only while the code sleeps between two looks."""
    monkeypatch.setattr(
        paid_batch, "monotonic", lambda: translator.account.slept * BATCH_POLL_SECONDS
    )


def test_an_earlier_batch_of_the_same_calls_is_not_taken_for_the_lost_one(translator, clock):
    translator.account.reply = skips_a_line

    def lose_the_second():
        if translator.account.batches:
            raise httpx2.ReadError("cut")

    translator.account.before_submission = lose_the_second
    outcome = translator.run()
    assert translator.account.sent == [1] and outcome.under_way == 5
    translator.account.before_submission = lambda: None
    translator.account.reply = whole
    outcome = translator.run()
    assert translator.account.sent == [1, 1] and len(translator.rows) == 5
    assert outcome.replies == 1 and outcome.spent == pytest.approx(COST)


def test_a_submission_that_never_arrived_is_made_again_only_once_that_is_sure(translator, clock):
    translator.account.before_submission = raising(httpx2.ReadError("cut"))
    outcome = translator.run()
    assert "may have been created" in outcome.stopped and not translator.account.batches
    translator.account.before_submission = lambda: None
    translator.run()
    assert translator.account.sent == [1] and len(translator.rows) == 5
    assert any("never arrived" in line for line in translator.told)


def test_a_lost_batch_is_looked_for_10_minutes_however_old_its_note_is(
    translator, clock, monkeypatch
):
    long_ago = datetime.now(UTC) - timedelta(minutes=11)  # the wait for the answer took as long
    with monkeypatch.context() as patch:
        patch.setattr(paid_batch, "_now", lambda: long_ago)
        lose_the_answer(translator)
    translator.account.unlisted = 9 * 60 // BATCH_POLL_SECONDS  # listed after 9 minutes of looking
    translator.run()
    assert translator.account.sent == [1] and len(translator.rows) == 5


@pytest.mark.parametrize("hours", [9, -9])
def test_a_wrong_clock_does_not_hide_a_lost_batch(translator, clock, monkeypatch, hours):
    with monkeypatch.context() as patch:
        patch.setattr(paid_batch, "_now", lambda: datetime.now(UTC) + timedelta(hours=hours))
        lose_the_answer(translator)
        translator.run()
    assert translator.account.sent == [1] and len(translator.rows) == 5


def test_the_look_for_a_lost_batch_goes_back_a_few_days_only(translator, clock):
    lose_the_answer(translator)
    translator.account.batches[0]["created"] -= timedelta(days=8)
    translator.run()
    assert translator.account.sent == [1, 1]


def test_a_submission_that_surely_made_no_batch_leaves_nothing_to_look_for(translator):
    def refused(status):
        request = httpx2.Request("POST", "https://api.example/v1")
        response = httpx2.Response(status, request=request)
        return anthropic.APIStatusError("no", response=response, body=None)

    for error, open_after in (
        (httpx2.ConnectError("refused"), False),
        (refused(400), False),
        (refused(429), False),
        (refused(502), True),  # a server error may come after the batch was made
    ):
        provider = translator.account.provider(SETTINGS)
        provider.client = SimpleNamespace(
            messages=SimpleNamespace(
                batches=SimpleNamespace(create=lambda error=error, **_: raising(error)())
            )
        )
        translation = PhraseTranslation(
            WordFronts(translator.reader), SETTINGS, "run", lambda _, provider=provider: provider
        )
        outcome = translation.run(WORDS, PLENTY)
        assert translator.open_batch.exists() == open_after, error
        assert ("no batch was sent" in outcome.stopped) == (not open_after)


# ---- the store ---------------------------------------------------------------------------------


def test_a_row_says_what_it_is_of_and_what_wrote_it(translator):
    translator.run({LAUGH}, label="a-day")
    (record,) = logged_calls(translator.calls_folder)
    row = next(row for row in translator.rows if row["phrase"] == "웃는 아이.")
    assert row == {
        "word": LAUGH, "entry": "105", "sense": 1, "phrase": "웃는 아이.",
        "english": "English of 웃는 아이", "model": MODEL, "effort": "high",
        "prompt": PHRASE_PROMPT_VERSION, "time": record["time"], "log": "a-day",
        "request": record["request"],
    }  # fmt: skip


def test_a_row_has_the_sense_of_its_phrase(two_senses, translator):  # noqa: F811
    translator.run({LAUGH})
    senses = {"웃는 아이.": 1, "아이가 웃다.": 2, "웃는 눈이다.": 2}
    assert {row["phrase"]: row["sense"] for row in translator.rows} == senses
    fronts = WordFronts(translator.reader)
    for text, number in senses.items():
        front = {"kind": PHRASE, "text": text, "sense": {"entry": "105", "number": number}}
        assert fronts.back(LAUGH, front, "")["phrase_english"] == english_of(text)


def test_a_malformed_or_second_row_raises_at_every_look(translator):
    translator.run({LAUGH})
    good, content = translator.rows[0], translator.store.read_bytes()
    sense = Sense("105", 1, "laugh")
    bad_rows = [
        good, [], {**good, "phrase": "b", "english": " "}, {**good, "phrase": "b", "sense": "1"},
        {**good, "phrase": "b", "more": 1}, {k: v for k, v in good.items() if k != "model"},
    ]  # fmt: skip
    for bad in bad_rows:
        translator.store.write_bytes(content)
        store = PhraseEnglish(translator.reader.settings.private_repo)
        assert store.of(LAUGH, sense, good["phrase"]) == good["english"]
        with pytest.raises(PhraseEnglishError):
            store.add(bad)
        assert translator.store.read_bytes() == content
        append_jsonl(translator.store, bad)
        for _ in range(2):
            with pytest.raises(PhraseEnglishError):
                store.of(LAUGH, sense, good["phrase"])


# ---- the back of a card ------------------------------------------------------------------------


def test_the_back_has_the_english_of_its_phrase_once_there_is_one(easy):  # noqa: F811
    easy.blocks.settings.change({"phrase_front_share": 1.0})

    def backs(block):
        """(the phrase, its logged English, the English sent) of the cards for laughing."""
        cards = [i for i in block.items if i.word == LAUGH and i.with_reveal]
        assert cards and all(i.shown["front"]["kind"] == PHRASE for i in cards)
        return [
            (
                i.shown["front"]["text"],
                i.shown["back"]["phrase_english"],
                easy.blocks.shown_item(i).to_dict()["follow_up"]["phrase_english"],
            )
            for i in cards
        ]

    before = easy.play(4)
    assert {english for _, *both in backs(before) for english in both} == {None}
    Translator(easy.reader).run({LAUGH})  # the server goes on running
    easy.now = easy.due(LAUGH)
    after = easy.play(2)
    assert all(
        (logged, sent) == (english_of(text), english_of(text))
        for text, logged, sent in backs(after)
    )
    tests = [line for line in lines(easy, "item_shown") if line["action"] == "test"]
    assert tests and all(line["back"] is None for line in tests)
    for block in (before, after):  # the English plays no part in what is drawn
        assert all(choice.same for choice in replay_block(easy.reader, block.id))
    # an item logged before backs had the field was shown without
    old = next(item for item in before.items if item.with_reveal)
    del old.shown["back"]["phrase_english"]
    assert easy.blocks.shown_item(old).phrase_english is None


def test_a_bare_front_and_a_phrase_of_another_sense_have_no_english(translator):
    translator.run({LAUGH})
    fronts = WordFronts(translator.reader)
    front = {"kind": PHRASE, "text": "웃는 아이.", "sense": {"entry": "105", "number": 1}}
    assert fronts.back(LAUGH, front, "")["phrase_english"] == "English of 웃는 아이"
    bare = fronts.back(LAUGH, {**front, "kind": "bare", "text": "웃다"}, "")
    assert bare["phrase_english"] is None
    assert fronts.phrase_english.of(LAUGH, Sense("105", 2, "sneer"), "웃는 아이.") is None
    assert fronts.phrase_english.of(CHILD, Sense("105", 1, "laugh"), "웃는 아이.") is None


# ---- the sets of words and the command ---------------------------------------------------------


def test_the_sets_of_words(easy):  # noqa: F811
    easy.play(4)
    reader = easy.reader  # noqa: F811
    cards = word_sets.words_with_a_card(reader)
    assert cards == set(easy.blocks.state.cards) and LAUGH in cards
    assert cards <= word_sets.words_with_a_seen_answer(reader, easy.now)
    frequent = [word_sets.most_frequent_words(reader, count) for count in (1, 2, 3)]
    assert [len(words) for words in frequent] == [1, 2, 3]
    assert frequent[0] < frequent[1] < frequent[2]
    assert {CHILD, COME} <= word_sets.words_of_book(reader, "other")
    assert LAUGH in word_sets.words_of_book(reader, "story-rewrite")


@pytest.fixture
def command(translator, monkeypatch, capsys):
    """`leveler study translate-phrases` on the made-up reader; returns what it printed."""
    monkeypatch.setattr("leveler.app.cli.AppSettings", lambda: translator.reader.settings)
    monkeypatch.setattr(
        "leveler.rewrite.roles.make_provider",
        lambda *_, **__: translator.account.provider(SETTINGS),
    )

    def run(*arguments):
        main(["study", "translate-phrases", *arguments])
        return capsys.readouterr().out

    return run


def test_the_dry_run_counts_and_pays_and_writes_nothing(translator, command):
    said = command("--book", "story", "--dry-run")
    assert "phrases already translated: 0" in said and "in 1 calls" in said
    assert "ceiling needed to send all calls in one batch: --max-cost 0.01" in said
    private = translator.reader.settings.private_repo
    assert translator.paid == 0 and not translator.store.exists()
    assert not (private / CALLS_FOLDER).exists()


def test_the_command_translates_and_says_what_it_did(translator, command):
    said = command("--book", "story", "--max-cost", "1")
    count = len(translator.rows)
    assert count and f"stored: the English of {count} phrases" in said
    assert f"${COST:.4f} spent" in said
    assert f"phrases already translated: {count}" in command("--book", "story", "--dry-run")
    assert {row["log"] for row in translator.rows} == {datetime.now(UTC).date().isoformat()}


def test_the_model_is_set_in_the_file_of_step_settings_or_for_one_command(translator, command):
    path = translator.reader.settings.private_repo / "reader" / "step_settings.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"phrase_translator.max_tokens": 9000}), encoding="utf-8")
    command("--book", "story", "--max-cost", "1", "--role", "phrase_translator.effort=max")
    (request,) = translator.account.requests
    params = request["params"]
    assert (params["max_tokens"], params["output_config"]["effort"]) == (9000, "max")


@pytest.mark.parametrize(
    "arguments",
    [
        ("--cards",),  # neither a ceiling nor a dry run
        ("--cards", "--max-cost", "nan"),
        ("--cards", "--max-cost", "0"),
        ("--most-frequent", "-1", "--dry-run"),
        ("--max-cost", "1"),  # no words
        ("--book", "no-such-book", "--max-cost", "1"),
        ("--book", "story", "--max-cost", "0.001"),  # less than a call can cost
    ],
)
def test_what_the_command_refuses(translator, command, arguments):
    with pytest.raises(SystemExit) as refused:
        command(*arguments)
    assert refused.value.code and translator.paid == 0


def test_one_process_at_a_time_translates(translator, command):
    with working_on(
        translator.reader.settings.private_repo, "glosses", "phrase-english", []
    ) as held:
        assert held
        with pytest.raises(SystemExit, match="another process"):
            command("--book", "story", "--max-cost", "1")
    assert translator.paid == 0
