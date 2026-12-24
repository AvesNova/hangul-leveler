"""The terms pass's run loop, routing, backoff, CLI and consumers, with fake providers only."""

import json

import pytest

from glossary_runs import write_active_run
from leveler.books.annotation.steps import book_steps
from leveler.books.glossary.acceptance import (
    RECURRING_USES,
    UNEXPLAINED_USES_LIMIT,
    RunNotAccepted,
    check_run,
    unexplained_uses,
)
from leveler.books.glossary.calls import CallFailed, Prices, call_with_retries, waiting_out_outages
from leveler.books.glossary.listing import list_book_terms
from leveler.books.glossary.prompt import SCHEMA, SYSTEM_PROMPT
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import (
    ResumeRefused,
    RunRequest,
    StepFailed,
    run_step,
    run_terms_pass,
)
from leveler.books.glossary.store import RunStore, active_run, book_term_set, glossary_dir
from leveler.books.glossary.terms import TermList
from leveler.cli import main
from leveler.rewrite import roles
from leveler.rewrite.providers import (
    Completion,
    FakeProvider,
    ProviderError,
    json_schema_format,
    make_provider,
    openrouter_extras,
)
from leveler.text.resolver import Resolver

RESPONSE_FORMAT = json_schema_format("terms", SCHEMA)
BOOK = """# 첫 장

도윤은 푸른달 서점에서 일했다. 도윤이 루미나크를 보았다.

# 둘째 장

도윤에게 벨리니가 왔다. 푸른달이 밝았다.

# 셋째 장

루미나크가 날았다. 도윤은 웃었다.
"""
HELLO = [{"role": "user", "content": "hi"}]
EMPTY = {"names": [], "invented": [], "titles": [], "aliases": [], "updates": []}
# what the scripted model answers, by the chapter title found in the passage
REPLIES = {
    "첫 장": {
        "names": [
            {"term": "도윤", "description": "young man who runs a bakery"},
            {"term": "푸른달 서점", "description": "a bookshop"},
            {"term": "나무", "description": "not in the passage"},
        ],
        "invented": [
            {"term": "루미나크", "gloss": "glow moth", "description": "lights the market"}
        ],
    },
    "둘째 장": {
        "names": [{"term": "벨리니", "description": "a visitor"}],
        "aliases": [{"term": "푸른달", "of": "푸른달 서점"}],
    },
    "셋째 장": {"updates": [{"term": "도윤", "description": "head baker of the town"}]},
}


def never(text: str) -> tuple[str, ...]:
    """No word of a title is unmatched: a title gives no names."""
    return ()


def reply_for(passage: str) -> str:
    title = next(title for title in REPLIES if title in passage.split("\n")[0])
    return json.dumps({**EMPTY, **REPLIES[title]}, ensure_ascii=False)


def passage_of(messages) -> str:
    return messages[0]["content"].split("\n\nPassage:\n", 1)[1]


def scripted(**overrides):
    """A fake provider answering from REPLIES; `overrides` maps a chapter title to a Completion,
    an exception or a list of them (used in turn)."""
    seen: dict[str, int] = {}

    def answer(system, messages):
        if "\n\nPassage:\n" not in messages[0]["content"]:
            return '{"answers": []}'  # the chained ambiguity pass
        passage = passage_of(messages)
        title = next(title for title in REPLIES if title in passage.split("\n")[0])
        if title in overrides:
            options = overrides[title]
            options = options if isinstance(options, list) else [options]
            chosen = options[min(seen.get(title, 0), len(options) - 1)]
            seen[title] = seen.get(title, 0) + 1
            if isinstance(chosen, Exception):
                raise chosen
            return chosen
        return reply_for(passage)

    return FakeProvider("fake/model", fn=answer)


@pytest.fixture(scope="module")
def base(analyser, lexicon):
    return Resolver(analyser, lexicon)


@pytest.fixture
def book(tmp_path):
    path = tmp_path / "books" / "story" / "book.md"
    path.parent.mkdir(parents=True)
    path.write_text(BOOK, encoding="utf-8")
    return path


def request(book, **kwargs) -> RunRequest:
    return RunRequest(book_path=book, model="fake/model", **kwargs)


def run(book, base, provider, sleep=None, activate=False, **kwargs):
    """The whole making of a list (`list_book_terms`): its outcome, the run's store, the sleeps."""
    sleeps: list[float] = []
    outcome = list_book_terms(
        request(book, **kwargs),
        base,
        provider,
        activate=activate,
        sleep=sleep or sleeps.append,
        progress=lambda message: None,
    )
    return outcome, RunStore(glossary_dir(book) / outcome.terms.run_id), sleeps


# --- the run -----------------------------------------------------------------------------


def test_run_lists_terms_step_by_step_and_stores_everything(book, base):
    provider = scripted()
    outcome, store, _ = run(book, base, provider)
    assert (outcome.terms.steps_done, outcome.terms.stopped) == (3, None)

    terms = store.terms()
    assert [t.term for t in terms] == ["도윤", "푸른달 서점", "루미나크", "벨리니", "푸른달"]
    assert terms["루미나크"].gloss == "glow moth"
    assert terms["푸른달"].alias_of == "푸른달 서점" and terms["푸른달"].chapter == 1
    assert terms["도윤"].description == "head baker of the town"
    assert terms["도윤"].updates == [(3, "head baker of the town")]
    assert store.replay().to_json() == terms.to_json()

    first, second, third = store.records()
    assert first["problems"] == ["name 나무: not in passage"]
    assert [item["term"] for item in first["accepted"]] == ["도윤", "푸른달 서점", "루미나크"]
    # the running list goes into the next call; the system prompt is the same in every call
    assert "도윤 (name): young man who runs a bakery" in provider.calls[1][1][0]["content"]
    assert "(empty)" in provider.calls[0][1][0]["content"]
    assert {system for system, _ in provider.calls} == {SYSTEM_PROMPT}
    attempt = second["attempts"][0]
    assert (
        attempt["system"] == SYSTEM_PROMPT
        and attempt["request"] == provider.calls[1][1][0]["content"]
    )
    assert attempt["reply"] and attempt["finish_reason"] == "end_turn"
    for key in (
        "reasoning",
        "provider",
        "latency_ms",
        "network_errors",
        "rate_limit_waits",
        "cost_usd",
    ):
        assert key in attempt
    assert third["listed_before"] == 5

    assert active_run(glossary_dir(book)) == outcome.terms.run_id
    assert book_term_set(book, never) == set(t.term for t in terms)
    report = format_report(store)
    assert (
        "terms listed: 5" in report and "failed: 0" in report and "per 1,000 characters" in report
    )
    assert store.report_path.read_text(encoding="utf-8").strip() == report


def only_run(book, other: str | None = None) -> RunStore:
    """The store of the one run made in a book's glossary directory (but for run `other`)."""
    (directory,) = [
        path for path in glossary_dir(book).iterdir() if path.is_dir() and path.name != other
    ]
    return RunStore(directory)


def test_cut_off_and_unparseable_replies_are_retried_once(book, base):
    cut = Completion(reply_for("첫 장"), "m", stop_reason="length")
    outcome, store, _ = run(book, base, scripted(**{"첫 장": [cut, reply_for("첫 장")]}))
    assert outcome.terms.steps_done == 3 and len(store.records()[0]["attempts"]) == 2
    assert [a["kind"] for a in store.records()[0]["attempts"]] == ["first", "retry"]
    assert "parts" not in store.records()[0]

    # the first step is a title and one block: it cannot be cut, so two failures stop the run
    with pytest.raises(StepFailed, match="step 1 .*failed: .*one block"):
        run(book, base, scripted(**{"첫 장": [cut, "not json"]}))
    store = only_run(book, outcome.terms.run_id)
    (first,) = store.records()  # the later steps were not asked
    assert [a["status"] for a in first["attempts"]] == ["cut_off", "parse_error"]
    assert first["accepted"] == [] and first["status"] == "failed" and "failure" in first
    assert "step 1" in store.run()["stopped"]
    assert active_run(glossary_dir(book)) == outcome.terms.run_id  # the failed run is not activated


def test_a_step_that_errors_stops_the_run(book, base):
    failure = ProviderError("HTTP 503: down", retryable=True, status=503)
    sleeps: list[float] = []
    with pytest.raises(StepFailed, match="step 2"):
        run_terms_pass(request(book), base, scripted(**{"둘째 장": failure}), sleeps.append, print)
    records = only_run(book).records()
    assert [r["step"] for r in records] == [1, 2] and records[1]["status"] == "failed"
    assert [a["status"] for a in records[1]["attempts"]] == ["error", "error"]
    assert "503" in records[1]["attempts"][0]["error"]
    assert sleeps and set(sleeps) <= {2, 4, 8, 16, 32, 64}  # a 503 is not rate limiting


def test_a_request_the_api_refuses_stops_the_run(book, base):
    refusal = ProviderError("HTTP 401: bad key", retryable=False, status=401)
    with pytest.raises(CallFailed):
        run(book, base, scripted(**{"첫 장": refusal}))


def test_resume_continues_at_the_first_step_without_a_record(book, base):
    outcome, store, _ = run(book, base, scripted(), through_chapter=0)
    assert outcome.terms.steps_done == 1 and len(store.records()) == 1
    provider = scripted()
    resumed, store, _ = run(book, base, provider, resume=outcome.terms.run_id)
    assert resumed.terms.run_id == outcome.terms.run_id and resumed.terms.steps_done == 2
    assert len(provider.calls) == 2 and [r["step"] for r in store.records()] == [1, 2, 3]
    assert "도윤 (name)" in provider.calls[0][1][0]["content"]  # the list carried over
    again, _, _ = run(book, base, scripted(), resume=outcome.terms.run_id)
    assert again.terms.steps_done == 0


def test_step_range_and_chapter_limits(book, base):
    outcome, store, _ = run(book, base, scripted(), steps=(2, 3))
    assert [r["step"] for r in store.records()] == [2, 3]
    outcome, store, _ = run(book, base, scripted(), through_chapter=1)
    assert [r["step"] for r in store.records()] == [1, 2]


def test_resume_is_refused_for_other_settings_or_book_text(book, base):
    outcome, _, _ = run(book, base, scripted(), through_chapter=0)
    with pytest.raises(ResumeRefused, match="model"):
        run_terms_pass(
            RunRequest(book, "other/model", resume=outcome.terms.run_id), base, scripted(), print
        )
    book.write_text(BOOK + "\n끝.\n", encoding="utf-8")
    with pytest.raises(ResumeRefused, match="book_sha256"):
        run(book, base, scripted(), resume=outcome.terms.run_id)
    with pytest.raises(ResumeRefused, match="no run"):
        run(book, base, scripted(), resume="nonexistent")


def test_cost_ceiling_stops_before_the_call_that_could_pass_it(book, base):
    def costly(system, messages):
        return Completion(reply_for(passage_of(messages)), "m", "stop", {"cost_usd": 0.01})

    outcome, store, _ = run(book, base, FakeProvider(fn=costly), max_cost=0.015)
    assert outcome.terms.steps_done == 1 and "ceiling" in outcome.terms.stopped
    assert store.run()["stopped"] == outcome.terms.stopped
    resumed, _, _ = run(book, base, FakeProvider(fn=costly), resume=outcome.terms.run_id)
    assert resumed.terms.steps_done == 2 and resumed.terms.stopped is None
    assert "cost: $0.0300 (3 of 3 calls billed)" in format_report(store)


def test_a_book_without_an_active_run_gets_the_first_accepted_run_active_only(book, base):
    first, store, _ = run(book, base, scripted())
    second, _, _ = run(book, base, scripted())
    assert first.activated and not second.activated
    assert active_run(glossary_dir(book)) == first.terms.run_id
    third, _, _ = run(book, base, scripted(), activate=True)
    assert active_run(glossary_dir(book)) == third.terms.run_id != second.terms.run_id
    acceptance = store.run()["acceptance"]
    assert acceptance == first.acceptance and acceptance["passed"]
    assert (acceptance["steps"], acceptance["steps_done"]) == (3, 3)
    assert acceptance["recurring_unexplained_words"] == 0 and acceptance["failures"] == []
    assert "acceptance passed (3 of 3 steps; 0 recurring unexplained words" in format_report(store)


def test_a_run_that_does_not_cover_the_book_is_neither_judged_nor_activated(book, base):
    outcome, store, _ = run(book, base, scripted(), through_chapter=1, activate=True)
    assert outcome.acceptance is None and not outcome.activated
    assert "acceptance" not in store.run() and active_run(glossary_dir(book)) is None
    assert "acceptance: not judged" in format_report(store)
    resumed, _, _ = run(book, base, scripted(), resume=outcome.terms.run_id)  # the last chapter
    assert resumed.acceptance["passed"] and resumed.activated
    assert active_run(glossary_dir(book)) == outcome.terms.run_id


def test_a_list_that_leaves_a_recurring_word_unexplained_is_not_accepted(book, base):
    """The model lists nothing: 도윤, written four times, matches no dictionary entry."""
    nothing = FakeProvider("fake/model", fn=lambda system, messages: json.dumps(EMPTY))
    with pytest.raises(RunNotAccepted, match="FAILED: .*per 10,000 content words"):
        run(book, base, nothing)
    store = only_run(book)
    acceptance = store.run()["acceptance"]
    assert not acceptance["passed"] and acceptance["steps_done"] == 3
    assert acceptance["most_used"] == [["도윤", 4]]
    assert acceptance["recurring_unexplained_uses"] == 4
    assert acceptance["per_10000_content_words"] > UNEXPLAINED_USES_LIMIT
    assert active_run(glossary_dir(book)) is None  # kept, never active
    assert "acceptance FAILED" in store.report_path.read_text(encoding="utf-8")


def test_acceptance_counts_only_recurring_unexplained_words_against_the_whole_list(book, base):
    outcome, store, _ = run(book, base, scripted())
    steps = book_steps(BOOK)
    uses, content_words = unexplained_uses(steps, store.replay(), base)
    # a listed term is a name, and names are not content words
    assert "도윤" not in uses and content_words > 0
    assert all(count < RECURRING_USES for count in uses.values())
    uses, more_content_words = unexplained_uses(steps, TermList(), base)
    assert uses["도윤"] == 4 and more_content_words > content_words
    record = check_run(store, BOOK.replace("웃었다", "울었다"), base)
    assert record["failures"] == ["the run was made from another text of the book"]


# --- a failed step: asked in halves, then the run stops -----------------------------------

LONG_BOOK = """# 첫 장

도윤은 푸른달 서점에서 일했다.

도윤이 루미나크를 보았다. 푸른달이 밝았다.

# 둘째 장

벨리니가 왔다.
"""
FIRST_HALF = {
    **EMPTY,
    "names": [
        {"term": "도윤", "description": "young man who runs a bakery"},
        {"term": "푸른달 서점", "description": "a bookshop"},
    ],
}
SECOND_HALF = {
    **EMPTY,
    "invented": [{"term": "루미나크", "gloss": "glow moth", "description": "lights the market"}],
    "aliases": [{"term": "푸른달", "of": "푸른달 서점"}],
    "updates": [{"term": "도윤", "description": "head baker of the town"}],
}
LAST_CHAPTER = {**EMPTY, "names": [{"term": "벨리니", "description": "a visitor"}]}
BAD = "not json"
EMPTY_REPLY = json.dumps(EMPTY)


def as_json(reply: dict) -> str:
    return json.dumps(reply, ensure_ascii=False)


@pytest.fixture
def long_book(tmp_path):
    path = tmp_path / "books" / "story" / "book.md"
    path.parent.mkdir(parents=True)
    path.write_text(LONG_BOOK, encoding="utf-8")
    return path


def priced(text: str) -> Completion:
    return Completion(text, "m", "end_turn", {"cost_usd": 0.01})


def test_a_step_that_fails_whole_is_asked_in_halves(long_book, base):
    script = [BAD, BAD, as_json(FIRST_HALF), as_json(SECOND_HALF), as_json(LAST_CHAPTER)]
    provider = FakeProvider("fake/model", script=script)
    outcome, store, _ = run(long_book, base, provider)
    first, second = store.records()
    assert outcome.terms.steps_done == 2 and first["status"] == "ok" and first["parts"] == 2
    assert [a["kind"] for a in first["attempts"]] == [
        "first",
        "retry",
        "part 1 of 2",
        "part 2 of 2",
    ]
    assert "parts" not in second
    assert [item["kind"] for item in first["accepted"]] == [
        "name",
        "name",
        "invented",
        "alias",
        "update",
    ]
    # the list sent with the second half holds what the first half was accepted
    assert "도윤 (name): young man who runs a bakery" in provider.calls[3][1][0]["content"]
    assert "(empty)" in provider.calls[2][1][0]["content"]
    # the parts together: the list is what folding the whole record gives
    terms = store.terms()
    assert terms["도윤"].description == "head baker of the town" and terms["도윤"].updates == [
        (1, "head baker of the town")
    ]
    assert terms["푸른달"].alias_of == "푸른달 서점" and terms["루미나크"].gloss == "glow moth"
    assert store.replay().to_json() == terms.to_json()
    assert "cut in parts: 1" in format_report(store)


def test_run_step_leaves_the_callers_list_alone_and_folds_parts_on_a_copy(long_book, base):
    from leveler.books.annotation.steps import book_steps
    from leveler.books.glossary.calls import Budget
    from leveler.books.glossary.terms import TermList

    step = book_steps(LONG_BOOK)[0]
    provider = FakeProvider(
        "fake/model", script=[BAD, BAD, as_json(FIRST_HALF), as_json(SECOND_HALF)]
    )
    terms = TermList()
    record = run_step(step, terms, base, provider, Budget(), Prices(), lambda s: None)
    assert len(terms) == 0 and record["listed_before"] == 0 and record["parts"] == 2
    assert [item["term"] for item in record["accepted"]] == [
        "도윤", "푸른달 서점", "루미나크", "푸른달", "도윤",
    ]  # fmt: skip


def test_a_half_that_fails_twice_stops_the_run(long_book, base):
    script = [BAD, BAD, as_json(FIRST_HALF), BAD, BAD, as_json(LAST_CHAPTER)]
    provider = FakeProvider("fake/model", script=script)
    with pytest.raises(StepFailed, match="part 2 of 2 failed twice"):
        run(long_book, base, provider)
    assert len(provider.calls) == 5  # the second chapter was not asked
    store = only_run(long_book)
    (record,) = store.records()
    assert record["status"] == "failed" and record["accepted"] == []  # whole or not at all
    assert record["parts"] == 2
    assert [a["kind"] for a in record["attempts"]] == [
        "first", "retry", "part 1 of 2", "part 2 of 2", "part 2 of 2 retry",
    ]  # fmt: skip
    assert "step 1" in store.run()["stopped"] and "part 2 of 2" in store.run()["stopped"]
    assert len(store.terms()) == 0 and active_run(glossary_dir(long_book)) is None
    assert "failed: 1 [1]" in store.report_path.read_text(encoding="utf-8")


def test_resume_asks_the_failed_step_again_and_goes_on(long_book, base):
    failing = FakeProvider("fake/model", script=[priced(BAD)])
    with pytest.raises(StepFailed):
        run(long_book, base, failing)
    store = only_run(long_book)
    run_id = store.run_id
    whole = {**SECOND_HALF, "names": FIRST_HALF["names"]}
    script = [priced(as_json(whole)), priced(as_json(LAST_CHAPTER))]
    provider = FakeProvider("fake/model", script=script)
    outcome, store, _ = run(long_book, base, provider, resume=run_id)
    assert outcome.terms.steps_done == 2 and len(provider.calls) == 2
    assert [(r["step"], r["status"]) for r in store.records()] == [
        (1, "failed"),
        (1, "ok"),
        (2, "ok"),
    ]
    assert [t.term for t in store.terms()] == [
        "도윤",
        "푸른달 서점",
        "루미나크",
        "푸른달",
        "벨리니",
    ]
    report = format_report(store)
    assert "steps recorded: 2; failed: 0" in report
    # the paid attempts of the failed record stay in the cost: 6 calls of one cent
    assert "cost: $0.0600 (6 of 6 calls billed)" in report
    assert active_run(glossary_dir(long_book)) == run_id  # activated once it completed
    assert store.replay().to_json() == store.terms().to_json()


def test_a_run_that_went_on_past_a_failed_step_cannot_be_continued(book, base):
    outcome, store, _ = run(book, base, scripted(), through_chapter=1)
    records = store.records()
    records[0] = {**records[0], "status": "failed", "accepted": []}  # as the old code left it
    store.steps_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    with pytest.raises(ResumeRefused, match="went on past failed step 1.*new run"):
        run(book, base, scripted(), resume=outcome.terms.run_id)


def test_the_cost_ceiling_applies_before_every_part(long_book, base):
    provider = FakeProvider("fake/model", script=[priced(BAD)])
    outcome, store, _ = run(long_book, base, provider, max_cost=0.025)
    assert (
        outcome.terms.stopped
        and "ceiling" in outcome.terms.stopped
        and outcome.terms.steps_done == 0
    )
    (record,) = store.records()  # its paid attempts are kept, and it is asked again
    assert record["status"] == "failed" and len(record["attempts"]) == 2
    assert "cost: $0.0200" in format_report(store)


def test_cli_run_exits_non_zero_when_a_step_fails(book, lexicon_path, tmp_path, monkeypatch):
    use_provider(monkeypatch, FakeProvider("fake/model", script=[BAD]))
    with pytest.raises(SystemExit, match="step 1 .*failed"):
        main(["books", "glossary", "run", str(book), "--lexicon", str(lexicon_path),
              "--data-dir", str(tmp_path)])  # fmt: skip
    store = only_run(book)
    assert store.ambiguity_records() == [] and active_run(glossary_dir(book)) is None


# --- routing and rate limits -------------------------------------------------------------


def test_openrouter_routing_is_by_settings_not_host_names():
    extras = openrouter_extras("low", response_format=RESPONSE_FORMAT, quantizations=["fp8"])
    assert extras["provider"] == {
        "allow_fallbacks": True,
        "require_parameters": True,
        "data_collection": "deny",
        "quantizations": ["fp8"],
    }
    assert extras["response_format"]["json_schema"]["strict"] is True
    assert extras["reasoning"] == {"effort": "low"} and extras["usage"] == {"include": True}
    routed = openrouter_extras(ignore=["Slow Host"], quantizations=["fp8", "bf16"])["provider"]
    assert routed["ignore"] == ["Slow Host"] and routed["quantizations"] == ["fp8", "bf16"]
    assert "quantizations" not in openrouter_extras(quantizations=[])["provider"]  # any precision
    assert "quantizations" not in openrouter_extras()["provider"]  # other callers: any


def test_openrouter_provider_sends_the_routing_with_every_request():
    provider = make_provider(
        "openrouter", "vendor/model", effort="low", response_format=RESPONSE_FORMAT, ignore=["X"]
    )
    body = provider.request_body("system", [{"role": "user", "content": "u"}])
    assert body["provider"]["require_parameters"] and body["provider"]["ignore"] == ["X"]
    assert body["response_format"] == RESPONSE_FORMAT and body["reasoning"] == {"effort": "low"}
    plain = make_provider("openrouter", "vendor/model").request_body("s", [])  # e.g. rewrite
    assert plain["provider"]["data_collection"] == "deny" and "response_format" not in plain


def limited(times: int, status: int = 429):
    calls = []

    def fn(system, messages):
        calls.append(1)
        if len(calls) <= times:
            raise ProviderError(f"HTTP {status}: slow down", retryable=True, status=status)
        return "ok"

    return FakeProvider(fn=fn)


def test_a_429_waits_30_60_120_240_seconds_after_the_network_retries():
    sleeps: list[float] = []
    result = call_with_retries(limited(7), "s", HELLO, {}, sleeps.append)
    assert sleeps == [2, 4, 8, 16, 32, 64, 30] and result.rate_limit_waits == [30]
    assert result.completion.text == "ok" and len(result.network_errors) == 7

    sleeps.clear()
    with pytest.raises(CallFailed) as failure:
        call_with_retries(limited(10**6), "s", HELLO, {}, sleeps.append)
    assert failure.value.rate_limit_waits == [30, 60, 120, 240]
    network = [2, 4, 8, 16, 32, 64]
    assert sleeps == [*network, 30, *network, 60, *network, 120, *network, 240, *network]
    assert failure.value.status == 429 and failure.value.retryable

    sleeps.clear()  # other server errors get the network retries only
    with pytest.raises(CallFailed) as failure:
        call_with_retries(limited(10**6, 503), "s", HELLO, {}, sleeps.append)
    assert sleeps == [2, 4, 8, 16, 32, 64] and failure.value.rate_limit_waits == []


def test_a_writer_with_no_time_limit_waits_out_an_outage_of_hours(capsys):
    from leveler.rewrite.providers import OUTAGE_WAITS

    sleeps: list[float] = []
    with waiting_out_outages():
        result = call_with_retries(limited(40, 503), "s", HELLO, {}, sleeps.append)
    assert result.completion.text == "ok" and sleeps == list(OUTAGE_WAITS[:40])
    assert sum(sleeps) > 2.5 * 3600  # the outage lasted two and a half hours
    notes = capsys.readouterr().err
    assert "HTTP 503: slow down); trying again in 300 s" in notes
    assert "trying again in 32 s" not in notes  # only waits of a minute or more are reported

    sleeps.clear()  # a 429 is one more reason to wait, on the same schedule; then it fails
    with waiting_out_outages(), pytest.raises(CallFailed) as failure:
        call_with_retries(limited(10**6), "s", HELLO, {}, sleeps.append)
    assert sleeps == list(OUTAGE_WAITS) and failure.value.rate_limit_waits == []

    sleeps.clear()  # outside the block the short rules hold again
    with pytest.raises(CallFailed):
        call_with_retries(limited(10**6, 503), "s", HELLO, {}, sleeps.append)
    assert sleeps == [2, 4, 8, 16, 32, 64]


def test_rate_limit_waits_are_recorded_in_the_step_record(book, base):
    rate_limited = limited(7).fn

    def answer(system, messages):
        rate_limited(system, messages)  # raises 429 seven times
        return EMPTY_REPLY

    provider = FakeProvider(fn=answer)
    outcome, store, sleeps = run(book, base, provider, steps=(1, 1))
    attempt = store.records()[0]["attempts"][0]
    assert attempt["rate_limit_waits"] == [30] and len(attempt["network_errors"]) == 7
    assert "rate-limit waits 30 s" in format_report(store)


# --- consumers and the CLI ---------------------------------------------------------------


def test_consumers_read_the_active_run_and_ignore_names_txt(book, tmp_path):
    book.with_name("names.txt").write_text("민지\n", encoding="utf-8")
    assert book_term_set(book, never) == frozenset()
    write_active_run(book, ["도윤", "푸른달 서점"])
    assert book_term_set(book, never) == {"도윤", "푸른달 서점"}

    from leveler.books.glossary.reader import GlossaryRun

    assert GlossaryRun.load(book).terms.term_set(never) == {"도윤", "푸른달 서점"}


def test_a_term_applies_from_its_first_use_unless_it_is_also_a_word(tmp_path, base):
    from leveler.books.glossary.reader import GlossaryRun, shown_units
    from leveler.books.glossary.store import set_active
    from leveler.books.glossary.terms import KIND_INVENTED, KIND_NAME, Term, TermList

    path = tmp_path / "books" / "story" / "book.md"
    path.parent.mkdir(parents=True)
    first, second = "루미나크가 학교에 왔다.", "벨리니는 루미나크와 학교를 보았다."
    path.write_text(f"# 첫 장\n\n{first}\n\n# 둘째 장\n\n{second}\n", encoding="utf-8")
    store = RunStore(glossary_dir(path) / "20260101-000000-test")
    store.create({"run_id": store.run_id})
    # the model listed all three only in the second chapter's step
    listed = [
        Term("루미나크", KIND_INVENTED, "a made-up thing", 2, 1, gloss="lumina"),
        Term("벨리니", KIND_NAME, "a made-up name", 2, 1),
        Term("학교", KIND_NAME, "a made-up name that is also a word", 2, 1),
    ]
    store.write_terms(TermList(listed))
    set_active(glossary_dir(path), store.run_id)

    glossary = GlossaryRun.load(path)
    assert glossary.first_use == {"루미나크": 1, "학교": 1, "벨리니": 2}
    # 루미나크 is no word: a name from the step that first holds it. 학교 is a word: before the
    # step that listed it, it may be the ordinary word.
    assert glossary.names(base, 1) == {"루미나크"} and glossary.invented(base, 1) == {"루미나크"}
    assert glossary.names(base, 2) == {"루미나크", "벨리니", "학교"}
    units = {unit.term: unit for unit in shown_units(first, base, glossary, 1)}
    assert units["루미나크"].gloss == "lumina" and "학교" not in units


def use_provider(monkeypatch, provider):
    """Every provider the CLI makes from role settings is `provider`; the (name, model) asked
    for are appended to the list returned."""
    made: list[tuple[str, str]] = []

    def make(name, model, **options):
        made.append((name, model))
        return provider

    monkeypatch.setattr(roles, "make_provider", make)
    return made


def test_cli_run_report_activate_with_the_fake_provider(
    book, lexicon_path, tmp_path, capsys, monkeypatch
):
    use_provider(monkeypatch, scripted())
    common = ["--lexicon", str(lexicon_path), "--data-dir", str(tmp_path)]
    main(["books", "glossary", "run", str(book), *common])
    out = capsys.readouterr().out
    assert "3 steps recorded" in out
    assert "ambiguity pass of run" in out  # chained after the terms pass
    main(["books", "glossary", "report", str(book)])
    assert "terms listed: 5" in capsys.readouterr().out
    run_id = active_run(glossary_dir(book))
    main(["books", "glossary", "activate", str(book), "--run", run_id, *common])
    out = capsys.readouterr().out
    assert "acceptance passed" in out and f"active run: {run_id}" in out
    assert "루미나크" in book_term_set(book, never)
    # the text changed after the run: judged again at activation, and refused
    book.write_text(BOOK.replace("웃었다", "울었다"), encoding="utf-8")
    with pytest.raises(SystemExit, match="is not accepted"):
        main(["books", "glossary", "activate", str(book), "--run", run_id, *common])
    assert "made from another text" in capsys.readouterr().out
    assert not RunStore(glossary_dir(book) / run_id).run()["acceptance"]["passed"]
    other = book.parent.parent / "other" / "book.md"
    other.parent.mkdir()
    other.write_text(BOOK, encoding="utf-8")
    with pytest.raises(SystemExit, match="no --run"):
        main(["books", "glossary", "report", str(other)])


def test_cli_run_without_the_ambiguity_pass(book, lexicon_path, tmp_path, capsys, monkeypatch):
    use_provider(monkeypatch, scripted())
    main(
        ["books", "glossary", "run", str(book), "--no-ambiguity", "--lexicon", str(lexicon_path),
         "--data-dir", str(tmp_path)]
    )  # fmt: skip
    assert "ambiguity pass" not in capsys.readouterr().out
    store = RunStore(glossary_dir(book) / active_run(glossary_dir(book)))
    assert store.ambiguity_records() == []


def test_cli_run_takes_its_model_from_role_settings(
    book, lexicon_path, tmp_path, capsys, monkeypatch
):
    provider = scripted()
    made = use_provider(monkeypatch, provider)
    main(["books", "glossary", "run", str(book), "--lexicon", str(lexicon_path),
          "--data-dir", str(tmp_path)])  # fmt: skip
    assert made[0] == ("anthropic", "claude-haiku-5-5")
    assert provider.params[0] == {
        "max_tokens": 32000,
        "effort": "xhigh",
        "thinking": True,
        "schema": SCHEMA,
    }
    run_json = RunStore(glossary_dir(book) / active_run(glossary_dir(book))).run()
    assert run_json["settings"]["effort"] == "xhigh" and run_json["settings"]["max_tokens"] == 32000

    made.clear()  # another endpoint, changed one setting at a time; the chained pass has its own
    main(["books", "glossary", "run", str(book), "--lexicon", str(lexicon_path),
          "--data-dir", str(tmp_path), "--role", "terms.provider=openrouter",
          "--role", "terms.model=vendor/model", "--role", "ambiguity.effort=low"])  # fmt: skip
    assert made[0] == ("openrouter", "vendor/model")
    assert made[-1] == ("anthropic", "claude-haiku-5-5")  # the ambiguity pass: its own role
    with pytest.raises(SystemExit, match="unknown role"):
        main(["books", "glossary", "run", str(book), "--role", "words.effort=low"])


def test_intake_report_uses_the_active_run_terms(book, lexicon_path, tmp_path, capsys):
    write_active_run(book, ["루미나크"])
    main(["books", "check", str(book), "--lexicon", str(lexicon_path), "--data-dir", str(tmp_path)])
    assert "story" in capsys.readouterr().out


def test_reasoning_off_is_sent_explicitly():
    # without an explicit "none" the model thinks at its default effort
    assert openrouter_extras("none")["reasoning"] == {"effort": "none"}
