"""The terms pass's run loop, routing, backoff, CLI and consumers, with fake providers only."""

import json
from collections import Counter
from dataclasses import asdict

import pytest

from glossary_runs import (
    BOOK,
    EMPTY,
    MISSING_NAME,
    NOTHING,
    REPLIES,
    activate_for_whole_book,
    never,
    only_run,
    passage_of,
    reply_for,
    request,
    run,
    scripted,
    use_provider,
    write_active_run,
)
from leveler.books.annotation.steps import (
    DEFAULT_STEP_CHARACTERS,
    book_steps,
    last_chapter,
    listed_through_chapter,
)
from leveler.books.glossary import listing
from leveler.books.glossary import run as run_module
from leveler.books.glossary.acceptance import (
    RECURRING_USES,
    SMALLEST_JUDGED_TEXT,
    UNEXPLAINED_USES_LIMIT,
    UNJUDGED_USES_LIMIT,
    RunNotAccepted,
    allowed_uses,
    check_run,
    walk_unexplained,
)
from leveler.books.glossary.calls import timed_call
from leveler.books.glossary.listing import (
    replacement_chapter,
    run_in_progress,
)
from leveler.books.glossary.prompt import PROMPT_VERSION, SCHEMA, SYSTEM_PROMPT
from leveler.books.glossary.reader import GlossaryRun
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import (
    ResumeRefused,
    RunRequest,
    StepFailed,
    run_step,
    run_terms_pass,
)
from leveler.books.glossary.store import (
    ActiveList,
    RunStore,
    active_list,
    active_run,
    glossary_dir,
    list_of_another_text,
    replacements,
    set_active,
    sha256_text,
)
from leveler.books.glossary.terms import TermList
from leveler.cli import main
from leveler.rewrite.paid import CallLog
from leveler.rewrite.providers import (
    FREE,
    PERMANENT,
    Completion,
    FakeProvider,
    ProviderError,
    json_schema_format,
    make_provider,
    openrouter_extras,
)
from leveler.rewrite.roles import DEFAULT_ROLES, RECALL, TERMS
from leveler.text.resolver import Resolver

PIPELINE = asdict(DEFAULT_ROLES[TERMS])  # the role settings the preparation makes lists with
# 벨리니, a name of the second chapter, written 33 times there: unlisted, it fails acceptance
MUCH_USED_NAME = BOOK.replace(
    "푸른달이 밝았다.", "벨리니는 웃었다. 벨리니가 갔다. " * 16 + "푸른달이 밝았다."
)

RESPONSE_FORMAT = json_schema_format("terms", SCHEMA)
HELLO = [{"role": "user", "content": "hi"}]


@pytest.fixture(scope="module")
def base(analyser, lexicon):
    return Resolver(analyser, lexicon)


@pytest.fixture
def book(tmp_path):
    path = tmp_path / "books" / "story" / "book.md"
    path.parent.mkdir(parents=True)
    path.write_text(BOOK, encoding="utf-8")
    return path


# --- the run -----------------------------------------------------------------------------


def test_run_lists_terms_step_by_step_and_stores_everything(book, base):
    provider = scripted()
    outcome, store = run(book, base, provider)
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
        "cost_usd",
    ):
        assert key in attempt
    assert third["listed_before"] == 5

    assert active_run(glossary_dir(book)) == outcome.terms.run_id
    assert GlossaryRun.load(book).terms.term_set(never) == set(t.term for t in terms)
    report = format_report(store)
    assert (
        "terms listed: 5" in report and "failed: 0" in report and "per 1,000 characters" in report
    )
    assert store.report_path.read_text(encoding="utf-8").strip() == report


def test_cut_off_and_unparseable_replies_are_retried_once(book, base):
    cut = Completion(reply_for("첫 장"), "m", stop_reason="length")
    outcome, store = run(book, base, scripted(**{"첫 장": [cut, reply_for("첫 장")]}))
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


def test_a_failed_request_stops_the_run_with_its_kind_and_a_resume_goes_on(book, base):
    """No call is asked again here: the preparation decides when (preparation/retry.py)."""
    failure = ProviderError("HTTP 503: down", FREE, status=503)
    with pytest.raises(ProviderError) as raised:
        run_terms_pass(request(book), base, scripted(**{"둘째 장": failure}), print)
    assert raised.value.kind == FREE
    store = only_run(book)
    assert [r["step"] for r in store.records()] == [1]  # the failed step left no record
    resumed = run_terms_pass(request(book, resume=store.run_id), base, scripted(), print)
    assert resumed.run_id == store.run_id and resumed.steps_done == 2

    refusal = ProviderError("HTTP 401: bad key", PERMANENT, status=401)
    with pytest.raises(ProviderError) as raised:
        run(book, base, scripted(**{"첫 장": refusal}))
    assert raised.value.kind == PERMANENT


def test_resume_continues_at_the_first_step_without_a_record(book, base):
    outcome, store = run(book, base, scripted(), through_chapter=0)
    assert outcome.terms.steps_done == 1 and len(store.records()) == 1
    provider = scripted()
    resumed, store = run(book, base, provider, resume=outcome.terms.run_id)
    assert resumed.terms.run_id == outcome.terms.run_id and resumed.terms.steps_done == 2
    assert len(provider.calls) == 2 and [r["step"] for r in store.records()] == [1, 2, 3]
    assert "도윤 (name)" in provider.calls[0][1][0]["content"]  # the list carried over
    again, _ = run(book, base, scripted(), resume=outcome.terms.run_id)
    assert again.terms.steps_done == 0


def test_step_range_and_chapter_limits(book, base):
    outcome, store = run(book, base, scripted(), steps=(2, 3))
    assert [r["step"] for r in store.records()] == [2, 3]
    outcome, store = run(book, base, scripted(), through_chapter=1)
    assert [r["step"] for r in store.records()] == [1, 2]


def test_a_run_continues_with_another_model_and_every_step_names_its_settings(book, base):
    first = RunRequest(book, "fake/model", settings={"effort": "low"}, through_chapter=0)
    outcome = run_terms_pass(first, base, scripted(), progress=lambda message: None)
    later = RunRequest(book, "other/model", settings={"effort": "high"}, resume=outcome.run_id)
    again = run_terms_pass(later, base, scripted(), progress=lambda message: None)
    assert again.run_id == outcome.run_id and again.steps_done == 2  # earlier steps stay as made
    store = RunStore(glossary_dir(book) / outcome.run_id)
    assert [(r["step"], r["model"], r["settings"]) for r in store.records()] == [
        (1, "fake/model", {"effort": "low"}),
        (2, "other/model", {"effort": "high"}),
        (3, "other/model", {"effort": "high"}),
    ]
    prompt = {(r["prompt_version"], r["system_prompt_sha256"]) for r in store.records()}
    assert prompt == {(PROMPT_VERSION, sha256_text(SYSTEM_PROMPT))}
    # run.json keeps what the run was started with; its identity is the text and the step size
    assert store.run()["model"] == "fake/model" and store.run()["settings"]["effort"] == "low"
    assert "started with model fake/model" in format_report(store)


def test_a_run_resumed_after_its_prompt_changed_asks_the_new_prompt_and_reuses_no_old_reply(
    book, base, monkeypatch
):
    from leveler.books.glossary import run as run_module
    from leveler.rewrite.paid import reusing_paid_work

    appended = RunStore.append

    def stopped_at_step_2(store, record):  # its reply is in the call log, its record is not
        if record["step"] == 2:
            raise RuntimeError("the process was stopped")
        appended(store, record)

    with reusing_paid_work():
        with monkeypatch.context() as patch:
            patch.setattr(RunStore, "append", stopped_at_step_2)
            with pytest.raises(RuntimeError, match="stopped"):
                run_terms_pass(request(book), base, scripted(), print)
        store = only_run(book)
        assert [r["step"] for r in store.records()] == [1]
        changed = SYSTEM_PROMPT + "\nOne more rule."
        monkeypatch.setattr(run_module, "SYSTEM_PROMPT", changed)
        monkeypatch.setattr(run_module, "PROMPT_VERSION", "glossary-changed")
        provider = scripted()
        resumed = run_terms_pass(request(book, resume=store.run_id), base, provider, print)
    assert resumed.run_id == store.run_id and resumed.steps_done == 2
    # step 2 is asked again with the new prompt: the reply to the old one is not reused
    assert [system for system, _ in provider.calls] == [changed, changed]
    assert [
        (r["step"], r["prompt_version"], r["system_prompt_sha256"]) for r in store.records()
    ] == [
        (1, PROMPT_VERSION, sha256_text(SYSTEM_PROMPT)),
        (2, "glossary-changed", sha256_text(changed)),
        (3, "glossary-changed", sha256_text(changed)),
    ]


def test_resume_is_refused_for_another_text_or_step_size(book, base):
    outcome, _ = run(book, base, scripted(), through_chapter=0)
    with pytest.raises(ResumeRefused, match="another step size"):
        run(book, base, scripted(), resume=outcome.terms.run_id, step_characters=4000)
    book.write_text(BOOK + "\n끝.\n", encoding="utf-8")
    with pytest.raises(ResumeRefused, match="another book text"):
        run(book, base, scripted(), resume=outcome.terms.run_id)
    with pytest.raises(ResumeRefused, match="no run"):
        run(book, base, scripted(), resume="nonexistent")


def test_cost_ceiling_stops_before_the_call_that_could_pass_it(book, base):
    def costly(system, messages):
        return Completion(reply_for(passage_of(messages)), "m", "stop", {"cost_usd": 0.01})

    outcome, store = run(book, base, FakeProvider(fn=costly), max_cost=0.015)
    assert outcome.terms.steps_done == 1 and "ceiling" in outcome.terms.stopped
    assert store.run()["stopped"] == outcome.terms.stopped
    resumed, _ = run(book, base, FakeProvider(fn=costly), resume=outcome.terms.run_id)
    assert resumed.terms.steps_done == 2 and resumed.terms.stopped is None
    assert "cost: $0.0300 (3 of 3 calls billed)" in format_report(store)


def test_a_second_accepted_run_of_the_same_text_replaces_the_list_once_it_reaches_as_far(
    book, base
):
    first, store = run(book, base, scripted(), through_chapter=1)
    assert first.activated and first.not_activated is None
    directory = glossary_dir(book)
    second, _ = run(book, base, scripted(), through_chapter=0)
    assert second.acceptance["passed"] and not second.activated
    assert "reaches chapter 1" in second.not_activated
    assert "accepted through chapter 0 so far" in second.not_activated
    assert active_list(directory) == ActiveList(first.terms.run_id, 1)
    # the healthy active run is the one the preparation goes on with
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) == first.terms.run_id
    assert replacement_chapter(book, DEFAULT_STEP_CHARACTERS) is None

    again, _ = run(book, base, scripted(), resume=second.terms.run_id, through_chapter=1)
    assert again.activated
    assert active_list(directory) == ActiveList(second.terms.run_id, 1)
    line = replacements(directory)[-1]
    assert (line["old_run"], line["new_run"]) == (first.terms.run_id, second.terms.run_id)
    assert "the old one reached chapter 1" in line["reason"]


def test_a_run_with_other_settings_is_never_activated(book, base):
    """Neither as a book's first list, nor in place of one, nor when only a later step of a
    run of the preparation's settings was made with others."""
    other = {**PIPELINE, "model": "another-model"}
    experiment, _ = run(book, base, scripted(), settings=other)
    assert experiment.acceptance["passed"] and not experiment.activated
    directory = glossary_dir(book)
    assert active_list(directory) is None and replacements(directory) == []
    first, _ = run(book, base, scripted(), through_chapter=0)
    for resume in (experiment.terms.run_id, None):
        outcome, _ = run(book, base, scripted(), settings=other, resume=resume)
        assert outcome.acceptance["passed"] and "experiment" in outcome.not_activated
    mixed, _ = run(book, base, scripted(), through_chapter=0)
    set_active(directory, first.terms.run_id, 0)
    outcome, _ = run(book, base, scripted(), settings=other, resume=mixed.terms.run_id)
    assert outcome.acceptance["passed"] and not outcome.activated
    assert active_list(directory) == ActiveList(first.terms.run_id, 0)


def change_prompt(monkeypatch):
    monkeypatch.setattr(run_module, "SYSTEM_PROMPT", SYSTEM_PROMPT + "\nOne more rule.")
    monkeypatch.setattr(run_module, "PROMPT_VERSION", "glossary-changed")


def test_a_run_whose_recall_check_had_other_settings_is_never_activated(book, base):
    """The recall check is asked about 도윤, which the terms pass misses."""
    first, _ = run(book, base, scripted(), through_chapter=0)
    other = {**asdict(DEFAULT_ROLES[RECALL]), "effort": "low"}
    outcome, store = run(book, base, scripted(MISSING_NAME), recall_settings=other)
    assert store.recall_records() and outcome.acceptance["passed"]
    assert "experiment" in outcome.not_activated
    directory = glossary_dir(book)
    assert active_list(directory) == ActiveList(first.terms.run_id, 0)
    # nor is it continued by the preparation; the experiment's own command goes on with it
    (directory / "active").unlink()
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) == first.terms.run_id
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS, recall_settings=other) == (
        outcome.terms.run_id
    )
    usual, store = run(book, base, scripted(MISSING_NAME))
    assert store.recall_records() and usual.activated


def test_a_run_of_another_step_size_is_never_activated(book, base):
    first, _ = run(book, base, scripted(), through_chapter=0)
    outcome, _ = run(book, base, scripted(), step_characters=4000)
    assert outcome.acceptance["passed"] and "steps of 4000 characters" in outcome.not_activated
    assert active_list(glossary_dir(book)) == ActiveList(first.terms.run_id, 0)
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) == first.terms.run_id


def test_an_accepted_active_run_goes_on_after_the_prompt_changed(book, base, monkeypatch):
    first, _ = run(book, base, scripted(), through_chapter=0)
    change_prompt(monkeypatch)
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) == first.terms.run_id
    assert replacement_chapter(book, DEFAULT_STEP_CHARACTERS) is None


def failed_at_the_second_chapter(book, base, run_id: str) -> None:
    with pytest.raises(RunNotAccepted):
        run(book, base, scripted({**REPLIES, "둘째 장": {}}), resume=run_id, through_chapter=1)


def test_a_failed_active_run_goes_on_while_nothing_changed(book, base):
    """Also when another run could replace it later."""
    book.write_text(MUCH_USED_NAME, encoding="utf-8")
    first, _ = run(book, base, scripted(), through_chapter=0)
    other, _ = run(book, base, scripted(), through_chapter=0)  # accepted as far: active
    set_active(glossary_dir(book), first.terms.run_id, 0)
    failed_at_the_second_chapter(book, base, first.terms.run_id)
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) == first.terms.run_id


def test_a_failed_active_run_is_judged_by_its_last_step_not_by_its_start(book, base, monkeypatch):
    book.write_text(MUCH_USED_NAME, encoding="utf-8")
    first, _ = run(book, base, scripted(), through_chapter=0)
    change_prompt(monkeypatch)  # then extended, and failed, with the present prompt
    failed_at_the_second_chapter(book, base, first.terms.run_id)
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) == first.terms.run_id


def test_a_failed_active_run_is_replaced_by_a_new_run_after_the_prompt_changed(
    book, base, monkeypatch
):
    book.write_text(MUCH_USED_NAME, encoding="utf-8")
    missing = {**REPLIES, "둘째 장": {}}
    first, _ = run(book, base, scripted(missing), through_chapter=0)
    failed = first.terms.run_id
    with pytest.raises(RunNotAccepted):
        run(book, base, scripted(missing), resume=failed, through_chapter=1)
    # nothing changed: still that run; a changed prompt or setting: a new one
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) == failed
    assert replacement_chapter(book, DEFAULT_STEP_CHARACTERS) is None
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS, {**PIPELINE, "effort": "low"}) is None
    change_prompt(monkeypatch)
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) is None
    assert replacement_chapter(book, DEFAULT_STEP_CHARACTERS) == 0
    new, store = run(book, base, scripted(), through_chapter=0)
    assert new.activated  # accepted as far as the failed run's list reached
    directory = glossary_dir(book)
    assert active_list(directory) == ActiveList(new.terms.run_id, 0)
    assert replacements(directory)[-1]["old_run"] == failed
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) == new.terms.run_id
    extended, _ = run(book, base, scripted(), resume=new.terms.run_id)
    assert extended.activated and active_list(directory) == ActiveList(new.terms.run_id, 2)


def test_an_active_run_that_was_never_judged_counts_as_passed(book, base, monkeypatch):
    """A list made before runs were judged stays the book's list after the prompt changed: no
    new (paid) run is started to replace it."""
    first, store = run(book, base, scripted())
    store.write_run({k: v for k, v in store.run().items() if k != "acceptance"})
    change_prompt(monkeypatch)
    assert active_list(glossary_dir(book)).run_id == first.terms.run_id
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) == first.terms.run_id
    assert replacement_chapter(book, DEFAULT_STEP_CHARACTERS) is None


def test_a_replacement_stopped_before_it_was_judged_goes_on_at_its_chapter(book, base, monkeypatch):
    first, failed_store = run(book, base, scripted())
    failed_store.update_run(acceptance={**first.acceptance, "passed": False})
    change_prompt(monkeypatch)
    new, store = run(book, base, scripted(), through_chapter=1)
    assert replacement_chapter(book, DEFAULT_STEP_CHARACTERS) == 2
    # as the recall check leaves it when it is stopped
    store.write_run({k: v for k, v in store.run().items() if k != "acceptance"})
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) == new.terms.run_id
    assert replacement_chapter(book, DEFAULT_STEP_CHARACTERS) == 1


def test_the_acceptance_record_of_a_whole_book(book, base):
    first, store = run(book, base, scripted())
    acceptance = store.run()["acceptance"]
    assert acceptance == first.acceptance and acceptance["passed"]
    assert (acceptance["through_chapter"], acceptance["chapters"]) == (2, 3)
    assert (acceptance["steps"], acceptance["steps_done"]) == (3, 3)
    assert acceptance["recurring_unexplained_words"] == 0 and acceptance["failures"] == []
    assert (
        "acceptance through chapter 2 of chapters 0 to 2 passed (3 of 3 steps; "
        "0 recurring unexplained words met"
    ) in format_report(store)


def changed_text(book):
    book.write_text(BOOK.replace("웃었다", "울었다"), encoding="utf-8")


def test_a_list_of_another_text_is_replaced_and_the_replacement_logged(book, base):
    """The book's text changed since its list was made: the first accepted run of the present
    text replaces it, with a line naming both runs and the first section made with it."""
    first, _ = run(book, base, scripted(), settings=PIPELINE)
    (book.parent.parent / "story-rewrite").mkdir()
    sections = [{"id": f"ch00-s0{number}-x"} for number in (1, 2)]
    (book.parent.parent / "story-rewrite" / "rewrite.json").write_text(
        json.dumps({"sections": sections}), encoding="utf-8"
    )
    changed_text(book)
    reason = list_of_another_text(book)
    assert first.terms.run_id in reason and "another text" in reason
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) is None  # no run of this text yet
    second, _ = run(book, base, scripted(), settings=PIPELINE)  # the normal list making
    assert second.activated and list_of_another_text(book) is None
    assert active_list(glossary_dir(book)) == ActiveList(second.terms.run_id, 2)
    lines = replacements(glossary_dir(book))
    assert [(line["old_run"], line["new_run"]) for line in lines] == [
        (None, first.terms.run_id),
        (first.terms.run_id, second.terms.run_id),
    ]
    assert lines[1]["first_section"] == 2 and lines[1]["reason"] == reason


def test_a_replacement_stopped_between_its_log_line_and_its_pointer_is_finished_once(
    book, base, monkeypatch
):
    first, _ = run(book, base, scripted(), settings=PIPELINE)
    changed_text(book)
    real = listing.set_active

    def stopped(*arguments):
        raise KeyboardInterrupt("the process was stopped")

    monkeypatch.setattr(listing, "set_active", stopped)
    with pytest.raises(KeyboardInterrupt):
        run(book, base, scripted(), settings=PIPELINE)
    directory = glossary_dir(book)
    assert active_run(directory) == first.terms.run_id  # the pointer was not written
    assert replacements(directory)[-1]["old_run"] == first.terms.run_id  # the line was
    monkeypatch.setattr(listing, "set_active", real)
    provider = scripted()
    again, _ = run(book, base, provider, settings=PIPELINE, resume=run_in_progress(
        book, DEFAULT_STEP_CHARACTERS
    ))  # fmt: skip
    assert again.activated and provider.calls == [] and list_of_another_text(book) is None
    assert [(line["old_run"], line["new_run"]) for line in replacements(directory)] == [
        (None, first.terms.run_id),
        (first.terms.run_id, again.terms.run_id),
    ]  # written once


def test_the_run_a_list_is_continued_in_is_the_active_one_or_the_newest_accepted(book, base):
    first, _ = run(book, base, scripted(), settings=PIPELINE)
    other, _ = run(book, base, scripted(), settings=PIPELINE, through_chapter=0)  # not as far
    assert other.not_activated and run_in_progress(book, DEFAULT_STEP_CHARACTERS) == (
        first.terms.run_id
    )  # the active run, not the newest
    changed_text(book)
    accepted, _ = run(book, base, scripted(), settings=PIPELINE)
    # as before replacements were automatic: the old text's list still active
    set_active(glossary_dir(book), first.terms.run_id, 2)
    costly = FakeProvider(fn=costly_reply)
    stopped, _ = run(book, base, costly, settings=PIPELINE, max_cost=0.005)
    assert stopped.terms.stopped and stopped.acceptance is None  # newer, never accepted
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) == accepted.terms.run_id
    provider = scripted()
    resumed, _ = run(book, base, provider, settings=PIPELINE, resume=accepted.terms.run_id)
    assert provider.calls == [] and resumed.activated  # nothing asked again: $0
    assert replacements(glossary_dir(book))[-1]["new_run"] == accepted.terms.run_id


def test_a_run_of_other_settings_is_neither_continued_nor_activated_in_a_replacement(book, base):
    """An experiment's runs of the present text (another model) are left alone: the list is
    replaced by a run of the preparation's own settings, made anew when there is none."""
    first, _ = run(book, base, scripted(), settings=PIPELINE)
    changed_text(book)
    elsewhere = {**PIPELINE, "model": "another-model"}
    set_active(glossary_dir(book), first.terms.run_id, 2)
    partial, _ = run(book, base, scripted(), settings=elsewhere, through_chapter=0)
    set_active(glossary_dir(book), first.terms.run_id, 2)
    experiment, _ = run(book, base, scripted(), settings=elsewhere)
    assert experiment.acceptance["passed"] and not experiment.activated
    assert "not made with the preparation's present settings" in experiment.not_activated
    assert partial.terms.run_id != experiment.terms.run_id
    assert active_run(glossary_dir(book)) == first.terms.run_id
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) is None  # neither: a fresh run
    # what the experiment's own command (its settings) would continue
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS, elsewhere) == experiment.terms.run_id
    fresh, _ = run(book, base, scripted(), settings=PIPELINE)
    assert fresh.activated and fresh.terms.run_id not in (
        partial.terms.run_id,
        experiment.terms.run_id,
    )


def test_a_run_with_a_hole_is_not_the_one_a_replacement_continues(book, base):
    first, _ = run(book, base, scripted(), settings=PIPELINE)
    changed_text(book)
    set_active(glossary_dir(book), first.terms.run_id, 2)
    broken, store = run(book, base, scripted(), settings=PIPELINE, through_chapter=1)
    set_active(glossary_dir(book), first.terms.run_id, 2)  # (it was activated through 1)
    records = store.records()
    records[0] = {**records[0], "status": "failed", "accepted": []}  # as the old code left it
    store.steps_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    assert run_in_progress(book, DEFAULT_STEP_CHARACTERS) is None  # it cannot be continued


def costly_reply(system, messages):
    return Completion(reply_for(passage_of(messages)), "m", "stop", {"cost_usd": 0.01})


def test_a_list_is_accepted_through_a_chapter_and_extended_without_asking_again(book, base):
    provider = scripted()
    outcome, store = run(book, base, provider, through_chapter=0)
    run_id = outcome.terms.run_id
    assert outcome.terms.listed_through_chapter == 0
    assert outcome.acceptance["passed"] and outcome.acceptance["through_chapter"] == 0
    assert (outcome.acceptance["steps"], outcome.acceptance["steps_done"]) == (1, 1)
    # the content words judged are the first chapter's; the whole book's are counted too
    assert 0 < outcome.acceptance["content_words"] < outcome.acceptance["book_content_words"]
    assert outcome.activated and active_list(glossary_dir(book)) == ActiveList(run_id, 0)
    first_record = store.records()[0]
    assert len(provider.calls) == 1

    extended, _ = run(book, base, provider, resume=run_id, through_chapter=1)
    assert (
        extended.terms.listed_through_chapter == 1 and extended.acceptance["through_chapter"] == 1
    )
    assert active_list(glossary_dir(book)) == ActiveList(run_id, 1)
    assert len(provider.calls) == 2  # one call for the new chapter, none for the first
    assert store.records()[0] == first_record and [r["step"] for r in store.records()] == [1, 2]

    whole, _ = run(book, base, provider, resume=run_id)  # to the end of the book
    assert whole.terms.listed_through_chapter == 2 and whole.activated
    assert active_list(glossary_dir(book)) == ActiveList(run_id, 2)
    assert len(provider.calls) == 3 and store.records()[0] == first_record


def test_a_run_that_covers_no_whole_chapter_is_neither_judged_nor_activated(long_book, base):
    """The first chapter of LONG_BOOK is cut in two when a whole step fails; with only the first
    half's cost allowed the run stops inside the chapter."""
    provider = FakeProvider("fake/model", script=[priced(BAD)])
    outcome, store = run(long_book, base, provider, max_cost=0.025)
    assert outcome.terms.stopped and outcome.terms.listed_through_chapter == -1
    assert outcome.recall is None and outcome.acceptance is None and not outcome.activated
    assert "acceptance" not in store.run() and active_list(glossary_dir(long_book)) is None
    assert "acceptance: not judged" in format_report(store)


def test_a_later_chapter_that_fails_acceptance_leaves_the_list_usable_as_far_as_accepted(
    book, base
):
    """The second chapter's step lists nothing, and 벨리니 is written 33 times in it: the run is
    not accepted through chapter 1, and stays active through chapter 0."""
    book.write_text(MUCH_USED_NAME, encoding="utf-8")
    replies = {**REPLIES, "둘째 장": {}}
    outcome, store = run(book, base, scripted(replies), through_chapter=0)
    assert outcome.activated
    with pytest.raises(
        RunNotAccepted, match="acceptance through chapter 1 of chapters 0 to 2"
    ) as stop:
        run(book, base, scripted(replies), resume=outcome.terms.run_id, through_chapter=1)
    assert "what lets the list go on is a change to the terms pass" in str(stop.value)
    assert not store.run()["acceptance"]["passed"]
    assert active_list(glossary_dir(book)) == ActiveList(outcome.terms.run_id, 0)


def test_a_list_that_leaves_a_much_used_word_unexplained_is_not_accepted(book, base):
    """The model lists nothing: 도윤 matches no dictionary entry, and the recall check judges it
    an ordinary word (a wrong verdict) and lists nothing either. Written four times it is a rare
    miss, counted and let through; written 34 times it is a pattern."""
    outcome, store = run(book, base, scripted(replies=NOTHING))
    acceptance = store.run()["acceptance"]
    assert acceptance["passed"] and acceptance["most_used"] == [["도윤", 4]]
    assert (acceptance["recurring_unexplained_uses"], acceptance["allowed_uses"]) == (4, 30)
    assert acceptance["verdicts"]["word"] == 1 and acceptance["without_verdict"] == 0
    (glossary_dir(book) / "active").unlink()

    book.write_text(BOOK.replace("도윤은 웃었다.", "도윤은 웃었다. " * 31), encoding="utf-8")
    with pytest.raises(RunNotAccepted, match="FAILED: 34 uses .*per 10,000 .*allowed 30 uses"):
        run(book, base, scripted(replies=NOTHING))
    store = only_run(book, outcome.terms.run_id)
    acceptance = store.run()["acceptance"]
    assert not acceptance["passed"] and acceptance["steps_done"] == 3
    assert acceptance["most_used"] == [["도윤", 34]]
    assert acceptance["recurring_unexplained_uses"] == 34
    assert acceptance["per_10000_content_words"] > UNEXPLAINED_USES_LIMIT
    assert active_run(glossary_dir(book)) is None  # kept, never active
    assert "FAILED" in store.report_path.read_text(encoding="utf-8")


def test_acceptance_counts_only_recurring_unexplained_words_against_the_whole_list(book, base):
    outcome, store = run(book, base, scripted())
    steps = book_steps(BOOK)
    listed = walk_unexplained(steps, store.replay(), base)
    uses = Counter(use.word for use in listed.uses)
    # a listed term is a name, and names are not content words
    assert "도윤" not in uses and listed.content_words > 0
    assert all(count < RECURRING_USES for count in uses.values())
    unlisted = walk_unexplained(steps, TermList(), base)
    assert Counter(use.word for use in unlisted.uses)["도윤"] == 4
    assert unlisted.content_words > listed.content_words
    record = check_run(store, BOOK.replace("웃었다", "울었다"), base, 2)
    assert record["failures"] == ["the run was made from another text of the book"]
    with pytest.raises(ValueError, match="chapters 0 to 2, not 3"):
        check_run(store, BOOK, base, 3)


def test_a_short_text_is_allowed_the_uses_of_ten_thousand_content_words():
    """One loanword written 12 times in a first chapter of 3,700 content words is 32 per 10,000;
    it is 12 uses where 30 are allowed. The share applies from 10,000 content words on."""
    assert allowed_uses(UNEXPLAINED_USES_LIMIT, 3_700) == 30
    assert allowed_uses(UNEXPLAINED_USES_LIMIT, SMALLEST_JUDGED_TEXT) == 30
    assert allowed_uses(UNEXPLAINED_USES_LIMIT, 138_100) == pytest.approx(414.3)
    assert allowed_uses(UNJUDGED_USES_LIMIT, 3_700) == 3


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


def test_the_report_tells_no_thinking_from_thinking_not_reported(book, base):
    def thought(tokens: int | None) -> Completion:
        usage = {} if tokens is None else {"reasoning_tokens": tokens}
        return Completion(BAD, "m", "end_turn", {"cost_usd": 0.01} | usage)

    def report_of(tokens: list) -> str:
        with pytest.raises(StepFailed):
            run(book, base, FakeProvider("fake/model", script=[thought(n) for n in tokens]))
        store = max(
            (RunStore(path.parent) for path in glossary_dir(book).glob("*/run.json")),
            key=lambda store: store.run_path.stat().st_mtime_ns,
        )
        return format_report(store)

    assert "(thinking not reported)" in report_of([None, None])
    assert "(thinking 0)" in report_of([0, 0])
    assert "(thinking 40, not reported by 1 of 2 replies)" in report_of([40, None])


def test_a_step_that_fails_whole_is_asked_in_halves(long_book, base):
    script = [BAD, BAD, as_json(FIRST_HALF), as_json(SECOND_HALF), as_json(LAST_CHAPTER)]
    provider = FakeProvider("fake/model", script=script)
    outcome, store = run(long_book, base, provider)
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


def test_run_step_leaves_the_callers_list_alone_and_folds_parts_on_a_copy(
    long_book, base, tmp_path
):
    from leveler.books.annotation.steps import book_steps
    from leveler.books.glossary.calls import Budget
    from leveler.books.glossary.terms import TermList

    step = book_steps(LONG_BOOK)[0]
    provider = FakeProvider(
        "fake/model", script=[BAD, BAD, as_json(FIRST_HALF), as_json(SECOND_HALF)]
    )
    terms = TermList()
    log = CallLog(tmp_path / "calls")
    record = run_step(step, terms, base, provider, Budget(), None, None, log)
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
    outcome, store = run(long_book, base, provider, resume=run_id)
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
    outcome, store = run(book, base, scripted(), through_chapter=1)
    records = store.records()
    records[0] = {**records[0], "status": "failed", "accepted": []}  # as the old code left it
    store.steps_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    with pytest.raises(ResumeRefused, match="went on past failed step 1.*new run"):
        run(book, base, scripted(), resume=outcome.terms.run_id)


def test_the_cost_ceiling_applies_before_every_part(long_book, base):
    provider = FakeProvider("fake/model", script=[priced(BAD)])
    outcome, store = run(long_book, base, provider, max_cost=0.025)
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
    assert store.exists() and active_run(glossary_dir(book)) is None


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


def test_a_call_is_made_once_and_timed():
    calls = []

    def fn(system, messages):
        calls.append(1)
        raise ProviderError("HTTP 429: slow down", FREE, status=429, retry_after=30)

    with pytest.raises(ProviderError) as raised:
        timed_call(FakeProvider(fn=fn), "s", HELLO, {})
    assert len(calls) == 1 and raised.value.retry_after == 30
    result = timed_call(FakeProvider(fn=lambda system, messages: "ok"), "s", HELLO, {})
    assert result.completion.text == "ok" and result.latency_ms >= 0


# --- consumers and the CLI ---------------------------------------------------------------


def test_consumers_read_the_active_run_and_ignore_names_txt(book, tmp_path):
    book.with_name("names.txt").write_text("민지\n", encoding="utf-8")
    assert GlossaryRun.load(book) is None
    write_active_run(book, ["도윤", "푸른달 서점"])
    assert GlossaryRun.load(book).terms.term_set(never) == {"도윤", "푸른달 서점"}


def test_a_term_applies_from_its_first_use_unless_it_is_also_a_word(tmp_path, base):
    from leveler.books.glossary.reader import GlossaryRun, names_up_to, shown_units
    from leveler.books.glossary.terms import KIND_INVENTED, KIND_NAME, KIND_TITLE, Term, TermList

    path = tmp_path / "books" / "story" / "book.md"
    path.parent.mkdir(parents=True)
    first, second = "루미나크가 학교에 왔다.", "벨리니는 루미나크와 학교를 보았다."
    path.write_text(f"# 첫 장\n\n{first}\n\n# 둘째 장\n\n{second}\n", encoding="utf-8")
    store = RunStore(glossary_dir(path) / "20260101-000000-test")
    store.create({"run_id": store.run_id, "settings": {"step_characters": 8000}})
    # the model listed all three only in the second chapter's step
    listed = [
        Term("루미나크", KIND_INVENTED, "a made-up thing", 2, 1, gloss="lumina"),
        Term("벨리니", KIND_NAME, "a made-up name", 2, 1),
        Term("학교", KIND_NAME, "a made-up name that is also a word", 2, 1),
        Term("모르가의 학교", KIND_TITLE, "a made-up title", 2, 1),
    ]
    store.write_terms(TermList(listed))
    activate_for_whole_book(path, store.run_id)

    glossary = GlossaryRun.load(path)
    assert glossary.first_use == {"루미나크": 1, "학교": 1, "벨리니": 2}
    # 루미나크 is no word: a name from the step that first holds it. 학교 is a word: before the
    # step that listed it, it may be the ordinary word.
    assert glossary.names(base, 1) == {"루미나크"} and glossary.invented(base, 1) == {"루미나크"}
    assert glossary.names(base, 2) == {"루미나크", "벨리니", "학교", "모르가"}
    # the rewriter and the question filter are told the names the page is read with
    told = names_up_to(glossary, lambda: base)
    for chapter, step in ((0, 1), (1, 2)):
        assert set(told(chapter)) == glossary.names(base, step)
    units = {unit.term: unit for unit in shown_units(first, base, glossary, 1)}
    assert units["루미나크"].gloss == "lumina" and "학교" not in units


def test_cli_run_lists_a_book_by_chapters_in_one_run_and_reports_it(
    book, lexicon_path, tmp_path, capsys, monkeypatch
):
    provider = scripted()
    use_provider(monkeypatch, provider)
    common = ["--lexicon", str(lexicon_path), "--data-dir", str(tmp_path)]
    main(["books", "glossary", "run", str(book), "--through-chapter", "0", *common])
    out = capsys.readouterr().out
    assert "1 steps recorded" in out
    assert "acceptance through chapter 0 of chapters 0 to 2 passed" in out
    assert "the book's active list, usable through chapter 0" in out
    run_id = active_run(glossary_dir(book))

    main(["books", "glossary", "run", str(book), *common])  # the same run, to the book's end
    out = capsys.readouterr().out
    assert f"run {run_id}: 2 steps recorded" in out and len(provider.calls) == 3
    assert "the book's active list, usable through chapter 2" in out
    assert active_list(glossary_dir(book)) == ActiveList(run_id, 2)
    main(["books", "glossary", "report", str(book)])
    assert "terms listed: 5" in capsys.readouterr().out
    assert "루미나크" in GlossaryRun.load(book).terms.term_set(never)

    main(["books", "glossary", "run", str(book), "--new-run", *common])  # a run of its own
    out = capsys.readouterr().out
    assert "passed" in out
    assert "the book's active list, usable through chapter 2" in out  # accepted as far: replaced
    assert len(provider.calls) == 6 and active_run(glossary_dir(book)) != run_id
    with pytest.raises(SystemExit):  # one or the other
        main(["books", "glossary", "run", str(book), "--new-run", "--resume", run_id, *common])
    capsys.readouterr()

    # the text changed: its run in progress is none of the old ones, and the old list fails
    book.write_text(BOOK.replace("웃었다", "울었다"), encoding="utf-8")
    assert run_in_progress(book, 8000) is None
    main(["books", "glossary", "run", str(book), *common])
    assert len(provider.calls) == 9 and "3 steps recorded" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="another book text"):
        main(["books", "glossary", "run", str(book), "--resume", run_id, *common])
    other = book.parent.parent / "other" / "book.md"
    other.parent.mkdir()
    other.write_text(BOOK, encoding="utf-8")
    with pytest.raises(SystemExit, match="no --run"):
        main(["books", "glossary", "report", str(other)])


def test_cli_run_exits_non_zero_when_the_run_is_not_accepted(
    book, lexicon_path, tmp_path, capsys, monkeypatch
):
    book.write_text(BOOK.replace("도윤은 웃었다.", "도윤은 웃었다. " * 31), encoding="utf-8")
    use_provider(monkeypatch, scripted(replies=NOTHING))
    with pytest.raises(SystemExit, match="acceptance through chapter 2 .* FAILED: 34 uses"):
        main(["books", "glossary", "run", str(book), "--lexicon", str(lexicon_path),
              "--data-dir", str(tmp_path)])  # fmt: skip
    store = only_run(book)
    assert "FAILED" in store.report_path.read_text(encoding="utf-8")
    assert active_list(glossary_dir(book)) is None


def test_the_active_pointer_names_a_run_and_a_chapter_or_raises(book):
    directory = glossary_dir(book)
    assert active_list(directory) is None and active_run(directory) is None
    set_active(directory, "20260101-000000-test", 4)
    assert (directory / "active").read_text(encoding="utf-8") == (
        '{"run": "20260101-000000-test", "through_chapter": 4}\n'
    )
    assert active_list(directory) == ActiveList("20260101-000000-test", 4)
    with pytest.raises(ValueError, match="through chapter -1"):
        set_active(directory, "20260101-000000-test", -1)
    # a pointer of the format before chapters (the run id alone) is not read as anything
    (directory / "active").write_text("20260101-000000-test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not name a run and the chapter"):
        active_list(directory)
    (directory / "active").write_text('{"run": "20260101-000000-test"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="does not name a run and the chapter"):
        active_list(directory)


def test_chapters_listed_are_those_whose_steps_and_all_earlier_ones_are_done():
    steps = book_steps(BOOK)
    assert [step.chapter for step in steps] == [0, 1, 2] and last_chapter(BOOK) == 2
    assert listed_through_chapter(steps, set(), 3) == -1
    assert listed_through_chapter(steps, {1}, 3) == 0
    assert listed_through_chapter(steps, {1, 3}, 3) == 0  # a hole: nothing after it counts
    assert listed_through_chapter(steps, {1, 2}, 3) == 1
    assert listed_through_chapter(steps, {1, 2, 3}, 3) == 2
    # a last chapter without scored text has no step: the book is listed through it all the same
    assert listed_through_chapter(steps, {1, 2, 3}, 4) == 3


def test_cli_run_takes_its_model_from_role_settings(
    book, lexicon_path, tmp_path, capsys, monkeypatch
):
    provider = scripted()
    made = use_provider(monkeypatch, provider)
    main(["books", "glossary", "run", str(book), "--lexicon", str(lexicon_path),
          "--data-dir", str(tmp_path)])  # fmt: skip
    assert made[0] == ("anthropic", "claude-haiku-5-5")
    # the command reuses paid replies, so each call holds a slot for the batch it may submit
    sent = {key: value for key, value in provider.params[0].items() if key != "batch_slot"}
    assert sent == {
        "max_tokens": 32000,
        "effort": "xhigh",
        "thinking": True,
        "schema": SCHEMA,
    }
    run_json = RunStore(glossary_dir(book) / active_run(glossary_dir(book))).run()
    assert run_json["settings"]["effort"] == "xhigh" and run_json["settings"]["max_tokens"] == 32000

    made.clear()  # another endpoint, changed one setting at a time; the recall check has its own
    main(["books", "glossary", "run", str(book), "--lexicon", str(lexicon_path),
          "--data-dir", str(tmp_path), "--role", "terms.provider=openrouter",
          "--role", "terms.model=vendor/model", "--role", "recall.effort=low"])  # fmt: skip
    assert made[0] == ("openrouter", "vendor/model")
    assert made[-1] == ("anthropic", "claude-haiku-5-5")  # the recall check: its own role
    with pytest.raises(SystemExit, match="unknown role"):
        main(["books", "glossary", "run", str(book), "--role", "ambiguity.effort=low"])
    with pytest.raises(SystemExit, match="unknown role"):
        main(["books", "glossary", "run", str(book), "--role", "rewriter.effort=low"])


def test_a_manual_run_whose_request_fails_says_its_kind_and_goes_on_when_run_again(
    book, lexicon_path, tmp_path, monkeypatch
):
    failing = scripted(**{"첫 장": ProviderError("HTTP 529: overloaded", FREE, status=529)})
    use_provider(monkeypatch, failing)
    command = ["books", "glossary", "run", str(book), "--lexicon", str(lexicon_path),
               "--data-dir", str(tmp_path)]  # fmt: skip
    with pytest.raises(SystemExit, match=r"failed \(free\).*run again") as stopped:
        main(command)
    assert isinstance(stopped.value.__cause__, ProviderError)  # the preparation reads its kind
    use_provider(monkeypatch, scripted())
    main(command)  # goes on where it stopped
    assert active_run(glossary_dir(book)) is not None


def test_reasoning_off_is_sent_explicitly():
    # without an explicit "none" the model thinks at its default effort
    assert openrouter_extras("none")["reasoning"] == {"effort": "none"}
