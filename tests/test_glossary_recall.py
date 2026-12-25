"""The recall check: the questions code asks, the records, the list it leaves, acceptance and the
commands, with fake providers only."""

import json

import pytest

from glossary_runs import (
    BOOK,
    MISSING_NAME,
    NOTHING,
    only_run,
    recall_reply,
    request,
    run,
    scripted,
    use_provider,
)
from leveler.books.annotation.steps import book_steps
from leveler.books.glossary.acceptance import UNEXPLAINED_USES_LIMIT, RunNotAccepted, check_run
from leveler.books.glossary.recall import (
    EXAMPLE_CHARACTERS,
    MAX_ROUNDS,
    RecallFailed,
    RecallRequest,
    recall_questions,
    run_recall_check,
)
from leveler.books.glossary.recall_prompt import (
    RECALL_SCHEMA,
    RECALL_SYSTEM_PROMPT,
    RecallReplyError,
    parse_recall_reply,
)
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import ResumeRefused, run_terms_pass
from leveler.books.glossary.store import RunStore, active_run, glossary_dir, recall_verdicts
from leveler.books.glossary.terms import TermList
from leveler.cli import main
from leveler.rewrite.providers import Completion, FakeProvider
from leveler.text.resolver import Resolver

# four invented forms, each written four times in one step (the test lexicon does not know them)
FORMS = ["도윤", "마담", "벨리니", "칠레"]
FORMS_BOOK = "# 첫 장\n\n" + "\n\n".join(
    f"{form}은 웃었다. {form}이 왔다. {form}에게 말했다. {form}도 갔다." for form in FORMS
)
# a book long enough that four uses of one form stay under the limit of the rate
PADDED_BOOK = BOOK + "\n" + " ".join(["아이들이 학교에서 책을 읽었다."] * 450) + "\n"
BAD = "not json"


@pytest.fixture(scope="module")
def base(analyser, lexicon):
    return Resolver(analyser, lexicon)


def make_book(tmp_path, text):
    path = tmp_path / "books" / "story" / "book.md"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def book(tmp_path):
    return make_book(tmp_path, BOOK)


@pytest.fixture
def forms_book(tmp_path):
    return make_book(tmp_path, FORMS_BOOK)


def terms_pass_only(book, base, provider) -> RunStore:
    """A run made by the terms pass alone: it covers the book and has not been asked about."""
    outcome = run_terms_pass(request(book), base, provider, lambda s: None, lambda m: None)
    return RunStore(glossary_dir(book) / outcome.run_id)


def recall_check(book, base, provider, run_id, **kwargs):
    return run_recall_check(
        RecallRequest(book_path=book, model="fake/model", run=run_id, **kwargs),
        base,
        provider,
        lambda s: None,
        lambda m: None,
    )


def recall_calls(provider) -> list[str]:
    """The user messages of the recall requests a fake provider received."""
    return [
        messages[0]["content"]
        for system, messages in provider.calls
        if system == RECALL_SYSTEM_PROMPT
    ]


def priced(text: str) -> Completion:
    return Completion(text, "m", "end_turn", {"cost_usd": 0.01})


# --- what is asked, and what a verdict does --------------------------------------------------


def test_a_name_the_terms_pass_missed_is_asked_about_and_listed(book, base):
    provider = scripted(replies=MISSING_NAME, recall={"도윤": "name"})
    outcome, store, _ = run(book, base, provider)

    # code asks about exactly the form the list lacks: its count and the sentences of its
    # first, middle and last use
    (user,) = recall_calls(provider)
    assert user == (
        "1. 도윤 (written 4 times)\n"
        "   - 도윤은 푸른달 서점에서 일했다.\n"
        "   - 도윤에게 벨리니가 왔다.\n"
        "   - 도윤은 웃었다."
    )
    assert (outcome.recall.rounds, outcome.recall.forms_judged) == (1, 1)
    assert outcome.recall.terms_added == 1

    # it is listed at its first step and chapter, and replay gives the same list
    entry = store.terms()["도윤"]
    assert (entry.kind, entry.step, entry.chapter) == ("name", 1, 0)
    assert entry.description == "a described thing"
    assert store.replay().to_json() == store.terms().to_json()

    (record,) = store.recall_records()
    assert (record["round"], record["batch"], record["status"]) == (1, 1, "ok")
    assert record["prompt_version"] == "glossary-recall-1"
    assert record["questions"] == [
        {
            "form": "도윤",
            "uses": 4,
            "first_step": 1,
            "first_chapter": 0,
            "examples": [
                "도윤은 푸른달 서점에서 일했다.",
                "도윤에게 벨리니가 왔다.",
                "도윤은 웃었다.",
            ],
        }
    ]
    assert record["verdicts"] == [
        {"form": "도윤", "is": "name", "gloss": "", "description": "a described thing"}
    ]
    (accepted,) = record["accepted"]
    assert (accepted["step"], accepted["chapter"]) == (1, 0)
    assert accepted["proposal"]["kind"] == "name" and accepted["proposal"]["term"] == "도윤"
    (attempt,) = record["attempts"]
    assert attempt["kind"] == "first" and attempt["system"] == RECALL_SYSTEM_PROMPT
    assert recall_verdicts(store) == {"도윤": "name"}

    acceptance = outcome.acceptance
    assert acceptance["passed"] and acceptance["without_verdict"] == 0
    assert acceptance["verdicts"] == {"name": 0, "invented": 0, "word": 0, "form": 0}
    assert outcome.activated and active_run(glossary_dir(book)) == store.run_id
    assert store.run()["recall"]["model"] == "fake/model"
    report = format_report(store)
    assert "Recall check of run" in report
    assert "forms judged: 1 (name x1, invented x0, word x0, form x0); terms added: 1" in report
    assert "cost: $0.0000 (0 of 1 calls billed)" in report.split("Recall check")[1]


def test_an_invented_verdict_lists_the_gloss(forms_book, base):
    answers = {"칠레": {"is": "invented", "gloss": "cold wind", "description": "a wind"}}
    provider = scripted(replies=NOTHING, recall=answers)
    store = terms_pass_only(forms_book, base, provider)
    outcome = recall_check(forms_book, base, provider, store.run_id)
    assert outcome.terms_added == 1 and outcome.forms_judged == 4
    entry = store.terms()["칠레"]
    assert (entry.kind, entry.gloss, entry.description) == ("invented", "cold wind", "a wind")
    assert recall_verdicts(store) == {
        "도윤": "word",
        "마담": "word",
        "벨리니": "word",
        "칠레": "invented",
    }
    assert [t.term for t in store.replay()] == ["칠레"]


@pytest.mark.parametrize("verdict", ["word", "form"])
def test_a_word_or_form_verdict_adds_nothing_but_is_recorded(tmp_path, base, verdict):
    book = make_book(tmp_path, PADDED_BOOK)
    provider = scripted(replies=MISSING_NAME, recall={"도윤": verdict})
    outcome, store, _ = run(book, base, provider)
    assert "도윤" not in store.terms() and recall_verdicts(store) == {"도윤": verdict}
    acceptance = outcome.acceptance
    assert acceptance["passed"] and acceptance["without_verdict"] == 0
    assert acceptance["verdicts"][verdict] == 1
    assert acceptance["per_10000_content_words"] <= UNEXPLAINED_USES_LIMIT and outcome.activated
    assert outcome.recall.terms_added == 0


def test_verdicts_do_not_excuse_a_rate_over_the_limit(book, base):
    provider = scripted(replies=MISSING_NAME, recall={"도윤": "word"})
    with pytest.raises(RunNotAccepted, match="FAILED: .*per 10,000 content words"):
        run(book, base, provider)
    store = only_run(book)
    acceptance = store.run()["acceptance"]
    assert acceptance["without_verdict"] == 0 and acceptance["verdicts"]["word"] == 1
    assert len(acceptance["failures"]) == 1 and active_run(glossary_dir(book)) is None


def test_a_run_without_the_recall_check_has_forms_without_a_verdict(book, base):
    store = terms_pass_only(book, base, scripted(replies=MISSING_NAME))
    acceptance = check_run(store, BOOK, base)
    assert acceptance["without_verdict"] == 1 and not acceptance["passed"]
    assert acceptance["verdicts"] == {"name": 0, "invented": 0, "word": 0, "form": 0}
    assert (
        "1 recurring unexplained words have no verdict of the recall check"
        in (acceptance["failures"])
    )


def test_the_recall_check_needs_a_run_that_covers_the_book_and_its_text(book, base):
    partial = terms_pass_only_through(book, base, 0)
    with pytest.raises(ResumeRefused, match="terms pass has not covered the book"):
        recall_check(book, base, scripted(), partial.run_id)
    run_terms_pass(request(book, resume=partial.run_id), base, scripted(), print, print)
    book.write_text(BOOK + "\n끝.\n", encoding="utf-8")
    with pytest.raises(ResumeRefused, match="another text"):
        recall_check(book, base, scripted(), partial.run_id)


def terms_pass_only_through(book, base, chapter: int) -> RunStore:
    outcome = run_terms_pass(
        request(book, through_chapter=chapter), base, scripted(), lambda s: None, lambda m: None
    )
    return RunStore(glossary_dir(book) / outcome.run_id)


# --- the reply -------------------------------------------------------------------------------


def verdict(form, is_="word", gloss="", description=""):
    return {"form": form, "is": is_, "gloss": gloss, "description": description}


def reply(*verdicts) -> str:
    return json.dumps({"verdicts": list(verdicts)}, ensure_ascii=False)


def test_the_parser_returns_the_verdicts_in_the_order_asked():
    parse = parse_recall_reply(["가", "나"])
    text = reply(verdict("나", "invented", "glow", "a thing"), verdict("가", "form"))
    assert [v["form"] for v in parse(text)] == ["가", "나"]


@pytest.mark.parametrize(
    "text, problem",
    [
        (BAD, "invalid JSON"),
        ('{"verdicts": {}}', "not a list"),
        ("[]", "not an object"),
        (reply(verdict("가")), "missing forms \\['나'\\]"),
        (reply(verdict("가"), verdict("나"), verdict("다")), "not asked \\['다'\\]"),
        (reply(verdict("가"), verdict("가"), verdict("나")), "answered twice"),
        (reply(verdict("가"), verdict("나", "invented", "", "d")), "no gloss"),
        (reply(verdict("가"), verdict("나", "name", "", "")), "no description"),
        (reply(verdict("가"), verdict("나", "person")), "bad verdict"),
        (reply(verdict("가"), {"form": "나", "is": "word"}), "bad verdict"),
    ],
)
def test_the_parser_rejects_a_reply_that_is_not_the_answer(text, problem):
    with pytest.raises(RecallReplyError, match=problem):
        parse_recall_reply(["가", "나"])(text)


# --- failures, halves, rounds and the cost ceiling -------------------------------------------


def leaving_out_then_right(calls: list[str]):
    """A reply that leaves out the last form the first time, then the right one."""

    def answer(user: str) -> str:
        calls.append(user)
        right = json.loads(recall_reply(user, {}))
        if len(calls) == 1:
            right["verdicts"].pop()
        return json.dumps(right, ensure_ascii=False)

    return answer


def test_a_reply_that_leaves_out_a_form_is_retried(forms_book, base):
    calls: list[str] = []
    provider = scripted(replies=NOTHING, recall=leaving_out_then_right(calls))
    store = terms_pass_only(forms_book, base, provider)
    outcome = recall_check(forms_book, base, provider, store.run_id)
    (record,) = store.recall_records()
    assert [a["kind"] for a in record["attempts"]] == ["first", "retry"]
    assert [a["status"] for a in record["attempts"]] == ["parse_error", "ok"]
    assert "missing forms ['칠레']" in record["attempts"][0]["problem"]
    assert outcome.forms_judged == 4 and len(calls) == 2


def bad_when_it_holds(form: str):
    def answer(user: str) -> str:
        return BAD if form in user else recall_reply(user, {})

    return answer


def test_a_batch_that_fails_twice_is_asked_in_halves(forms_book, base):
    # four forms fail together (the reply is never right), two and two are asked on their own
    def answer(user: str) -> str:
        return BAD if user.count(" times)") == 4 else recall_reply(user, {})

    provider = scripted(replies=NOTHING, recall=answer)
    store = terms_pass_only(forms_book, base, provider)
    outcome = recall_check(forms_book, base, provider, store.run_id)
    records = store.recall_records()
    assert [(r["round"], r["batch"], r["status"]) for r in records] == [
        (1, 1, "failed"),
        (1, 2, "ok"),
        (1, 3, "ok"),
    ]
    assert "asked in halves" in records[0]["failure"] and records[0]["verdicts"] == []
    assert [a["kind"] for r in records for a in r["attempts"]] == [
        "first",
        "retry",
        "half 1 first",
        "half 2 first",
    ]
    assert [q["form"] for q in records[1]["questions"]] == ["도윤", "마담"]
    assert [q["form"] for q in records[2]["questions"]] == ["벨리니", "칠레"]
    assert outcome.forms_judged == 4 and len(recall_verdicts(store)) == 4


def test_a_single_form_that_fails_twice_stops_the_check_and_a_later_call_goes_on(forms_book, base):
    provider = scripted(replies=NOTHING, recall=bad_when_it_holds("벨리니"))
    with pytest.raises(RecallFailed, match=r"round 1: 벨리니 .*; 2 forms left unjudged"):
        run(forms_book, base, provider)
    store = only_run(forms_book)
    records = store.recall_records()
    assert [r["status"] for r in records] == ["failed", "ok", "failed", "failed"]
    assert [a["kind"] for a in records[-1]["attempts"]] == [
        "half 2 half 1 first",
        "half 2 half 1 retry",
    ]
    assert "failed twice" in records[-1]["failure"] and records[-1]["verdicts"] == []
    assert active_run(glossary_dir(forms_book)) is None  # nothing activated
    assert "벨리니" in store.run()["recall"]["stopped"]
    assert set(recall_verdicts(store)) == {"도윤", "마담"}

    # a later call asks only the forms without a verdict, in the round that was left open
    again = scripted(replies=NOTHING)
    outcome = recall_check(forms_book, base, again, store.run_id)
    (user,) = recall_calls(again)
    assert "벨리니" in user and "칠레" in user and "도윤" not in user and "마담" not in user
    assert outcome.forms_judged == 2 and outcome.rounds == 1
    assert {r["round"] for r in store.recall_records()} == {1}
    assert [r["batch"] for r in store.recall_records()] == [1, 2, 3, 4, 5]
    assert len(recall_verdicts(store)) == 4


def test_the_rounds_of_a_run_are_limited_over_all_its_calls(forms_book, base):
    store = terms_pass_only(forms_book, base, scripted(replies=NOTHING))

    def earlier_round(number: int, forms: list[str]) -> dict:
        return {
            "round": number,
            "batch": 1,
            "status": "ok",
            "verdicts": [verdict(form) for form in forms],
            "accepted": [],
            "problems": [],
            "attempts": [],
        }

    # round 1 judged one form; the next call goes on with round 2
    store.append_recall_record(earlier_round(1, ["도윤"]))
    provider = scripted(replies=NOTHING)
    outcome = recall_check(forms_book, base, provider, store.run_id)
    assert outcome.forms_judged == 3 and [r["round"] for r in store.recall_records()] == [1, 2]

    # with the rounds used up, a form without a verdict is left, and nothing is asked
    other = make_book(forms_book.parent.parent.with_name("other"), FORMS_BOOK)
    store = terms_pass_only(other, base, scripted(replies=NOTHING))
    for number in range(1, MAX_ROUNDS + 1):
        store.append_recall_record(earlier_round(number, ["도윤"]))
    silent = FakeProvider("fake/model", fn=lambda system, messages: pytest.fail("asked"))
    outcome = recall_check(other, base, silent, store.run_id)
    assert (outcome.rounds, outcome.forms_judged, outcome.stopped) == (0, 0, None)
    acceptance = check_run(store, FORMS_BOOK, base)
    assert acceptance["without_verdict"] == 3 and not acceptance["passed"]


def test_the_cost_ceiling_stops_the_check_before_a_call_and_a_later_call_goes_on(forms_book, base):
    provider = scripted(replies=NOTHING, recall=lambda user: priced(BAD))
    store = terms_pass_only(forms_book, base, provider)
    outcome = recall_check(forms_book, base, provider, store.run_id, max_cost=0.015)
    assert "ceiling" in outcome.stopped and outcome.spent == pytest.approx(0.01)
    (record,) = store.recall_records()  # the paid attempt is kept
    assert record["status"] == "failed" and len(record["attempts"]) == 1
    assert "stopped by the cost ceiling" in record["failure"]
    assert len(recall_calls(provider)) == 1 and recall_verdicts(store) == {}
    assert store.run()["recall"]["stopped"] == outcome.stopped

    later = scripted(replies=NOTHING)
    outcome = recall_check(forms_book, base, later, store.run_id)
    assert outcome.stopped is None and outcome.forms_judged == 4
    assert [(r["round"], r["status"]) for r in store.recall_records()] == [
        (1, "failed"),
        (1, "ok"),
    ]


def test_calling_the_check_again_on_a_finished_run_asks_nothing(book, base):
    provider = scripted(replies=MISSING_NAME, recall={"도윤": "name"})
    outcome, store, _ = run(book, base, provider)
    silent = FakeProvider("fake/model", fn=lambda system, messages: pytest.fail("asked"))
    again = recall_check(book, base, silent, store.run_id)
    assert (again.rounds, again.forms_judged, again.terms_added) == (0, 0, 0)
    assert len(store.recall_records()) == 1


# --- the example sentences -------------------------------------------------------------------


def examples_of(base, text: str, form: str = "도윤"):
    (question,) = [
        q
        for q in recall_questions(book_steps("# 첫 장\n\n" + text), TermList(), base, set())
        if q.form == form
    ]
    return question


def test_examples_are_the_first_middle_and_last_use_and_repeats_are_dropped(base):
    sentences = [
        "도윤이 아침에 일어났다.",
        "도윤이 점심을 먹었다.",
        "도윤이 낮잠을 잤다.",
        "도윤이 저녁을 먹었다.",
        "도윤이 잠들었다.",
    ]
    question = examples_of(base, " ".join(sentences))
    assert question.uses == 5 and question.examples == (
        sentences[0],
        sentences[2],
        sentences[4],
    )
    # the same sentence holds the first, middle and last use: it is sent once
    question = examples_of(base, "도윤은 웃었고 도윤이 왔고 도윤에게 말했다. 끝났다.")
    assert question.uses == 3 and question.examples == (
        "도윤은 웃었고 도윤이 왔고 도윤에게 말했다.",
    )


def test_a_long_sentence_is_cut_to_a_window_that_holds_the_form(base):
    side = "아이가 책을 읽었다, " * 25
    sentence = f"{side}도윤이  왔고\n{side}"
    text = f"{sentence}. 도윤이 갔다. 도윤이 웃었다."
    question = examples_of(base, text)
    first = question.examples[0]
    assert first.startswith("…") and first.endswith("…") and "도윤이 왔고" in first
    assert len(first) <= EXAMPLE_CHARACTERS + 2 and "  " not in first and "\n" not in first
    assert question.examples[1:] == ("도윤이 갔다.", "도윤이 웃었다.")


def test_questions_are_ordered_by_first_step_then_form_and_skip_judged_forms(forms_book, base):
    questions = recall_questions(book_steps(FORMS_BOOK), TermList(), base, set())
    assert [q.form for q in questions] == FORMS
    judged = recall_questions(book_steps(FORMS_BOOK), TermList(), base, {"도윤", "칠레"})
    assert [q.form for q in judged] == ["마담", "벨리니"]
    twice = recall_questions(
        book_steps("# 첫 장\n\n칠레는 웃었다. 칠레가 갔다."), TermList(), base, set()
    )
    assert twice == []  # two uses are not recurring


# --- the commands ----------------------------------------------------------------------------


def test_cli_run_asks_the_recall_check_with_its_role_settings(
    book, lexicon_path, tmp_path, capsys, monkeypatch
):
    provider = scripted(replies=MISSING_NAME, recall={"도윤": "name"})
    made = use_provider(monkeypatch, provider)
    main(["books", "glossary", "run", str(book), "--lexicon", str(lexicon_path),
          "--data-dir", str(tmp_path)])  # fmt: skip
    out = capsys.readouterr().out
    assert "recall check of run" in out and "1 rounds, 1 forms judged, 1 terms added" in out
    assert "acceptance passed" in out and "now the book's active run" in out
    assert made[:2] == [("anthropic", "claude-haiku-5-5")] * 2
    (params,) = [
        p
        for (s, _), p in zip(provider.calls, provider.params, strict=True)
        if s == RECALL_SYSTEM_PROMPT
    ]
    assert params == {
        "max_tokens": 16000,
        "effort": "high",
        "thinking": True,
        "schema": RECALL_SCHEMA,
    }
    store = RunStore(glossary_dir(book) / active_run(glossary_dir(book)))
    assert store.run()["recall"]["settings"]["effort"] == "high"
    (record,) = store.recall_records()  # every record names the model and settings it was made with
    assert (record["model"], record["settings"]["effort"]) == ("fake/model", "high")
    assert "도윤" in store.terms()

    made.clear()  # the role is changed one setting at a time, like the others
    main(["books", "glossary", "run", str(book), "--lexicon", str(lexicon_path),
          "--data-dir", str(tmp_path), "--role", "recall.provider=openrouter",
          "--role", "recall.model=vendor/model"])  # fmt: skip
    assert made[1] == ("openrouter", "vendor/model")


def test_cli_recall_judges_a_run_and_leaves_activation_to_the_activate_command(
    book, base, lexicon_path, tmp_path, capsys, monkeypatch
):
    store = terms_pass_only(book, base, scripted(replies=MISSING_NAME))
    # a judgement stored before the check (here one of an older shape) is dropped, not reported:
    # the check may change the list, and the run is judged again after it
    store.update_run(acceptance={"passed": True, "steps": 3, "steps_done": 3})
    use_provider(monkeypatch, scripted(replies=MISSING_NAME, recall={"도윤": "name"}))
    common = ["--lexicon", str(lexicon_path), "--data-dir", str(tmp_path)]
    with pytest.raises(SystemExit, match="no --run given"):
        main(["books", "glossary", "recall", str(book), *common])
    main(["books", "glossary", "recall", str(book), "--run", store.run_id, *common])
    out = capsys.readouterr().out
    assert "1 forms judged, 1 terms added" in out and "acceptance passed" in out
    assert store.run()["acceptance"]["without_verdict"] == 0
    assert active_run(glossary_dir(book)) is None
    main(["books", "glossary", "activate", str(book), "--run", store.run_id, *common])
    assert f"active run: {store.run_id}" in capsys.readouterr().out


def test_cli_recall_exits_non_zero_when_the_run_is_not_accepted(
    book, base, lexicon_path, tmp_path, capsys, monkeypatch
):
    store = terms_pass_only(book, base, scripted(replies=MISSING_NAME))
    use_provider(monkeypatch, scripted(replies=MISSING_NAME, recall={"도윤": "word"}))
    with pytest.raises(SystemExit, match="is not accepted"):
        main(["books", "glossary", "recall", str(book), "--run", store.run_id,
              "--lexicon", str(lexicon_path), "--data-dir", str(tmp_path)])  # fmt: skip
    assert "acceptance FAILED" in capsys.readouterr().out
    assert "acceptance FAILED" in store.report_path.read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="no run with a terms list"):
        main(["books", "glossary", "recall", str(book), "--run", "nonexistent",
              "--lexicon", str(lexicon_path), "--data-dir", str(tmp_path)])  # fmt: skip
