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
from leveler.books.glossary import recall
from leveler.books.glossary.acceptance import (
    UNEXPLAINED_USES_LIMIT,
    RunNotAccepted,
    check_run,
    walk_unexplained,
)
from leveler.books.glossary.recall import (
    EXAMPLE_CHARACTERS,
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


def test_verdicts_do_not_excuse_uses_over_the_limit(book, base):
    book.write_text(BOOK.replace("도윤은 웃었다.", "도윤은 웃었다. " * 31), encoding="utf-8")
    provider = scripted(replies=MISSING_NAME, recall={"도윤": "word"})
    with pytest.raises(RunNotAccepted, match="FAILED: 34 uses .*per 10,000"):
        run(book, base, provider)
    store = only_run(book)
    acceptance = store.run()["acceptance"]
    assert acceptance["without_verdict"] == 0 and acceptance["verdicts"]["word"] == 1
    assert len(acceptance["failures"]) == 1 and active_run(glossary_dir(book)) is None


def test_a_run_without_the_recall_check_has_forms_without_a_verdict(book, base):
    store = terms_pass_only(book, base, scripted(replies=MISSING_NAME))
    acceptance = check_run(store, BOOK, base, 2)
    assert acceptance["without_verdict"] == 1 and not acceptance["passed"]
    assert acceptance["without_verdict_uses"] == 4
    assert acceptance["allowed_without_verdict_uses"] == 3
    assert acceptance["verdicts"] == {"name": 0, "invented": 0, "word": 0, "form": 0}
    assert acceptance["failures"] == [
        "4 uses of 1 recurring unexplained words have no verdict of the recall check "
        "(allowed 3 uses: 3 per 10,000)"
    ]


def test_the_recall_check_is_asked_through_a_chapter_the_terms_pass_has_covered(book, base):
    partial = terms_pass_only_through(book, base, 0)
    with pytest.raises(ResumeRefused, match="terms pass has not covered chapter 2"):
        recall_check(book, base, scripted(), partial.run_id)  # the last chapter, when none is named
    with pytest.raises(ResumeRefused, match="terms pass has not covered chapter 1"):
        recall_check(book, base, scripted(), partial.run_id, through_chapter=1)
    with pytest.raises(ValueError, match="chapters 0 to 2, not 3"):
        recall_check(book, base, scripted(), partial.run_id, through_chapter=3)
    partial.update_run(acceptance={"passed": True})  # a judgement made before the check
    outcome = recall_check(book, base, scripted(), partial.run_id, through_chapter=0)
    assert outcome.through_chapter == 0 and partial.run()["recall"]["through_chapter"] == 0
    # the check may change the list: the earlier judgement no longer describes the run
    assert "acceptance" not in partial.run()
    run_terms_pass(request(book, resume=partial.run_id), base, scripted(), print, print)
    book.write_text(BOOK + "\n끝.\n", encoding="utf-8")
    with pytest.raises(ResumeRefused, match="another text"):
        recall_check(book, base, scripted(), partial.run_id)


def test_a_partial_list_is_asked_about_forms_that_recur_in_the_whole_book(tmp_path, base):
    """도윤 is written twice in the first chapter and four times in the book: asked through the
    first chapter, with the book's count and sentences of the first chapter only. 칠레 is written
    three times, all in the last chapter: asked when the list reaches it."""
    text = BOOK + "\n칠레는 웃었다. 칠레가 왔다. 칠레도 갔다.\n"
    book = make_book(tmp_path, text)
    provider = scripted(replies=MISSING_NAME, recall={"도윤": "name", "칠레": "name"})
    outcome, store, _ = run(book, base, provider, through_chapter=0)
    (user,) = recall_calls(provider)
    assert user == (
        "1. 도윤 (written 4 times)\n"
        "   - 도윤은 푸른달 서점에서 일했다.\n"
        "   - 도윤이 루미나크를 보았다."
    )
    (record,) = store.recall_records()
    assert record["through_chapter"] == 0
    assert [(q["form"], q["uses"], q["first_chapter"]) for q in record["questions"]] == [
        ("도윤", 4, 0)
    ]
    assert outcome.acceptance["through_chapter"] == 0 and outcome.acceptance["passed"]
    assert outcome.acceptance["recurring_unexplained_words"] == 0  # 칠레 is not met yet

    extended, _, _ = run(book, base, provider, resume=store.run_id)
    first, second = recall_calls(provider)  # 도윤 has its verdict: not asked again
    assert first == user and second.startswith("1. 칠레 (written 3 times)\n")
    assert [r["through_chapter"] for r in store.recall_records()] == [0, 2]
    assert [r["round"] for r in store.recall_records()] == [1, 2]  # numbered through the run
    assert (store.terms()["칠레"].step, store.terms()["칠레"].chapter) == (3, 2)
    assert extended.recall.forms_judged == 1 and extended.acceptance["through_chapter"] == 2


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


def test_rounds_are_numbered_through_the_run_and_limited_in_each_call(
    forms_book, base, monkeypatch
):
    store = terms_pass_only(forms_book, base, scripted(replies=NOTHING))
    earlier_round = {
        "round": 1,
        "batch": 1,
        "status": "ok",
        "verdicts": [verdict("도윤")],
        "accepted": [],
        "problems": [],
        "attempts": [],
    }
    # round 1 judged one form; the next call goes on with round 2
    store.append_recall_record(earlier_round)
    provider = scripted(replies=NOTHING)
    outcome = recall_check(forms_book, base, provider, store.run_id)
    assert outcome.forms_judged == 3 and [r["round"] for r in store.recall_records()] == [1, 2]
    assert outcome.rounds == 1 and outcome.walk is not None

    # a call that has asked its rounds leaves the forms without a verdict to acceptance
    other = make_book(forms_book.parent.parent.with_name("other"), FORMS_BOOK)
    store = terms_pass_only(other, base, scripted(replies=NOTHING))
    store.append_recall_record(earlier_round)
    monkeypatch.setattr(recall, "MAX_ROUNDS", 0)
    silent = FakeProvider("fake/model", fn=lambda system, messages: pytest.fail("asked"))
    outcome = recall_check(other, base, silent, store.run_id)
    assert (outcome.rounds, outcome.forms_judged, outcome.stopped) == (0, 0, None)
    acceptance = check_run(store, FORMS_BOOK, base, 0)
    assert acceptance["without_verdict"] == 3 and acceptance["without_verdict_uses"] == 12
    assert not acceptance["passed"]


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


def questions_of(base, markdown: str, judged: frozenset[str] = frozenset(), through: int = 0):
    """The questions about a book with an empty list, asked through chapter `through`."""
    walk = walk_unexplained(book_steps(markdown), TermList(), base)
    return recall_questions(walk, set(judged), through)


def examples_of(base, text: str, form: str = "도윤"):
    (question,) = [q for q in questions_of(base, "# 첫 장\n\n" + text) if q.form == form]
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
    assert [q.form for q in questions_of(base, FORMS_BOOK)] == FORMS
    judged = questions_of(base, FORMS_BOOK, frozenset({"도윤", "칠레"}))
    assert [q.form for q in judged] == ["마담", "벨리니"]
    assert (
        questions_of(base, "# 첫 장\n\n칠레는 웃었다. 칠레가 갔다.") == []
    )  # two uses: not recurring
    # the third use is in a later chapter: recurring in the book, and asked from its first use
    later = "# 첫 장\n\n칠레는 웃었다. 칠레가 갔다.\n\n# 둘째 장\n\n칠레도 왔다.\n\n마담은 웃었다."
    (question,) = questions_of(base, later + " 마담이 갔다. 마담도 왔다.")
    assert (question.form, question.uses) == ("칠레", 3)
    assert question.examples == ("칠레는 웃었다.", "칠레가 갔다.")
    both = questions_of(base, later + " 마담이 갔다. 마담도 왔다.", through=1)
    assert [(q.form, q.first_chapter) for q in both] == [("칠레", 0), ("마담", 1)]


# --- the commands ----------------------------------------------------------------------------


def test_cli_run_asks_the_recall_check_with_its_role_settings(
    book, lexicon_path, tmp_path, capsys, monkeypatch
):
    provider = scripted(replies=MISSING_NAME, recall={"도윤": "name"})
    made = use_provider(monkeypatch, provider)
    main(["books", "glossary", "run", str(book), "--lexicon", str(lexicon_path),
          "--data-dir", str(tmp_path)])  # fmt: skip
    out = capsys.readouterr().out
    assert "recall check of run" in out
    assert "through chapter 2: 1 rounds, 1 forms judged, 1 terms added" in out
    assert "acceptance through chapter 2 of chapters 0 to 2 passed" in out
    assert "the book's active list, usable through chapter 2" in out
    assert made[:2] == [("anthropic", "claude-haiku-5-5")] * 2
    (params,) = [
        p
        for (s, _), p in zip(provider.calls, provider.params, strict=True)
        if s == RECALL_SYSTEM_PROMPT
    ]
    params.pop("batch_slot")  # the command reuses paid replies: each call holds a batch slot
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
