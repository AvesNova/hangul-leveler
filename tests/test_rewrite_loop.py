"""The rewrite loop for one section and a run, with a scripted fake model."""

import json
import threading
from types import SimpleNamespace

import pytest

from call_logs import logged_calls
from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.books.rewritten import rewrite_source
from leveler.rewrite.attempt import apply_changes, paragraphs_of
from leveler.rewrite.difficulty import NOT_READ, Band, Budget, SectionScorer, WindowCap
from leveler.rewrite.loop import Context, rewrite_section
from leveler.rewrite.made_by import MadeBy
from leveler.rewrite.plan import PlanSettings, SectionPlan
from leveler.rewrite.planned import PlanArm
from leveler.rewrite.prompts import (
    ANSWER_BLIND_SYSTEM,
    FACTS_AUDIT_SYSTEM,
    FACTS_SYSTEM,
    PLAN_DRAFT_FORMAT,
    PROMPT_VERSION,
    QUIZ_OPTIONS_SYSTEM,
    QUIZ_SYSTEM,
)
from leveler.rewrite.providers import PERMANENT, FakeProvider, ProviderError, content_text
from leveler.rewrite.roles import DEFAULT_ROLES, LOOP_ROLES, Calls
from leveler.rewrite.run import continue_run, rewrite_sections, section_record, write_book
from leveler.rewrite.sections import Section, SectionSizes
from leveler.text import tags

SOURCE = ("민지는 시장에 갔다 그리고 어려운 사과를 샀다", "민지는 집에 돌아왔다")
DRAFT = "민지는 시장에 갔다 그리고 어려운 과일을 샀다\n\n민지는 집에 돌아왔다"
FACT = {
    "question": "Did 민지 buy apples?",
    "kind": "yes_no",
    "options": [],
    "answer": "yes",
    "importance": "story",
}
QUIZ = {
    "question": "Where did 민지 go first?",
    "options": ["home", "the market", "Minji's school", "a park", "a shop"],
    "answer": "B",
}


def _scorer() -> SectionScorer:
    """Every eojeol is a content unit; only 어려운 is likely tapped."""

    def unit(paragraph, word):
        start = paragraph.index(word)
        resolved = SimpleNamespace(
            lemma=word,
            word=word,
            unit=SimpleNamespace(morphs=(SimpleNamespace(end=start + len(word)),)),
        )
        return SimpleNamespace(start=start, kind=tags.KIND_CONTENT, resolved=resolved)

    def analyse(paragraphs):
        return [[unit(p, w) for w in dict.fromkeys(p.split())] for p in paragraphs]

    return SectionScorer(
        "book",
        analyse,
        lambda before, units: [0.1 if u.unit.lemma == "어려운" else 1.0 for u in units],
        lambda section: NOT_READ,
    )


def _model(system: str, messages: list[dict]) -> str:
    text = content_text(messages[-1]["content"])
    if system.startswith(FACTS_SYSTEM[:40]):
        return json.dumps({"facts": [{**FACT, "paragraphs": [1]}]})
    if system == FACTS_AUDIT_SYSTEM:
        verdicts = [
            {"fact": number, "verdict": "ok", "why": ""}
            for number in range(1, text.count("marked answer:") + 1)
        ]
        return json.dumps({"verdicts": verdicts})
    if system.startswith(QUIZ_SYSTEM[:40]):
        return json.dumps({"questions": [{**QUIZ, "paragraphs": [1]}], "names": ["Minji"]})
    if system == ANSWER_BLIND_SYSTEM:
        return json.dumps({"answers": [{"number": 1, "answer": "A"}]})
    if "<passage>" in text:  # checker, open-book filter, final answerer
        if "Where did" in text:
            return json.dumps({"answers": [{"number": 1, "answer": "B"}]})
        # the draft says 과일, not 사과: its reader cannot tell whether 민지 bought apples
        answer = "yes" if "사과" in text else "not_stated"
        return json.dumps({"answers": [{"number": 1, "answer": answer}]})
    if "<your_rewrite>" in text:
        change = {"paragraph": 1, "text": "민지는 시장에 갔다 그리고 사과를 샀다"}
        return json.dumps({"changes": [change], "note": "어려운 removed"})
    assert text.endswith(PLAN_DRAFT_FORMAT)
    changes = [{"paragraph": n, "text": t} for n, t in enumerate(paragraphs_of(DRAFT), 1)]
    return json.dumps({"changes": changes, "note": "draft"})


def _calls(tmp_path, model=_model) -> Calls:
    return Calls(
        DEFAULT_ROLES,
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=model),
    )


BAND = Band(0.0, 10.0, (WindowCap(50, 2.5), WindowCap(4, 0.5)))
BUDGET = Budget(target=BAND, accept=BAND, rewriter_aim=1.0)
MADE_BY = MadeBy(
    book="story",
    learner_version=3,
    learner_fingerprint="a fit",
    code_commit="a commit",
    prompt_version=PROMPT_VERSION,
    roles={role: DEFAULT_ROLES[role] for role in LOOP_ROLES},
    section_sizes=SectionSizes(),
    budget=BUDGET,
    plan=PlanSettings(),
    retelling={"passes": ("draft", "fix")},
)


def _arm(section: Section) -> PlanArm:
    """A plan with no words to keep or replace, retold by a draft and a fix."""
    return PlanArm(SectionPlan(section, 0.0, 0.0, (), 0.0), "the reader", ("draft", "fix"))


def test_paragraph_parsing_and_changes():
    assert paragraphs_of("[1] 가\n\n  \n[2] 나\n다") == ["가", "나\n다"]
    assert apply_changes(["가", "나", "다"], [{"paragraph": 2, "text": "라\n\n마"}]) == [
        "가",
        "라",
        "마",
        "다",
    ]
    assert apply_changes(
        ["가", "나"], [{"paragraph": 1, "text": ""}, {"paragraph": 9, "text": "x"}]
    ) == ["나"]


def _rewriter_requests(calls):
    """(system, messages, params) of every rewriter call, in order."""
    provider = calls.providers["rewriter"]
    return [(*call, params) for call, params in zip(provider.calls, provider.params, strict=True)]


def test_a_fix_shares_the_drafts_cached_prefix_through_the_section_source(tmp_path):
    calls = _calls(tmp_path)
    section = Section(0, "장", 1, 1, SOURCE)
    rewrite_section(calls, _scorer(), BUDGET, section, Context("책", ("민지",)), _arm(section), ())
    (draft_system, draft, draft_params), (fix_system, fix, fix_params) = _rewriter_requests(calls)
    # Same system prompt, same reply schema (it is part of the prefix), same cache lifetime ...
    assert draft_system == fix_system
    assert draft_params == fix_params and draft_params["system_cache_ttl"] == "1h"
    # ... and the same blocks, byte for byte, up to the end of the section's source.
    book, source = draft[0]["content"][:2]
    assert fix[0]["content"][:2] == [book, source]
    assert book["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert source["cache_control"] == {"type": "ephemeral"}
    assert "<source_section>" in source["text"] and "<source_section>" not in book["text"]
    assert "cache_control" not in draft[0]["content"][2]
    assert draft[0]["content"][2] != fix[0]["content"][2]


def test_two_sections_of_a_chapter_share_the_cached_book_prefix(tmp_path):
    sections = [Section(0, "장", 1, 2, SOURCE), Section(0, "장", 2, 2, ("민지는 잤다",))]
    calls = _calls(tmp_path)
    arms = {section.id: _arm(section) for section in sections}
    rewrite_sections(
        sections, _scorer(), calls, MADE_BY, "책", lambda chapter: ("민지",), arms, None,
        lambda records: None, lambda message: None,
    )  # fmt: skip
    requests = _rewriter_requests(calls)
    first = requests[0]
    second = next(r for r in requests if "section 2 of 2" in r[1][0]["content"][1]["text"])
    assert first[0] == second[0] and first[2] == second[2]
    assert first[1][0]["content"][0] == second[1][0]["content"][0]  # byte-identical book block
    assert first[1][0]["content"][1] != second[1][0]["content"][1]  # each its own section


def test_the_closed_book_filter_sees_names_masked_and_drops_are_counted(tmp_path):
    calls = _calls(tmp_path)
    section = Section(0, "장", 1, 1, SOURCE)
    result = rewrite_section(
        calls, _scorer(), BUDGET, section, Context("책", ("민지",)), _arm(section), ()
    )
    closed, opened = _filter_requests(calls)
    assert "민지" not in closed and "Minji" not in closed
    assert "Where did Orvel go first?" in closed and "Semra's school" in closed
    assert "Where did 민지 go first?" in opened and "Minji's school" in opened
    assert result.quiz_written.counts() == {
        "written": 1,
        "dropped_closed_book": 0,
        "dropped_open_book": 0,
        "kept": 1,
        "answer_longest": 0,
        "answer_longest_kept": 0,
        "answer_stands_out": 0,
        "answer_stands_out_kept": 0,
    }
    assert set(result.quiz_written.masks) == {"민지", "Minji"}


def test_run_resumes_and_writes_the_rewritten_book(tmp_path):
    sections = [Section(0, "장", 1, 2, SOURCE), Section(0, "장", 2, 2, ("민지는 잤다",))]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    books = tmp_path / "books"

    def publish(records):
        write_book(books, "story", run_dir, records)

    def run(limit):
        return rewrite_sections(
            sections,
            _scorer(),
            _calls(run_dir),
            MADE_BY,
            "책",
            lambda chapter: (),
            {section.id: _arm(section) for section in sections},
            limit,
            publish,
            lambda m: None,
        )

    assert len(run(limit=1)) == 1
    records = run(limit=None)
    assert [r["number"] for r in records] == [1, 2]
    book = books / "story-rewrite" / "book.md"
    assert book.read_text().startswith("# 0-1\n\n민지는 시장에 갔다 그리고 사과를 샀다")
    assert rewrite_source(book) == books / "story" / "book.md"
    # the second section was told the first one's final rewrite
    calls = logged_calls(run_dir)
    second_draft = [c for c in calls if c["role"] == "rewriter" and c["section"] == sections[1].id][
        0
    ]
    assert (
        "사과를 샀다\n\n민지는 집에 돌아왔다\n</previous_section_rewritten>"
        in second_draft["messages"][0]["content"][1]["text"]
    )


def test_published_book_shows_scene_breaks_when_paragraphs_pair_up(tmp_path):
    record = {
        "id": "s",
        "title": "0-1",
        "level": "at level",
        "lost_facts": 0,
        "quiz": [],
        "source": ["가", "나", "다"],
        "scene_breaks": [2],
        "paragraphs": ["하나", "둘", "셋"],
    }
    book = write_book(tmp_path, "story", tmp_path / "run", [record])
    assert book.read_text() == "# 0-1\n\n하나\n\n둘\n\n* * *\n\n셋\n"
    merged = {**record, "paragraphs": ["하나", "둘셋"]}
    book = write_book(tmp_path, "story", tmp_path / "run", [merged])
    assert "* * *" not in book.read_text()


def test_the_rewrite_file_carries_each_sections_level_and_lost_facts(tmp_path):
    record = {
        "id": "s",
        "title": "0-1",
        "level": "above level",
        "lost_facts": 2,
        "quiz": [],
        "paragraphs": ["하나"],
    }
    book = write_book(tmp_path, "story", tmp_path / "run", [record])
    section = json.loads((book.parent / "rewrite.json").read_text())["sections"][0]
    assert section == {
        "id": "s",
        "title": "0-1",
        "level": "above level",
        "lost_facts": 2,
        "quiz": [],
    }


def test_a_new_run_continues_an_earlier_one(tmp_path):
    earlier, new = tmp_path / "earlier", tmp_path / "new"
    earlier.mkdir()
    new.mkdir()
    (earlier / "sections.jsonl").write_text('{"id": "s1", "paragraphs": ["가"]}\n')
    assert continue_run(new, earlier) == 1
    assert json.loads((new / "sections.jsonl").read_text()) == {
        "id": "s1",
        "paragraphs": ["가"],
        "continued_from": str(earlier),
    }
    assert continue_run(new, earlier) == 0  # never over a run that has sections


def test_a_right_option_longer_than_every_wrong_one_is_flagged():
    from leveler.rewrite.questions import Question, QuizFilter

    def flag(options, answer):
        return QuizFilter(Question("q?", tuple(options), answer, ()), "A", "B").answer_longest

    assert flag(["a", "a long right answer", "b", "c", "d"], "B")
    assert not flag(["aaaa", "bbbb", "c", "d", "e"], "B")  # a tie is no tell
    assert not flag(["a much longer wrong one", "bb", "c", "d", "e"], "B")


def test_a_right_option_stands_out_only_past_both_the_ratio_and_the_margin():
    from leveler.rewrite.option_lengths import (
        ANSWER_LENGTH_MARGIN,
        ANSWER_LENGTH_RATIO,
        answer_stands_out,
        standing_out,
    )
    from leveler.rewrite.questions import Question

    assert (ANSWER_LENGTH_RATIO, ANSWER_LENGTH_MARGIN) == (1.25, 8)

    def question(options, answer):
        return Question("q?", tuple(options), answer, ())

    def flag(right_length, longest_wrong_length, answer="C"):
        options = ["w" * longest_wrong_length, "w", "w", "w", "w" * longest_wrong_length]
        options["ABCDE".index(answer)] = "r" * right_length
        return answer_stands_out(question(options, answer))

    assert flag(40, 32)  # exactly 1.25 times as long and 8 characters longer
    assert not flag(39, 32)  # 7 longer and under 1.25 times
    assert flag(20, 12) and not flag(19, 12)  # the margin decides: 8 longer, 7 longer
    assert flag(50, 40) and not flag(49, 40)  # the ratio decides: 1.25 times, 1.225 times
    assert not flag(48, 40)  # 8 longer, but only 1.2 times as long
    assert not flag(6, 5) and not flag(9, 2)  # short answers: under the margin
    assert not flag(30, 30) and not flag(20, 30)  # a tie, a longer wrong option
    assert flag(40, 32, answer="A") and flag(40, 32, answer="E")

    # lengths are of the stripped text
    assert not answer_stands_out(question(["a" * 12, "b" * 12 + " " * 10, "c", "d", "e"], "B"))
    assert answer_stands_out(question(["a" * 12 + " " * 10, "b" * 20, "c", "d", "e"], "B"))
    # no options (a yes/no fact check), an answer beyond the options
    assert not answer_stands_out(question([], "yes"))
    assert not answer_stands_out(question(["a" * 30, "b"], "E"))
    plain = question(["one", "two", "three", "four", "five"], "A")
    long_answer = question(["a" * 30, "b", "c", "d", "e"], "A")
    assert standing_out([plain, long_answer, plain, long_answer]) == [2, 4]


def test_a_repair_replaces_the_options_unless_it_is_malformed_or_changes_the_answer():
    from leveler.rewrite.option_lengths import merge_repairs, repair_listing
    from leveler.rewrite.questions import Question

    questions = [
        Question(f"question {n}?", ("a" * 30, "b", "c", "d", "e"), "A", (n,)) for n in range(1, 8)
    ]
    even = ["a" * 12, "b" * 11, "c" * 12, "d" * 13, "e" * 12]
    reply = [
        {"number": 1, "options": even, "answer": "A"},
        {"number": 2, "options": even, "answer": "B"},  # the answer letter changed
        {"number": 3, "options": even[:4], "answer": "A"},  # an option is missing
        {"number": 4, "options": [*even[:4], "  "], "answer": "A"},  # an empty option
        {"number": 5, "options": even, "answer": "A"},
        {"number": 5, "options": even, "answer": "A"},  # given twice
        {"number": 7, "options": even, "answer": "A"},  # not sent for repair
        {"number": 9, "options": even, "answer": "A"},  # no such question
        "not an item",
    ]  # and nothing for question 6
    merged, replaced = merge_repairs(questions, [1, 2, 3, 4, 5, 6], reply)
    assert replaced == [1]
    assert merged[0] == Question("question 1?", tuple(even), "A", (1,))
    assert merged[1:] == questions[1:]
    assert questions[0].options[0] == "a" * 30  # the originals are untouched

    listing = repair_listing(questions, [2, 5])
    assert listing.startswith("2. question 2?\n   A. " + "a" * 30 + "\n   B. b\n")
    assert "   Correct: A\n   Source paragraphs: 2\n5. question 5?" in listing
    assert "question 1?" not in listing


LONG_ANSWER_QUIZ = {
    "question": "What did 민지 buy?",
    "options": ["a pear", "the hard apples she saw at the market", "rice", "tea", "fish"],
    "answer": "B",
}
EVEN_OPTIONS = ["some pears", "hard apples", "a rice bag", "Mina's tea", "fresh fish"]


def _quiz_model(written: list[dict], repaired: list[dict]):
    """The scripted model, writing `written` as the quiz and `repaired` as the option repair."""

    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        numbers = range(1, len(written) + 1)
        if system == QUIZ_OPTIONS_SYSTEM:
            return json.dumps({"questions": repaired, "names": ["Mina"]})
        if system.startswith(QUIZ_SYSTEM[:40]):
            questions = [{**q, "paragraphs": [1]} for q in written]
            return json.dumps({"questions": questions, "names": ["Minji"]})
        if system == ANSWER_BLIND_SYSTEM:
            return json.dumps({"answers": [{"number": n, "answer": "A"} for n in numbers]})
        if "<passage>" in text and "Where did" in text:  # open-book filter, final answerer
            return json.dumps({"answers": [{"number": n, "answer": "B"} for n in numbers]})
        return _model(system, messages)

    return model


def _filter_requests(calls):
    """The closed-book and the open-book request of the quiz filter: they are asked at the same
    time, so they are told apart by what they hold, not by the order made."""
    texts = [
        content_text(messages[0]["content"]) for _, messages in calls.providers["quiz_filter"].calls
    ]
    closed, opened = sorted(texts, key=lambda text: "<passage>" in text)
    return closed, opened


def _quiz_calls(calls):
    """(role, kind of call) of the quiz writer's and the filters' calls, in the order made."""
    systems = {path.stem: path.read_text() for path in (calls.directory / "prompts").iterdir()}
    kinds = {QUIZ_OPTIONS_SYSTEM: "repair", ANSWER_BLIND_SYSTEM: "closed book"}
    return [
        (call["role"], kinds.get(systems[call["system"]], "other"))
        for call in logged_calls(calls.directory)
        if call["role"] in ("quiz_writer", "quiz_filter")
    ]


def test_flagged_questions_are_repaired_once_before_the_filters(tmp_path):
    repaired = [{"number": 2, "options": EVEN_OPTIONS, "answer": "B"}]
    calls = _calls(tmp_path, _quiz_model([QUIZ, LONG_ANSWER_QUIZ], repaired))
    section = Section(0, "장", 1, 1, SOURCE)
    result = rewrite_section(
        calls, _scorer(), BUDGET, section, Context("책", ("민지",)), _arm(section), ()
    )
    # the writer, then its repair, then the two filters (asked together: either order)
    quiz_calls = _quiz_calls(calls)
    assert quiz_calls[:2] == [("quiz_writer", "other"), ("quiz_writer", "repair")]
    assert sorted(quiz_calls[2:]) == [("quiz_filter", "closed book"), ("quiz_filter", "other")]
    # the repair is sent the source and only the flagged question, under its number
    request = content_text(calls.providers["quiz_writer"].calls[1][1][0]["content"])
    assert "<section>\n[1] 민지는 시장에" in request
    assert "2. What did 민지 buy?" in request and "Correct: B" in request
    assert "Where did 민지 go first?" not in request
    # both filters see the repaired options, with the repair's names masked too
    closed, opened = _filter_requests(calls)
    for seen in (closed, opened):
        assert "hard apples" in seen and "she saw at the market" not in seen
    assert "Mina's tea" in opened and "Mina" not in closed
    assert result.quiz_written.questions[1].question.options == tuple(EVEN_OPTIONS)
    assert [q.options[1] for q in result.quiz_option_repair.written] == [
        "the market",
        "the hard apples she saw at the market",
    ]
    # the reader's quiz is the repaired one
    assert result.quiz_answers[1].question.options == tuple(EVEN_OPTIONS)

    record = json.loads(json.dumps(section_record(result, MADE_BY, 0.0)))  # as it reads back
    assert record["level"] == result.level and record["lost_facts"] == result.final.failed_facts
    assert "accepted" not in record
    assert record["attempts"][result.chosen]["level"] == result.level
    assert record["quiz_option_repair"] == {"flagged": [2], "replaced": [2]}
    assert record["quiz_written_before_option_repair"][1]["options"] == LONG_ANSWER_QUIZ["options"]
    assert record["quiz_written"][1]["options"] == EVEN_OPTIONS
    assert record["quiz_written"][1]["answer_stands_out"] is False
    statistics = record["quiz_filter"]
    assert statistics["answer_stands_out_before_repair"] == 1
    assert statistics["option_repairs_replaced"] == 1
    assert statistics["answer_stands_out"] == 0 and statistics["answer_stands_out_kept"] == 0
    assert record["quiz_names"] == ["Minji", "Mina"]


def test_an_unusable_repair_keeps_the_question_and_is_not_tried_again(tmp_path):
    repaired = [{"number": 2, "options": EVEN_OPTIONS, "answer": "C"}]
    calls = _calls(tmp_path, _quiz_model([QUIZ, LONG_ANSWER_QUIZ], repaired))
    section = Section(0, "장", 1, 1, SOURCE)
    result = rewrite_section(
        calls, _scorer(), BUDGET, section, Context("책", ("민지",)), _arm(section), ()
    )
    assert [role for role, kind in _quiz_calls(calls)].count("quiz_writer") == 2
    assert result.quiz_written.questions[1].question.options == tuple(LONG_ANSWER_QUIZ["options"])
    statistics = section_record(result, MADE_BY, 0.0)["quiz_filter"]
    assert statistics["answer_stands_out_before_repair"] == 1
    assert statistics["option_repairs_replaced"] == 0
    assert statistics["answer_stands_out"] == 1 and statistics["answer_stands_out_kept"] == 1


def test_a_repair_reply_cut_off_at_the_output_limit_keeps_the_quiz_as_written():
    from leveler.rewrite.questions import Question, repair_option_lengths
    from leveler.rewrite.roles import ReplyCutOff

    class CutOff:
        def json(self, *arguments):
            raise ReplyCutOff("stopped at the output limit")

    quiz = [Question.from_json({**LONG_ANSWER_QUIZ, "paragraphs": [1]})]
    repair = repair_option_lengths(CutOff(), Section(0, "장", 1, 1, SOURCE), quiz)
    assert repair.questions == quiz and repair.flagged == [1] and repair.replaced == []


def test_no_repair_call_is_made_when_no_question_is_flagged(tmp_path):
    calls = _calls(tmp_path)
    section = Section(0, "장", 1, 1, SOURCE)
    result = rewrite_section(
        calls, _scorer(), BUDGET, section, Context("책", ("민지",)), _arm(section), ()
    )
    quiz_calls = _quiz_calls(calls)
    assert quiz_calls[0] == ("quiz_writer", "other")
    assert sorted(quiz_calls[1:]) == [("quiz_filter", "closed book"), ("quiz_filter", "other")]
    record = json.loads(json.dumps(section_record(result, MADE_BY, 0.0)))  # as it reads back
    assert record["quiz_option_repair"] == {"flagged": [], "replaced": []}
    assert record["quiz_written_before_option_repair"] == [{**QUIZ, "paragraphs": [1]}]
    assert record["quiz_filter"]["answer_stands_out_before_repair"] == 0


def test_a_record_written_before_the_option_repair_is_still_read(tmp_path):
    """Old run records stay on disk: a run resumes past them, the book and its quiz are
    published from them, and the closed-book recheck reads their written questions."""
    from leveler.books.rewritten import section_quiz

    sections = [Section(0, "장", 1, 2, SOURCE), Section(0, "장", 2, 2, ("민지는 잤다",))]
    old_question = {**QUIZ, "paragraphs": [1]}
    old_record = {
        "id": sections[0].id,
        "title": "0-1",
        "number": 1,
        "level": "at level",
        "lost_facts": 0,
        "source": list(SOURCE),
        "quiz_written": [
            {**old_question, "closed_book": "A", "open_book": "B", "answer_longest": False}
        ],
        "quiz_names": ["Minji"],
        "quiz_filter": {"written": 1, "kept": 1, "answer_longest": 0, "answer_longest_kept": 0},
        "quiz": [old_question],
        "quiz_model_answers": ["B"],
        "paragraphs": ["민지는 시장에 갔다"],
    }
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "sections.jsonl").write_text(json.dumps(old_record, ensure_ascii=False) + "\n")
    books = tmp_path / "books"
    records = rewrite_sections(
        sections,
        _scorer(),
        _calls(run_dir),
        MADE_BY,
        "책",
        lambda chapter: (),
        {section.id: _arm(section) for section in sections},
        None,
        lambda finished: write_book(books, "story", run_dir, finished),
        lambda message: None,
    )
    assert records[0] == old_record  # kept as written, not written again
    assert "quiz_written_before_option_repair" in records[1]
    book = books / "story-rewrite" / "book.md"
    assert section_quiz(book, 0) == {"section": sections[0].id, "questions": [old_question]}


def test_importance_is_in_a_facts_json_and_not_in_a_quizs():
    from leveler.rewrite.questions import Question

    quiz = Question.from_json({**QUIZ, "paragraphs": [1]})
    assert "importance" not in quiz.to_json()
    fact = Question.from_json({**FACT, "paragraphs": [1]})
    assert fact.importance == "story" and fact.counts_against_text
    assert Question.from_json(fact.to_json()) == fact
    detail = Question.from_json({**FACT, "importance": "detail", "paragraphs": [1]})
    assert not detail.counts_against_text


def _audited(verdicts: list[dict], checker_answer: str | None = None):
    """The scripted model with its audit reply replaced by `verdicts`, and, when given, every
    answer to the fact check replaced by `checker_answer`."""

    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        if system == FACTS_AUDIT_SYSTEM:
            return json.dumps({"verdicts": verdicts})
        if checker_answer and "<passage>" in text and "Did 민지" in text:
            return json.dumps({"answers": [{"number": 1, "answer": checker_answer}]})
        return _model(system, messages)

    return model


def _rewrite_audited(tmp_path, model):
    calls = _calls(tmp_path, model)
    section = Section(0, "장", 1, 1, SOURCE)
    result = rewrite_section(
        calls, _scorer(), BUDGET, section, Context("책", ()), _arm(section), ()
    )
    return calls, result


def test_a_fact_the_audit_faults_is_not_checked_against_the_retelling_and_is_recorded(tmp_path):
    verdict = {"fact": 1, "verdict": "false_premise", "why": "wrong name"}
    calls, result = _rewrite_audited(tmp_path, _audited([verdict]))
    assert result.final.facts == []
    audit = section_record(result, MADE_BY, 0.0)["facts"][0]["audit"]
    assert audit == {"verdict": "false_premise", "why": "wrong name"}
    (sent,) = (content_text(m[0]["content"]) for _, m in calls.providers["fact_auditor"].calls)
    assert "1. Did 민지 buy apples?" in sent and "marked answer: yes" in sent
    assert sent.startswith("<section>\n[1] 민지는") and "</questions>" in sent


def test_a_fact_with_no_verdict_in_the_reply_is_kept_as_not_judged(tmp_path):
    _, result = _rewrite_audited(tmp_path, _audited([]))
    assert len(result.final.facts) == 1
    audit = section_record(result, MADE_BY, 0.0)["facts"][0]["audit"]
    assert audit == {"verdict": "not_judged", "why": ""}


def test_no_audit_is_made_when_the_checker_dropped_every_fact(tmp_path):
    calls, result = _rewrite_audited(tmp_path, _audited([], checker_answer="no"))
    assert "fact_auditor" not in calls.providers and result.final.facts == []
    assert "audit" not in section_record(result, MADE_BY, 0.0)["facts"][0]


# --- the fact chain and the quiz chain are prepared at the same time ----------------------------

WAIT_SECONDS = 5  # a failing test fails on an assertion after this long, it does not hang


def _gated(model, gates: dict):
    """`model`, except that a call picked by a gate waits for its event (a timeout fails an
    assertion) and sets another when it has replied. `gates`: name -> (is_this_call(system,
    text), event to wait for or None, event to set after replying or None, assertion message)."""

    def gated(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        for is_this_call, wait_for, set_after, message in gates.values():
            if is_this_call(system, text):
                if wait_for is not None:
                    assert wait_for.wait(WAIT_SECONDS), message
                reply = model(system, messages)
                if set_after is not None:
                    set_after.set()
                return reply
        return model(system, messages)

    return gated


def _is_fact_writer(system, text):
    return system.startswith(FACTS_SYSTEM[:40])


def _is_quiz_writer(system, text):
    return system.startswith(QUIZ_SYSTEM[:40])


def _is_closed_book(system, text):
    return system == ANSWER_BLIND_SYSTEM


def _is_open_book(system, text):
    return "<passage>" in text and "Where did" in text  # also the final answerer, later


def _is_audit(system, text):
    return system == FACTS_AUDIT_SYSTEM


def _prepared(tmp_path, model):
    calls = _calls(tmp_path, model)
    section = Section(0, "장", 1, 1, SOURCE)
    result = rewrite_section(
        calls, _scorer(), BUDGET, section, Context("책", ("민지",)), _arm(section), ()
    )
    return result, json.loads(json.dumps(section_record(result, MADE_BY, 0.0)))


def test_the_fact_writer_and_the_quiz_writer_are_asked_at_the_same_time(tmp_path):
    fact_started, quiz_started = threading.Event(), threading.Event()

    def held(system, messages):
        text = content_text(messages[-1]["content"])
        if _is_fact_writer(system, text):
            fact_started.set()
            assert quiz_started.wait(WAIT_SECONDS), "the quiz was not asked meanwhile"
        elif _is_quiz_writer(system, text):
            quiz_started.set()
            assert fact_started.wait(WAIT_SECONDS), "the facts were not asked meanwhile"
        return _model(system, messages)

    result, record = _prepared(tmp_path, held)
    assert result.quiz_written.counts()["kept"] == 1 and record["lost_facts"] == 0


def test_the_closed_book_and_open_book_answers_are_asked_at_the_same_time(tmp_path):
    closed_started, open_started = threading.Event(), threading.Event()

    def held(system, messages):
        text = content_text(messages[-1]["content"])
        if _is_closed_book(system, text):
            closed_started.set()
            assert open_started.wait(WAIT_SECONDS), "the open-book call was not made meanwhile"
        elif _is_open_book(system, text):
            open_started.set()
            assert closed_started.wait(WAIT_SECONDS), "the closed-book call was not made meanwhile"
        return _model(system, messages)

    result, _ = _prepared(tmp_path, held)
    assert result.quiz_written.counts()["kept"] == 1


def test_the_record_is_the_same_whichever_chain_finishes_last(tmp_path):
    _, plain = _prepared(tmp_path / "plain", _model)
    quiz_done, audited = threading.Event(), threading.Event()
    facts_last = _gated(
        _model,
        {
            "facts": (_is_fact_writer, quiz_done, None, "the quiz chain did not finish first"),
            "open": (_is_open_book, None, quiz_done, ""),
        },
    )
    _, with_facts_last = _prepared(tmp_path / "facts-last", facts_last)
    quiz_last = _gated(
        _model,
        {
            "quiz": (_is_quiz_writer, audited, None, "the fact chain did not finish first"),
            "audit": (_is_audit, None, audited, ""),
        },
    )
    _, with_quiz_last = _prepared(tmp_path / "quiz-last", quiz_last)

    def made(record: dict) -> dict:  # the clock's second may change between two preparations
        return {key: value for key, value in record.items() if key != "finished"}

    assert made(with_facts_last) == made(plain) and made(with_quiz_last) == made(plain)


def test_an_error_in_one_chain_is_raised_after_the_other_chain_has_finished(tmp_path):
    finished = threading.Event()

    def quiz_fails(system, messages):
        if _is_quiz_writer(system, ""):
            raise ProviderError("the quiz writer refused", PERMANENT)
        return _model(system, messages)

    audited_facts = _gated(
        quiz_fails, {"audit": (_is_audit, None, finished, "")}
    )  # the fact chain's last call
    with pytest.raises(ProviderError, match="refused"):
        _prepared(tmp_path, audited_facts)
    assert finished.is_set()
