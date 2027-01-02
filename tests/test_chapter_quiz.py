"""The quiz of a chapter (rewrite/chapter_quiz.py): its chain with a scripted model, the questions
the reader is asked, and the file it is kept in."""

import json
import threading
from types import SimpleNamespace

import pytest

from call_logs import logged_calls
from chapter_quizzes import store_quiz
from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.books.glossary.calls import CostCeilingReached
from leveler.rewrite.chapter_quiz import (
    QUIZ_SHOWN,
    QUIZ_WRITTEN,
    ChapterQuiz,
    ChapterQuizFileError,
    chapter_of_label,
    chapter_quiz_path,
    has_chapter_quiz,
    load_chapter_quiz,
    make_chapter_quiz,
    quiz_label,
    spread_over_chapter,
    store_chapter_quiz,
)
from leveler.rewrite.prompts import (
    ANSWER_BLIND_SYSTEM,
    PROMPT_VERSION,
    QUIZ_OPTIONS_SYSTEM,
    QUIZ_SYSTEM,
)
from leveler.rewrite.providers import Completion, FakeProvider, content_text
from leveler.rewrite.questions import FilteredQuiz, OptionRepair, Question, QuizFilter
from leveler.rewrite.roles import DEFAULT_ROLES, Calls
from test_rewrite_loop import QUIZ, SOURCE, _calls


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


def _quiz_model(written: list[dict], repaired: list[dict] = (), closed="A", opened="B"):
    """A model that writes `written` as the quiz and `repaired` as the option repair, and answers
    every question `closed` without the text and `opened` with it."""

    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        numbers = range(1, len(written) + 1)
        if system == QUIZ_OPTIONS_SYSTEM:
            return json.dumps({"questions": list(repaired), "names": ["Mina"]})
        if system.startswith(QUIZ_SYSTEM[:40]):
            questions = [{"paragraphs": [1], **q} for q in written]
            return json.dumps({"questions": questions, "names": ["Minji"]})
        answer = closed if system == ANSWER_BLIND_SYSTEM else opened
        assert system == ANSWER_BLIND_SYSTEM or "<passage>" in text
        return json.dumps({"answers": [{"number": n, "answer": answer} for n in numbers]})

    return model


def _made(tmp_path, model):
    calls = _calls(tmp_path, model)
    return calls, make_chapter_quiz(calls, 3, SOURCE, ("민지",))


def _requests(calls, role):
    return [content_text(messages[0]["content"]) for _, messages in calls.providers[role].calls]


def _filter_requests(calls):
    """The closed-book and the open-book request of the quiz filter: they are asked at the same
    time, so they are told apart by what they hold, not by the order made."""
    closed, opened = sorted(_requests(calls, "quiz_filter"), key=lambda text: "<passage>" in text)
    return closed, opened


def _quiz_calls(calls):
    """(role, kind of call) of every call, in the order made."""
    systems = {path.stem: path.read_text() for path in (calls.directory / "prompts").iterdir()}
    kinds = {QUIZ_OPTIONS_SYSTEM: "repair", ANSWER_BLIND_SYSTEM: "closed book"}
    return [
        (call["role"], kinds.get(systems[call["system"]], "other"))
        for call in logged_calls(calls.directory)
    ]


def test_forty_questions_are_asked_for_from_the_whole_source_chapter(tmp_path):
    calls, _ = _made(tmp_path, _quiz_model([QUIZ]))
    (system, messages) = calls.providers["quiz_writer"].calls[0]
    assert (QUIZ_WRITTEN, QUIZ_SHOWN) == (40, 10) and "40" in system and "section" not in system
    request = content_text(messages[0]["content"])
    assert all(paragraph in request for paragraph in SOURCE) and "section" not in request
    # room for the thinking and the reply of 40 questions, under the model's 128,000
    assert DEFAULT_ROLES["quiz_writer"].max_tokens == 96_000
    assert {call["section"] for call in logged_calls(calls.directory)} == {"ch03-quiz"}


def test_the_closed_book_filter_sees_names_masked_and_drops_are_counted(tmp_path):
    calls, quiz = _made(tmp_path, _quiz_model([QUIZ]))
    closed, opened = _filter_requests(calls)
    assert "민지" not in closed and "Minji" not in closed
    assert "Where did Orvel go first?" in closed and "Semra's school" in closed
    assert "Where did 민지 go first?" in opened and "Minji's school" in opened
    assert quiz.filtered.counts() == {
        "written": 1,
        "dropped_closed_book": 0,
        "dropped_open_book": 0,
        "kept": 1,
        "answer_longest": 0,
        "answer_longest_kept": 0,
        "answer_stands_out": 0,
        "answer_stands_out_kept": 0,
    }
    assert set(quiz.filtered.masks) == {"민지", "Minji"}
    assert [question.question for question in quiz.shown] == ["Where did 민지 go first?"]


def test_flagged_questions_are_repaired_once_before_the_filters(tmp_path):
    repaired = [{"number": 2, "options": EVEN_OPTIONS, "answer": "B"}]
    calls, quiz = _made(tmp_path, _quiz_model([QUIZ, LONG_ANSWER_QUIZ], repaired))
    # the writer, then its repair, then the two filters (asked together: either order); nobody
    # answers the finished quiz
    quiz_calls = _quiz_calls(calls)
    assert quiz_calls[:2] == [("quiz_writer", "other"), ("quiz_writer", "repair")]
    assert sorted(quiz_calls[2:]) == [("quiz_filter", "closed book"), ("quiz_filter", "other")]
    # the repair is sent the source and only the flagged question, under its number
    request = _requests(calls, "quiz_writer")[1]
    assert "[1] 민지는 시장에" in request
    assert "2. What did 민지 buy?" in request and "Correct: B" in request
    assert "Where did 민지 go first?" not in request
    # both filters see the repaired options, with the repair's names masked too
    closed, opened = _filter_requests(calls)
    for seen in (closed, opened):
        assert "hard apples" in seen and "she saw at the market" not in seen
    assert "Mina's tea" in opened and "Mina" not in closed
    assert quiz.shown[1].options == tuple(EVEN_OPTIONS)  # the reader's quiz is the repaired one

    store_chapter_quiz(tmp_path, 3, SOURCE, quiz, calls, "a commit")
    record = load_chapter_quiz(tmp_path, 3)
    assert record["option_repair"] == {"flagged": [2], "replaced": [2]}
    assert record["written_before_option_repair"][1]["options"] == LONG_ANSWER_QUIZ["options"]
    assert record["written"][1]["options"] == record["questions"][1]["options"] == EVEN_OPTIONS
    assert record["written"][1]["answer_stands_out"] is False
    assert record["filter"]["answer_stands_out_before_repair"] == 1
    assert record["filter"]["option_repairs_replaced"] == 1
    assert record["filter"]["answer_stands_out"] == 0
    assert record["names"] == ["Minji", "Mina"]
    assert (record["prompt_version"], record["code_commit"]) == (PROMPT_VERSION, "a commit")
    assert set(record["roles"]) == {"quiz_writer", "quiz_filter"}
    assert record["cost_usd"] == pytest.approx(calls.budget.spent, abs=1e-4)


def test_an_unusable_repair_keeps_the_question_and_is_not_tried_again(tmp_path):
    repaired = [{"number": 2, "options": EVEN_OPTIONS, "answer": "C"}]
    calls, quiz = _made(tmp_path, _quiz_model([QUIZ, LONG_ANSWER_QUIZ], repaired))
    assert [role for role, _ in _quiz_calls(calls)].count("quiz_writer") == 2
    assert quiz.shown[1].options == tuple(LONG_ANSWER_QUIZ["options"])
    assert quiz.option_repair.counts() == {
        "answer_stands_out_before_repair": 1,
        "option_repairs_replaced": 0,
    }
    assert quiz.filtered.counts()["answer_stands_out_kept"] == 1


def test_a_repair_reply_cut_off_at_the_output_limit_keeps_the_quiz_as_written():
    from leveler.rewrite.questions import repair_option_lengths
    from leveler.rewrite.roles import ReplyCutOff

    class CutOff:
        def json(self, *arguments):
            raise ReplyCutOff("stopped at the output limit")

    quiz = [Question.from_json({**LONG_ANSWER_QUIZ, "paragraphs": [1]})]
    repair = repair_option_lengths(CutOff(), "ch00-quiz", SOURCE, quiz)
    assert repair.questions == quiz and repair.flagged == [1] and repair.replaced == []


def test_no_repair_call_is_made_when_no_question_is_flagged(tmp_path):
    calls, quiz = _made(tmp_path, _quiz_model([QUIZ]))
    quiz_calls = _quiz_calls(calls)
    assert quiz_calls[0] == ("quiz_writer", "other")
    assert sorted(quiz_calls[1:]) == [("quiz_filter", "closed book"), ("quiz_filter", "other")]
    assert quiz.option_repair.flagged == [] and quiz.option_repair.replaced == []


HAIKU = DEFAULT_ROLES["quiz_writer"].model
WAIT_SECONDS = 5  # a failing test fails on an assertion after this long, it does not hang


def test_the_closed_book_and_open_book_answers_are_asked_at_the_same_time(tmp_path):
    closed_started, open_started = threading.Event(), threading.Event()
    plain = _quiz_model([QUIZ])

    def held(system, messages):
        if system == ANSWER_BLIND_SYSTEM:
            closed_started.set()
            assert open_started.wait(WAIT_SECONDS), "the open-book call was not made meanwhile"
        elif "<passage>" in content_text(messages[-1]["content"]):
            open_started.set()
            assert closed_started.wait(WAIT_SECONDS), "the closed-book call was not made meanwhile"
        return plain(system, messages)

    assert len(_made(tmp_path, held)[1].shown) == 1


@pytest.mark.parametrize(("closed", "opened"), [("B", "B"), ("A", "A")])
def test_a_chapter_of_which_no_question_is_kept_has_an_empty_quiz_that_is_made(
    tmp_path, closed, opened
):
    """Answered right without the text, or wrong with it: nothing is left to ask, and the chapter
    counts as done, so it is not paid for again."""
    calls, quiz = _made(tmp_path, _quiz_model([QUIZ], closed=closed, opened=opened))
    assert quiz.shown == []
    store_chapter_quiz(tmp_path, 3, SOURCE, quiz, calls, "a commit")
    assert load_chapter_quiz(tmp_path, 3)["questions"] == []
    assert has_chapter_quiz(tmp_path, 3, SOURCE)
    assert not has_chapter_quiz(tmp_path, 3, SOURCE[:1])  # another text of the chapter
    assert not has_chapter_quiz(tmp_path, 2, SOURCE)


def test_no_call_is_sent_that_could_pass_the_ceiling_and_nothing_is_stored(tmp_path):
    """The next call is taken to cost as much as the dearest so far."""
    asked = []
    usage = {"input_tokens": 10_000, "output_tokens": 40_000}  # $0.021

    def model(system, messages):
        asked.append(system)
        return Completion(_quiz_model([QUIZ])(system, messages), HAIKU, "end_turn", usage)

    calls = Calls(
        DEFAULT_ROLES, tmp_path, SpendCeiling(0.03),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=model),
    )  # fmt: skip
    with pytest.raises(CostCeilingReached):
        make_chapter_quiz(calls, 3, SOURCE, ())
    assert len(asked) == 1 and calls.budget.spent == pytest.approx(0.021)  # the writer alone
    assert load_chapter_quiz(tmp_path, 3) is None


def _question(name: str, *paragraphs: int) -> Question:
    return Question(name, tuple("vwxyz"), "A", paragraphs)


def test_the_questions_shown_are_spread_over_the_chapter_in_reading_order():
    paragraphs = ["말 말"] * 100
    # 30 questions on the first 30 paragraphs and five later ones, written in another order
    early = [_question(f"q{n}", n) for n in range(1, 31)]
    late = [_question(f"q{n}", n) for n in (40, 55, 70, 85, 100)]
    shown = spread_over_chapter([*late, *reversed(early)], paragraphs)
    places = [question.paragraphs[0] for question in shown]
    assert len(shown) == QUIZ_SHOWN and places == sorted(places)
    assert places[-5:] == [40, 55, 70, 85, 100]  # not the first ten
    gaps = [after - before for before, after in zip(places, places[1:], strict=False)]
    assert places[0] == 1 and min(gaps) >= 4


def test_a_questions_place_is_counted_in_eojeol_from_its_first_paragraph():
    paragraphs = ["말 " * 50, "말", "말", "말 " * 50, "말"]  # starts: 0, 50, 51, 52, 102
    questions = [_question("end", 5), _question("b", 3, 2), _question("c", 4), _question("a", 1)]
    shown = spread_over_chapter(questions, paragraphs, count=3)
    assert [question.question for question in shown] == ["a", "c", "end"]  # b is as near
    nowhere = [_question("none"), _question("outside", 9), _question("a", 1)]
    assert [q.question for q in spread_over_chapter(nowhere, paragraphs)] == ["a"]
    assert spread_over_chapter([], paragraphs) == []


def test_fewer_questions_than_shown_are_all_shown():
    questions = [_question("b", 2), _question("a", 1)]
    assert [q.question for q in spread_over_chapter(questions, SOURCE)] == ["a", "b"]


def test_the_label_of_a_quiz_names_its_chapter():
    assert quiz_label(3) == "ch03-quiz" and chapter_of_label("ch103-quiz") == 103
    with pytest.raises(ValueError, match="not the label of a chapter quiz"):
        chapter_of_label("ch03-s01-x")


def test_a_question_that_cannot_be_asked_is_not_shown_and_numbers_beyond_the_chapter_go():
    four_options = Question("four", tuple("vwxy"), "A", (1,))
    no_text = Question(" ", tuple("vwxyz"), "A", (1,))
    good = _question("good", 1, 9)
    (shown,) = spread_over_chapter([four_options, no_text, good], ["말"])
    assert (shown.question, shown.paragraphs) == ("good", (1,))


@pytest.mark.parametrize(("options", "answer"), [(list("vwxy"), "B"), (list("vwxy"), "E")])
def test_a_kept_question_that_cannot_be_asked_is_counted_in_the_stored_quiz(
    tmp_path, options, answer
):
    good = {**QUIZ, "paragraphs": [1]}
    faulty = {**QUIZ, "options": options, "answer": answer, "paragraphs": [1]}
    questions = [
        Question(q["question"], tuple(q["options"]), q["answer"], tuple(q["paragraphs"]))
        for q in (good, faulty)
    ]
    filtered = FilteredQuiz([QuizFilter(q, "A", q.answer) for q in questions], {})
    shown = spread_over_chapter(filtered.kept, SOURCE)
    repair = OptionRepair(questions, questions, [], [], [])
    store_chapter_quiz(
        tmp_path, 3, SOURCE, ChapterQuiz(shown, filtered, repair, [], 0.0),
        SimpleNamespace(roles=DEFAULT_ROLES), "a commit",
    )  # fmt: skip
    record = load_chapter_quiz(tmp_path, 3)
    assert len(record["questions"]) == 1
    assert (record["filter"]["kept"], record["filter"]["kept_not_askable"]) == (2, 1)


@pytest.mark.parametrize(
    ("change", "fault"),
    [
        ({"answer": "F"}, "question 1: its answer"),
        ({"answer": ""}, "question 1: its answer"),
        ({"answer": "AB"}, "question 1: its answer"),
        ({"options": list("vwxy")}, "question 1: it has not the options A to E"),
        ({"options": "vwxyz"}, "question 1: it has not the options A to E"),
        ({"options": ["v", "w", "", "y", "z"]}, "question 1: an option has no text"),
        ({"question": "  "}, "question 1: it has no text"),
        ({"question": None}, "question 1: it has no text"),
        ({"paragraphs": [0]}, "question 1: it names a paragraph outside"),
        ({"paragraphs": [3]}, "question 1: it names a paragraph outside"),
        ({"paragraphs": ["1"]}, "question 1: it names a paragraph outside"),
        ({"paragraphs": []}, "question 1: it names no paragraph"),
        ({"note": "x"}, "question 1: its fields"),
    ],
)
def test_a_stored_quiz_that_cannot_be_asked_is_refused_by_name(tmp_path, change, fault):
    source = tmp_path / "book.md"
    source.write_text("# 장\n\n하나.\n\n둘.\n", encoding="utf-8")
    store_quiz(source, 0)
    path = chapter_quiz_path(tmp_path, 0)
    record = load_chapter_quiz(tmp_path, 0)
    assert record["paragraphs"] == 2
    record["questions"][0].update(change)
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ChapterQuizFileError, match="ch00.json is malformed") as refused:
        load_chapter_quiz(tmp_path, 0)
    assert fault in str(refused.value)
