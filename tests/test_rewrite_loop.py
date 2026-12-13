"""The rewrite loop for one section and a run, with a scripted fake model."""

import json
from types import SimpleNamespace

from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.books.rewritten import rewrite_source
from leveler.rewrite.attempt import apply_changes, paragraphs_of
from leveler.rewrite.difficulty import Band, Budget, SectionScorer, WindowCap
from leveler.rewrite.loop import Context, rewrite_section
from leveler.rewrite.prompts import (
    ANSWER_BLIND_SYSTEM,
    DRAFT_FORMAT,
    EDITOR_SYSTEM,
    FACTS_SYSTEM,
    QUIZ_SYSTEM,
)
from leveler.rewrite.providers import FakeProvider, content_text
from leveler.rewrite.roles import Calls, roles_with
from leveler.rewrite.run import continue_run, rewrite_sections, write_book
from leveler.rewrite.sections import Section
from leveler.text import tags

SOURCE = ("민지는 시장에 갔다 그리고 어려운 사과를 샀다", "민지는 집에 돌아왔다")
DRAFT = "민지는 시장에 갔다 그리고 어려운 과일을 샀다\n\n민지는 집에 돌아왔다"
FACT = {"question": "Did 민지 buy apples?", "kind": "yes_no", "options": [], "answer": "yes"}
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
            lemma=word, unit=SimpleNamespace(morphs=(SimpleNamespace(end=start + len(word)),))
        )
        return SimpleNamespace(start=start, kind=tags.KIND_CONTENT, resolved=resolved)

    def analyse(paragraphs):
        return [[unit(p, w) for w in dict.fromkeys(p.split())] for p in paragraphs]

    return SectionScorer(
        analyse, lambda units: [0.1 if u.lemma == "어려운" else 1.0 for u in units]
    )


def _model(system: str, messages: list[dict], edit: dict[int, str] | None = None) -> str:
    text = content_text(messages[-1]["content"])
    if system.startswith(EDITOR_SYSTEM[:40]):
        changes = [{"paragraph": n, "text": t} for n, t in (edit or {}).items()]
        return json.dumps({"changes": changes, "note": "smoother"})
    if system.startswith(FACTS_SYSTEM[:40]):
        return json.dumps({"facts": [{**FACT, "paragraphs": [1]}]})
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
    assert text.endswith(DRAFT_FORMAT)
    changes = [{"paragraph": n, "text": t} for n, t in enumerate(paragraphs_of(DRAFT), 1)]
    return json.dumps({"changes": changes, "note": "draft"})


def _calls(tmp_path, model=_model) -> Calls:
    return Calls(
        roles_with({}),
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=model),
    )


BAND = Band(0.0, 10.0, (WindowCap(50, 2.5), WindowCap(4, 0.5)))
BUDGET = Budget(target=BAND, accept=BAND, rewriter_aim=1.0)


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


def test_section_draft_fails_then_repair_is_accepted(tmp_path):
    section = Section(0, "장", 1, 1, SOURCE)
    calls = _calls(tmp_path)
    result = rewrite_section(calls, _scorer(), BUDGET, section, Context("책", ("민지",)), rounds=3)
    draft, repair = result.attempts
    assert not draft.accepted and draft.failed_facts == 1
    assert [p.kind for p in draft.problems] == ["dense"]
    assert repair.accepted and repair.kind == "repair" and repair.note == "어려운 removed"
    assert result.accepted and result.edit.outcome == "unchanged"
    assert result.chosen == 1 and result.final.paragraphs == [
        "민지는 시장에 갔다 그리고 사과를 샀다",
        "민지는 집에 돌아왔다",
    ]
    assert [g.correct for g in result.quiz_answers] == [True]
    records = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    roles = [r["role"] for r in records]
    assert roles == [
        "fact_writer",
        "checker",
        "quiz_writer",
        "quiz_filter",
        "quiz_filter",
        "rewriter",
        "checker",
        "rewriter",
        "checker",
        "editor",
        "answerer",
    ]
    draft_call, repair_call = (r for r in records if r["role"] == "rewriter")
    assert "<names>\n민지\n</names>" in draft_call["messages"][0]["content"][0]["text"]


def _rewriter_requests(calls):
    """(system, messages, params) of every rewriter call, in order."""
    provider = calls.providers["rewriter"]
    return [(*call, params) for call, params in zip(provider.calls, provider.params, strict=True)]


def test_a_repair_shares_the_drafts_cached_prefix_through_the_section_source(tmp_path):
    calls = _calls(tmp_path)
    section = Section(0, "장", 1, 1, SOURCE)
    rewrite_section(calls, _scorer(), BUDGET, section, Context("책", ("민지",)), rounds=3)
    (draft_system, draft, draft_params), (repair_system, repair, repair_params) = (
        _rewriter_requests(calls)
    )
    # Same system prompt, same reply schema (it is part of the prefix), same cache lifetime ...
    assert draft_system == repair_system
    assert draft_params == repair_params and draft_params["system_cache_ttl"] == "1h"
    # ... and the same blocks, byte for byte, up to the end of the section's source.
    book, source = draft[0]["content"][:2]
    assert repair[0]["content"][:2] == [book, source]
    assert book["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert source["cache_control"] == {"type": "ephemeral"}
    assert "<source_section>" in source["text"] and "<source_section>" not in book["text"]
    assert "cache_control" not in draft[0]["content"][2]
    assert draft[0]["content"][2] != repair[0]["content"][2]


def test_two_sections_of_a_chapter_share_the_cached_book_prefix(tmp_path):
    sections = [Section(0, "장", 1, 2, SOURCE), Section(0, "장", 2, 2, ("민지는 잤다",))]
    calls = _calls(tmp_path)
    rewrite_sections(
        sections, _scorer(), calls, BUDGET, "책", lambda chapter: ("민지",), 3, None,
        lambda records: None, lambda message: None,
    )  # fmt: skip
    requests = _rewriter_requests(calls)
    first = requests[0]
    second = next(r for r in requests if "section 2 of 2" in r[1][0]["content"][1]["text"])
    assert first[0] == second[0] and first[2] == second[2]
    assert first[1][0]["content"][0] == second[1][0]["content"][0]  # byte-identical book block
    assert first[1][0]["content"][1] != second[1][0]["content"][1]  # each its own section


def _edited(tmp_path, edit: dict[int, str]):
    section = Section(0, "장", 1, 1, SOURCE)
    model = lambda system, messages: _model(system, messages, edit=edit)  # noqa: E731
    calls = _calls(tmp_path, model)
    return rewrite_section(calls, _scorer(), BUDGET, section, Context("책", ()), rounds=3)


def test_an_edit_that_passes_is_kept_whole(tmp_path):
    smoother = _edited(tmp_path, {2: "민지는 곧 집에 돌아왔다"})
    assert [a.kind for a in smoother.attempts] == ["draft", "repair", "edit"]
    assert smoother.chosen == 2 and smoother.final.paragraphs[1] == "민지는 곧 집에 돌아왔다"
    assert smoother.final.note == "smoother" and smoother.edit.outcome == "whole"
    assert smoother.edit.to_json()["paragraphs"] == [{"paragraph": 2, "kept": True, "reasons": []}]


def test_only_the_paragraph_that_breaks_a_cap_is_put_back(tmp_path):
    # paragraph 1 reads better; paragraph 2 brings a hard word back and breaks the 4-eojeol cap
    result = _edited(
        tmp_path,
        {1: "민지는 아침에 시장에 갔다 그리고 사과를 샀다", 2: "민지는 어려운 집에 돌아왔다"},
    )
    assert [a.kind for a in result.attempts] == ["draft", "repair", "edit", "edit_mixed"]
    assert result.edit.outcome == "mixed" and result.final.kind == "edit_mixed"
    assert result.final.paragraphs == [
        "민지는 아침에 시장에 갔다 그리고 사과를 샀다",
        "민지는 집에 돌아왔다",
    ]
    kept, reverted = result.edit.paragraphs
    assert kept.kept and not kept.reasons
    assert not reverted.kept and "expected taps within 4 eojeol" in reverted.reasons[0]


def test_a_paragraph_that_loses_a_fact_is_put_back(tmp_path):
    result = _edited(
        tmp_path, {1: "민지는 시장에 갔다 그리고 과일을 샀다", 2: "민지는 곧 집에 돌아왔다"}
    )
    assert result.edit.outcome == "mixed"
    assert result.final.paragraphs == [
        "민지는 시장에 갔다 그리고 사과를 샀다",
        "민지는 곧 집에 돌아왔다",
    ]
    assert result.edit.paragraphs[0].reasons == ("lost fact: Did 민지 buy apples?",)


def test_an_edit_whose_only_change_fails_is_reverted(tmp_path):
    harder = _edited(tmp_path, {2: "민지는 어려운 집에 돌아왔다"})
    assert harder.attempts[2].problems and harder.chosen == 1
    assert harder.edit.outcome == "reverted" and not harder.edit.paragraphs[0].kept


def test_the_closed_book_filter_sees_names_masked_and_drops_are_counted(tmp_path):
    calls = _calls(tmp_path)
    section = Section(0, "장", 1, 1, SOURCE)
    result = rewrite_section(calls, _scorer(), BUDGET, section, Context("책", ("민지",)))
    closed, opened = (
        content_text(messages[0]["content"])
        for system, messages in calls.providers["quiz_filter"].calls
    )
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
            BUDGET,
            "책",
            lambda chapter: (),
            3,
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
    calls = [json.loads(line) for line in (run_dir / "calls.jsonl").read_text().splitlines()]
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
        "accepted": True,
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
