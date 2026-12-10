"""The rewrite loop for one section and a run, with a scripted fake model."""

import json
from types import SimpleNamespace

from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.books.rewritten import rewrite_source
from leveler.rewrite.difficulty import Band, Budget, SectionScorer, WindowCap
from leveler.rewrite.loop import Context, apply_changes, paragraphs_of, rewrite_section
from leveler.rewrite.prompts import (
    ANSWER_BLIND_SYSTEM,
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
QUIZ = {"question": "Where did 민지 go first?", "options": list("vwxyz"), "answer": "B"}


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


def _model(system: str, messages: list[dict], edit: str | None = None) -> str:
    text = content_text(messages[-1]["content"])
    if system.startswith(EDITOR_SYSTEM[:40]):
        changes = [{"paragraph": 2, "text": edit}] if edit else []
        return json.dumps({"changes": changes, "note": "smoother"})
    if system.startswith(FACTS_SYSTEM[:40]):
        return json.dumps({"facts": [{**FACT, "paragraphs": [1]}]})
    if system.startswith(QUIZ_SYSTEM[:40]):
        return json.dumps({"questions": [{**QUIZ, "paragraphs": [1]}]})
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
    return DRAFT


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
    assert result.accepted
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
    # the rewriter's context (source, names) is the same cached block in draft and repair
    draft_call, repair_call = (r for r in records if r["role"] == "rewriter")
    assert draft_call["messages"][0]["content"][0] == repair_call["messages"][0]["content"][0]
    assert "<names>\n민지\n</names>" in draft_call["messages"][0]["content"][0]["text"]


def test_the_edit_is_kept_only_if_no_worse(tmp_path):
    section = Section(0, "장", 1, 1, SOURCE)

    def edited(text, directory):
        model = lambda system, messages: _model(system, messages, edit=text)  # noqa: E731
        calls = _calls(directory, model)
        return rewrite_section(calls, _scorer(), BUDGET, section, Context("책", ()), rounds=3)

    smoother = edited("민지는 곧 집에 돌아왔다", tmp_path / "smooth")
    assert [a.kind for a in smoother.attempts] == ["draft", "repair", "edit"]
    assert smoother.chosen == 2 and smoother.final.paragraphs[1] == "민지는 곧 집에 돌아왔다"
    assert smoother.final.note == "smoother"

    # the edit brings a hard word back: denser than the cap, so the repair stays final
    harder = edited("민지는 어려운 집에 돌아왔다", tmp_path / "hard")
    assert harder.attempts[2].problems and harder.chosen == 1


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
            lambda text: (),
            3,
            limit,
            publish,
            lambda m: None,
        )

    assert len(run(limit=1)) == 1
    records = run(limit=None)
    assert [r["number"] for r in records] == [1, 2]
    book = books / "story-rewrite" / "book.md"
    assert book.read_text().startswith("# 장 (1/2)\n\n민지는 시장에 갔다 그리고 사과를 샀다")
    assert rewrite_source(book) == books / "story" / "book.md"
    # the second section was told the first one's final rewrite
    calls = [json.loads(line) for line in (run_dir / "calls.jsonl").read_text().splitlines()]
    second_draft = [c for c in calls if c["role"] == "rewriter" and c["section"] == sections[1].id][
        0
    ]
    assert (
        "사과를 샀다\n\n민지는 집에 돌아왔다\n</previous_section_rewritten>"
        in second_draft["messages"][0]["content"][0]["text"]
    )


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
