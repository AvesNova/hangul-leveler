"""The rewrite loop for one section and a run, with a scripted fake model."""

import json
from types import SimpleNamespace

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
    QUIZ_SYSTEM,
)
from leveler.rewrite.providers import FakeProvider, content_text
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
    if "<passage>" in text:  # checker, open-book filter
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
        "number": 1,
        "count": 1,
        "source": ["가", "나", "다"],
        "scene_breaks": [2],
        "paragraphs": ["하나", "둘", "셋"],
    }
    book = write_book(tmp_path, "story", tmp_path / "run", [record])
    assert book.read_text() == "# 0-1\n\n하나\n\n둘\n\n* * *\n\n셋\n"
    merged = {**record, "paragraphs": ["하나", "둘셋"]}
    book = write_book(tmp_path, "story", tmp_path / "run", [merged])
    assert "* * *" not in book.read_text()


def test_the_rewrite_file_carries_each_sections_level_lost_facts_and_chapter_end(tmp_path):
    record = {
        "id": "s",
        "title": "0-1",
        "level": "above level",
        "lost_facts": 2,
        "number": 1,
        "count": 2,
        "paragraphs": ["하나"],
    }
    last = {**record, "id": "t", "number": 2}
    book = write_book(tmp_path, "story", tmp_path / "run", [record, last])
    sections = json.loads((book.parent / "rewrite.json").read_text())["sections"]
    assert sections == [
        {
            "id": "s",
            "title": "0-1",
            "level": "above level",
            "lost_facts": 2,
            "ends_chapter": False,
        },
        {"id": "t", "title": "0-1", "level": "above level", "lost_facts": 2, "ends_chapter": True},
    ]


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


def test_a_record_with_a_quiz_of_its_own_is_still_read(tmp_path):
    """Records written before the quizzes went to the chapters stay on disk as they are: a run
    resumes past them and the book is published from them, without their quiz."""
    sections = [Section(0, "장", 1, 2, SOURCE), Section(0, "장", 2, 2, ("민지는 잤다",))]
    old_record = {
        "id": sections[0].id, "title": "0-1", "number": 1, "count": 2, "level": "at level",
        "lost_facts": 0, "source": list(SOURCE), "quiz_names": ["Minji"],
        "quiz": [{**QUIZ, "paragraphs": [1]}], "quiz_model_answers": ["B"],
        "paragraphs": ["민지는 시장에 갔다"],
    }  # fmt: skip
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
    assert not [key for key in records[1] if key.startswith("quiz")]
    made = json.loads((books / "story-rewrite" / "rewrite.json").read_text())["sections"]
    assert [section["ends_chapter"] for section in made] == [False, True]
    assert not any("quiz" in section for section in made)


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
