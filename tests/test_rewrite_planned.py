"""The plan arm of the rewrite loop, with a made-up learner model and a scripted fake model."""

import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from call_logs import logged_calls
from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.rewrite.difficulty import AT_LEVEL, NOT_READ, Band, Budget, SectionScorer
from leveler.rewrite.level import reader_level
from leveler.rewrite.loop import Context, rewrite_section
from leveler.rewrite.paid import reusing_paid_work
from leveler.rewrite.plan import BookWords, PlanSettings, plan_sections
from leveler.rewrite.planned import (
    PlanArm,
    PlanCheck,
    fix_report,
    paragraphs_that_lost_quotes,
    plan_system,
)
from leveler.rewrite.prompts import (
    ANSWER_BLIND_SYSTEM,
    EASE_TASK,
    FACTS_AUDIT_SYSTEM,
    FACTS_SYSTEM,
    FIX_TASK,
    NATURAL_SYSTEM,
    PLAN_REWRITER_SYSTEM,
    QUIZ_SYSTEM,
)
from leveler.rewrite.providers import (
    PERMANENT,
    Completion,
    FakeProvider,
    ProviderError,
    content_text,
)
from leveler.rewrite.roles import DEFAULT_ROLES, Calls
from leveler.rewrite.run import rewrite_sections
from leveler.rewrite.sections import Chapter, Section
from leveler.rewrite.style import pronoun_counts, pronoun_rate
from leveler.text import tags
from test_rewrite_loop import MADE_BY

QUOTES = '\u201c\u201d"'

# Tap chance per word at repeat count 0; every repeat ahead of the present halves it.
TAP = {"쉬운": 0.02, "자주": 0.6, "드문": 0.6, "낯선": 0.6}
SOURCE = "쉬운 자주 드문 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
LATER = " ".join(["자주 쉬운 쉬운 쉬운 쉬운"] * 4)
# the draft drops the keep word and brings in two uses of an unknown word: over the budget
DRAFT = "쉬운 쉬운 낯선 쉬운 낯선 드문 쉬운 쉬운 쉬운 쉬운"
EASED = "쉬운 자주 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
# a target of 10 expected taps per 100 eojeol: one tap for a section of ten eojeol
BUDGET = Budget(target=Band(10.0, 10.0, ()), accept=Band(0.0, 10.0, ()), rewriter_aim=1.0)


def _settings(**changes) -> PlanSettings:
    """Plan settings for the tests' books of a few dozen eojeol, where every word passes the
    default book-word rate (uses per 10,000 eojeol): no book words unless a test asks."""
    return PlanSettings(**{"book_word_rate": float("inf"), **changes})


def _scorer() -> SectionScorer:
    """Every eojeol is one content unit whose lemma is the eojeol itself."""

    def analyse(paragraphs):
        analysed = []
        for paragraph in paragraphs:
            units, start = [], 0
            for word in paragraph.split():
                start = paragraph.index(word, start)
                morph = SimpleNamespace(end=start + len(word))
                resolved = SimpleNamespace(
                    lemma=word.strip(QUOTES),
                    word=word,
                    rank=100,
                    unit=SimpleNamespace(morphs=(morph,)),
                )
                units.append(
                    SimpleNamespace(start=start, kind=tags.KIND_CONTENT, resolved=resolved)
                )
                start += len(word)
            analysed.append(units)
        return analysed

    def forecast_reading(before, units):
        seen: dict[str, int] = {}
        for placed in before:
            seen[placed.unit.lemma] = seen.get(placed.unit.lemma, 0) + 1
        no_tap = []
        for placed in units:
            lemma = placed.unit.lemma
            no_tap.append(1 - TAP[lemma] / 2 ** seen.get(lemma, 0))
            seen[lemma] = seen.get(lemma, 0) + 1
        return no_tap

    return SectionScorer("book", analyse, forecast_reading, lambda section: NOT_READ)


EASY_FACT = {
    "question": "Is it easy?",
    "kind": "yes_no",
    "options": [],
    "answer": "yes",
    "importance": "story",
}


def _model(system: str, messages: list[dict]) -> str:
    text = content_text(messages[-1]["content"])
    if system.startswith(FACTS_SYSTEM[:40]):
        return json.dumps({"facts": [{**EASY_FACT, "paragraphs": [1]}]})
    if system == FACTS_AUDIT_SYSTEM:
        verdicts = [
            {"fact": number, "verdict": "ok", "why": ""}
            for number in range(1, text.count("marked answer:") + 1)
        ]
        return json.dumps({"verdicts": verdicts})
    if system.startswith(QUIZ_SYSTEM[:40]):
        return json.dumps({"questions": [], "names": []})
    if system == ANSWER_BLIND_SYSTEM:
        return json.dumps({"answers": []})
    if "<passage>" in text:
        return json.dumps({"answers": [{"number": 1, "answer": "yes"}]})
    if "<your_rewrite>" in text:
        change = {"paragraph": 1, "text": EASED}
        return json.dumps({"changes": [change], "kept_words": [], "note": "eased"})
    change = {"paragraph": 1, "text": DRAFT}
    return json.dumps({"changes": [change], "kept_words": [], "note": "draft"})


def _rewrite(
    tmp_path, model=_model, passes=("draft", "ease"), brief=(), source=SOURCE, spent=None, **arm
):
    """The section rewritten; `spent`, a list, is given what the calls cost."""
    scorer = _scorer()
    section = Section(0, "장", 1, 1, (source,))
    chapters = [Chapter("장", [source], ()), Chapter("다음", [LATER], ())]
    (plan,) = plan_sections(
        scorer,
        BookWords(scorer, chapters),
        [section],
        {},
        BUDGET,
        _settings(introduction_share=1.0),
    )
    calls = Calls(
        DEFAULT_ROLES,
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=model),
    )
    planned = PlanArm(plan, "the reader", passes, brief, **arm)
    try:
        result = rewrite_section(calls, scorer, BUDGET, section, Context("책", ()), planned, ())
    finally:
        if spent is not None:
            spent.append(calls.budget.spent)
    records = logged_calls(tmp_path)
    return result, [record for record in records if record["role"] == "rewriter"]


def test_the_rewriter_gets_the_plan_and_no_tap_chances(tmp_path):
    _, (draft, _) = _rewrite(tmp_path)
    system = (tmp_path / "prompts" / f"{draft['system']}.txt").read_text()
    assert system.startswith(PLAN_REWRITER_SYSTEM[:40]) and "the reader" in system
    section_block = draft["messages"][0]["content"][1]["text"]
    assert "Words to keep (1): 자주" in section_block
    assert "Words the reader probably does not know (1): 드문" in section_block
    assert "%" not in section_block and "chance of a tap" not in section_block


def test_the_record_names_what_became_of_each_planned_word_and_each_attempt(tmp_path):
    result, _ = _rewrite(tmp_path)
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease"]
    assert result.final.paragraphs == [EASED]
    actions = {word["lemma"]: word["action"] for word in result.plan["words"]}
    assert actions == {"자주": "kept as told", "드문": "replaced"}
    draft_check, eased_check = result.plan["attempt_checks"]
    assert draft_check["dropped"] == ["자주"]
    assert [(word["lemma"], word["new"]) for word in draft_check["hard_words"]] == [
        ("낯선", True),
        ("드문", False),
    ]
    assert not eased_check["dropped"] and not eased_check["hard_words"]


MENDED = "자주 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"


def _one_job_model(
    eased: str = EASED, mended: str = MENDED, fact_answers=lambda text: "yes", importance="story"
):
    """A model that answers an `ease` request with `eased` and a `fix` request with `mended`
    (None: no change), and the fact check of a passage with `fact_answers(the request)`. The
    one fact it writes has `importance`."""

    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        if system.startswith(FACTS_SYSTEM[:40]):
            fact = {**EASY_FACT, "importance": importance, "paragraphs": [1]}
            return json.dumps({"facts": [fact]})
        if "<passage>" in text:
            return json.dumps({"answers": [{"number": 1, "answer": fact_answers(text)}]})
        for task, reply in ((EASE_TASK, eased), (FIX_TASK, mended)):
            if text.endswith(task):
                changes = [] if reply is None else [{"paragraph": 1, "text": reply}]
                return json.dumps({"changes": changes, "kept_words": [], "note": "one job"})
        return _model(system, messages)

    return model


def _requests(rewriter_calls: list[dict]) -> list[str]:
    return [call["messages"][0]["content"][2]["text"] for call in rewriter_calls]


def test_an_ease_is_sent_only_the_words_to_tell_without(tmp_path):
    result, calls = _rewrite(tmp_path, _one_job_model(), ("draft", "ease", "ease"))
    _, ease = _requests(calls)  # the eased text is under the target: no second ease
    words = ease.split("<words_to_tell_without>\n")[1].split("\n</words_to_tell_without>")[0]
    # the hard words outside the keep list, in reading order, each once
    assert words == "[1] 낯선, 드문"
    assert "keep list missing" not in ease and "Facts of the source" not in ease
    assert ease.endswith(EASE_TASK)
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease"]
    assert result.final.paragraphs == [EASED]


def test_no_pass_starts_once_the_section_has_cost_its_limit_and_the_text_it_has_stands(tmp_path):
    result, sent = _rewrite(tmp_path, passes=("draft", "ease", "ease"), cost_limit=0.0)
    assert [attempt.kind for attempt in result.attempts] == ["draft"] and len(sent) == 1
    assert result.final.paragraphs == [DRAFT]
    (stop,) = [choice for choice in result.plan["choices"] if choice["kind"] != "facts_asked_again"]
    assert stop["kind"] == "stopped_at_cost_limit" and stop["before_pass"] == "ease"
    assert stop["limit_usd"] == 0.0


def test_a_section_started_again_after_a_stop_decides_and_costs_as_if_never_stopped(tmp_path):
    # the replies stored by the process that stopped are replayed at their recorded cost: the
    # section's cost limit then stops the same passes, and the section costs the same
    asked = []

    def priced(system: str, messages: list[dict]) -> str | Completion:
        asked.append(system)
        if system.startswith(PLAN_REWRITER_SYSTEM[:40]):  # a rewriter's call: some cents
            usage = {"input_tokens": 10000, "output_tokens": 2000}
            return Completion(_model(system, messages), "claude-opus-5-5", "end_turn", usage)
        if stopping and "<passage>" in content_text(messages[-1]["content"]):
            raise RuntimeError("the process was stopped")  # the draft's fact check
        return _model(system, messages)

    passes, limit = ("draft", "ease"), 0.05  # the draft alone passes the limit
    stopping, spent = False, []
    whole, _ = _rewrite(tmp_path / "whole", priced, passes, spent=spent, cost_limit=limit)
    stopping = True
    with pytest.raises(RuntimeError, match="stopped"):
        _rewrite(tmp_path / "again", priced, passes, spent=spent, cost_limit=limit)
    stopping = False
    with reusing_paid_work():
        again, _ = _rewrite(tmp_path / "again", priced, passes, spent=spent, cost_limit=limit)
    assert [a.kind for a in again.attempts] == [a.kind for a in whole.attempts] == ["draft"]
    assert again.final.paragraphs == whole.final.paragraphs
    (stop,) = [c for c in again.plan["choices"] if c["kind"] == "stopped_at_cost_limit"]
    before = next(c for c in whole.plan["choices"] if c["kind"] == stop["kind"])
    # the spend seen at the stop may count the draft's fact check or not, as the check running
    # beside the pass has answered by then or not (a known limit, docs/preparation.md)
    seen, seen_before = stop.pop("spent_usd"), before.pop("spent_usd")
    assert stop == before and min(seen, seen_before) > limit
    whole_spent, _, again_spent = spent
    assert again_spent == pytest.approx(whole_spent) and whole_spent > limit


def test_an_ease_that_gained_nothing_is_followed_by_another(tmp_path):
    result, calls = _rewrite(tmp_path, _one_job_model(eased=None), ("draft", "ease", "ease"))
    assert len(calls) == 3
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease", "ease"]
    assert result.final.paragraphs == [DRAFT]


def test_an_ease_that_came_out_harder_does_not_stand_and_another_is_tried(tmp_path):
    harder = "낯선 낯선 낯선 쉬운 낯선 드문 쉬운 쉬운 쉬운 쉬운"
    replies = iter([harder, EASED])

    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        if text.endswith(EASE_TASK):
            assert f"[1] {DRAFT}" in text  # both start from the draft
            change = {"paragraph": 1, "text": next(replies)}
            return json.dumps({"changes": [change], "kept_words": [], "note": "eased"})
        return _one_job_model()(system, messages)

    result, calls = _rewrite(tmp_path, model, ("draft", "ease", "ease"))
    assert len(calls) == 3
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease", "ease"]
    assert result.chosen == 2 and result.final.paragraphs == [EASED]


def test_a_fact_wrong_once_and_right_when_asked_again_is_not_sent_for_a_fix(tmp_path):
    asked = []

    def fact_answers(text: str) -> str:
        asked.append(text)
        # the eased text's first asking is wrong, its second right (the draft's check runs
        # beside the ease, so the order of the askings is not fixed: go by the text)
        return "no" if sum(EASED in earlier for earlier in asked if EASED in text) == 1 else "yes"

    result, calls = _rewrite(
        tmp_path, _one_job_model(fact_answers=fact_answers), ("draft", "ease", "fix")
    )
    assert len(calls) == 2 and len(asked) == 4
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease"]
    assert result.plan["choices"] == [
        {
            "kind": "facts_asked_again",
            "attempt": 1,
            "facts": [
                {"question": "Is it easy?", "correct": "yes", "first": "no", "second": "yes"}
            ],
        }
    ]
    assert result.final.failed_facts == 0 and result.level == AT_LEVEL


def test_a_failed_detail_is_neither_asked_again_nor_mended_nor_changes_the_level(tmp_path):
    def fact_answers(text: str) -> str:
        return "yes" if SOURCE in text else "no"

    model = _one_job_model(fact_answers=fact_answers, importance="detail")
    result, calls = _rewrite(tmp_path, model, ("draft", "ease", "fix"))
    assert len(calls) == 2  # no fix request
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease"]
    assert not [c for c in result.plan["choices"] if c["kind"] == "facts_asked_again"]
    final = result.final
    assert final.failed_facts == 0 and final.failed_details == 1 and result.level == AT_LEVEL
    summary = final.summary(BUDGET, result.source)
    assert summary["failed_details"] == 1 and summary["fact_answers"] == ["no"]


def test_a_fact_wrong_twice_is_mended_by_a_fix_that_is_sent_only_what_is_wrong(tmp_path):
    def fact_answers(text: str) -> str:
        return "yes" if SOURCE in text or "[1] 자주" in text else "no"

    result, calls = _rewrite(
        tmp_path, _one_job_model(fact_answers=fact_answers), ("draft", "ease", "fix")
    )
    _, _, fix = _requests(calls)
    assert "Facts of the source that a reader of your rewrite got wrong" in fix
    assert "Is it easy?" in fix and "keep list missing" not in fix and "낯선" not in fix
    assert fix.endswith(FIX_TASK)
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease", "fix"]
    assert result.final.paragraphs == [MENDED] and result.level == AT_LEVEL


def test_a_hard_word_a_fix_brought_in_is_not_sent_to_the_next_ease(tmp_path):
    needs_the_word = "드문 자주 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"

    def fact_answers(text: str) -> str:
        return "yes" if SOURCE in text or "[1] 드문" in text else "no"

    model = _one_job_model(mended=needs_the_word, fact_answers=fact_answers)
    result, calls = _rewrite(tmp_path, model, ("draft", "ease", "fix", "ease"))
    # the mended text is over the target only by 드문, which the fact needs: no second ease
    assert len(calls) == 3
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease", "fix"]
    assert result.final.paragraphs == [needs_the_word] and result.final.failed_facts == 0


def test_a_fix_that_changes_nothing_leaves_the_text_and_is_recorded(tmp_path):
    def fact_answers(text: str) -> str:
        return "yes" if SOURCE in text else "no"

    result, calls = _rewrite(
        tmp_path, _one_job_model(mended=None, fact_answers=fact_answers), ("draft", "ease", "fix")
    )
    assert len(calls) == 3
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease"]
    assert result.plan["choices"][-1] == {"kind": "fix", "changed": False, "note": "one job"}
    assert result.final.failed_facts == 1 and result.level == AT_LEVEL


def test_a_fix_brings_back_a_missing_keep_word(tmp_path):
    result, calls = _rewrite(tmp_path, _one_job_model(), ("draft", "fix"))
    _, fix = _requests(calls)
    assert "Words of the keep list missing from your rewrite" in fix and "자주" in fix
    assert "Facts of the source" not in fix
    assert [attempt.kind for attempt in result.attempts] == ["draft", "fix"]
    assert result.plan["final_check"]["dropped"] == []


def test_brief_switches_add_their_part_to_the_rewriters_instructions():
    plain = plan_system("the reader", BUDGET)
    guessable = plan_system("the reader", BUDGET, ("guessable-keeps",))
    assert guessable.startswith(plain) and "<meeting_a_word_to_keep>" in guessable


def _naturalising(version: str):
    """A model whose pass for naturalness answers with `version` of the one paragraph."""

    def model(system: str, messages: list[dict]) -> str:
        if not system.startswith(NATURAL_SYSTEM[:40]):
            return _model(system, messages)
        text = content_text(messages[-1]["content"])
        assert "<source_section>" not in text and SOURCE not in text and "the reader" not in system
        return json.dumps({"paragraphs": [{"paragraph": 1, "versions": [version]}], "note": "n"})

    return model


def test_a_paragraph_written_again_for_naturalness_is_taken_when_it_costs_no_more(tmp_path):
    reordered = "자주 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
    result, _ = _rewrite(tmp_path, _naturalising(reordered), ("draft", "ease", "natural"))
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease", "natural"]
    assert result.final.paragraphs == [reordered]


def test_a_harder_paragraph_written_for_naturalness_is_not_taken(tmp_path):
    harder = "쉬운 자주 낯선 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
    result, _ = _rewrite(tmp_path, _naturalising(harder), ("draft", "ease", "natural"))
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease"]
    assert result.final.paragraphs == [EASED]
    assert result.plan["choices"][-1]["paragraphs"][0]["chosen"] == 0


def test_without_the_referee_a_harder_paragraph_is_taken_and_the_prompt_says_nothing_of_it(
    tmp_path,
):
    harder = "쉬운 자주 낯선 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
    seen = []

    def model(system: str, messages: list[dict]) -> str:
        if not system.startswith(NATURAL_SYSTEM[:40]):
            return _model(system, messages)
        seen.append((system, content_text(messages[-1]["content"])))
        return json.dumps({"paragraphs": [{"paragraph": 1, "versions": [harder]}], "note": "n"})

    result, _ = _rewrite(tmp_path, model, ("draft", "ease", "natural"), ("no-referee",))
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease", "natural"]
    assert result.final.paragraphs == [harder]
    assert result.plan["choices"] == []
    ((system, text),) = seen
    assert "keeps the old paragraph" not in system and "keeps the old paragraph" in NATURAL_SYSTEM
    assert "the reader" not in system and "<source_section>" not in text


def test_reader_level_gives_bands_and_examples():
    entries = {
        (f"낱말{rank}", "NNG"): SimpleNamespace(lemma=f"낱말{rank}", rank=rank)
        for rank in range(1, 201)
    }
    lexicon = SimpleNamespace(entries=entries)
    # the 100 most common words are known, the rest unknown
    level = reader_level(
        lexicon, lambda lemmas: [0.01 if int(lemma[2:]) <= 100 else 0.95 for lemma in lemmas]
    )
    assert "52% of the words ranked 1-1,000" in level
    known = level.split("almost surely know: ")[1].split(".\n")[0].split(", ")
    assert len(known) == 30 and all(int(word[2:]) <= 100 for word in known)


def test_the_known_list_part_alone_lists_the_known_words_in_bands():
    entries = {
        (f"낱말{rank}", "NNG"): SimpleNamespace(lemma=f"낱말{rank}", rank=rank)
        for rank in range(1, 6)
    }
    lexicon = SimpleNamespace(entries=entries)
    chance = {"낱말1": 0.02, "낱말2": 0.25, "낱말3": 0.45, "낱말4": 0.65, "낱말5": 0.95}
    level = reader_level(
        lexicon,
        lambda lemmas: [chance[lemma] for lemma in lemmas],
        parts=("known-list",),
    )
    assert "Known with a chance of 95% to 100% (1 words): 낱말1" in level
    assert "Known with a chance of 70% to 80% (1 words): 낱말2" in level
    assert "almost surely know" not in level  # the part named `level` was not asked for
    assert "낱말3" not in level and "낱말5" not in level  # known with a chance under 70%


def test_pronouns_are_counted_with_a_particle():
    paragraphs = [
        "그는 그 사람을 봤다. 그녀의 눈이 차가웠다.",
        "빈은 고개를 들었다. 그렇게 말했다.",
    ]
    assert pronoun_counts(paragraphs) == [2, 0]  # not the determiner 그, not 그렇게
    assert pronoun_rate(paragraphs) == 100 * 2 / 12  # per 100 eojeol


def test_the_check_and_acceptance_score_a_later_section_after_the_earlier_ones_as_written(
    tmp_path,
):
    scorer = _scorer()
    sections = [Section(0, "장", 1, 2, (SOURCE,)), Section(0, "장", 2, 2, (SOURCE,))]
    chapters = [Chapter("장", [SOURCE, SOURCE], ()), Chapter("다음", [LATER], ())]
    # at level up to 5 expected taps per 100 eojeol: the eased text alone is over it
    budget = Budget(target=Band(10.0, 10.0, ()), accept=Band(0.0, 5.0, ()), rewriter_aim=1.0)
    plans = plan_sections(
        scorer,
        BookWords(scorer, chapters),
        sections,
        {},
        budget,
        _settings(introduction_share=1.0),
    )
    calls = Calls(
        DEFAULT_ROLES,
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=_model),
    )
    arms = {plan.section.id: PlanArm(plan, "the reader", ("draft", "ease")) for plan in plans}
    first, second = rewrite_sections(
        sections, scorer, calls, replace(MADE_BY, budget=budget), "책", lambda chapter: (), arms,
        None, lambda records: None, lambda message: None,
    )  # fmt: skip
    assert second["paragraphs"] == [EASED]
    units_before = scorer.units_before([(sections[0].id, first["paragraphs"])])
    assert first["plan"]["units_before"] == 0
    assert second["plan"]["units_before"] == len(units_before)
    # the plan's check and the attempt's own difficulty: one number for each attempt
    checks = second["plan"]["attempt_checks"]
    assert [check["rate"] for check in checks] == [a["rate"] for a in second["attempts"]]
    # the first section's 자주 is in the text before it: its repeat costs half
    after_first = scorer.difficulty([EASED], units_before)
    assert second["plan"]["final_check"]["rate"] == round(after_first.rate, 3)
    assert after_first.rate < 5.0 < scorer.difficulty([EASED], ()).rate
    assert (
        second["level"] == AT_LEVEL
        and second["lost_facts"] == 0
        and second["attempts"][second["chosen"]]["problems"] == []
    )


def test_an_ease_lists_the_words_of_a_hard_stretch_and_not_of_a_small_place():
    from types import SimpleNamespace

    import numpy as np

    from leveler.rewrite.difficulty import Difficulty, WordTap
    from leveler.rewrite.planned import ease_points

    # 300 eojeol at 2.4 expected taps per 100 (under the target): two hard words side by side
    # (1.8 in 8 eojeol, over 1.6) and six within 50 eojeol (5.4, over 4.5)
    places = [0, 1, 100, 108, 116, 124, 132, 140]
    taps = np.zeros(300)
    taps[places] = 0.9
    words = [WordTap(0, place, f"낱말{place}", f"낱말{place}", 0.9) for place in places]
    check = SimpleNamespace(
        difficulty=Difficulty(["글"], [0], taps, words), hard=words, keep=frozenset()
    )
    assert [word.eojeol for word in ease_points(check, Budget())[0]] == places[2:]


# --- the fact check of an attempt runs while the next pass works --------------------------------

WAIT_SECONDS = 5  # a failing test fails on an assertion after this long, it does not hang


def _summaries(result) -> list[dict]:
    return [attempt.summary(BUDGET, result.source) for attempt in result.attempts]


def _checker_held(model, held_text: str, until: threading.Event, message: str):
    """`model`, except that the checker's reply about a passage holding `held_text` waits until
    `until` is set (an assertion, not a hang, when it never is)."""

    def held(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        if "<passage>" in text and held_text in text:
            assert until.wait(WAIT_SECONDS), message
        return model(system, messages)

    return held


def test_an_ease_is_written_while_the_previous_attempts_check_is_still_out(tmp_path):
    """The draft's check is held until the ease's rewriter call has started: written one after
    the other, the check would time out."""
    ease_started = threading.Event()
    base = _one_job_model()

    def model(system: str, messages: list[dict]) -> str:
        if content_text(messages[-1]["content"]).endswith(EASE_TASK):
            ease_started.set()
        return base(system, messages)

    held = _checker_held(model, DRAFT, ease_started, "the ease was not started meanwhile")
    result, calls = _rewrite(tmp_path, held, ("draft", "ease"))
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease"]
    assert len(calls) == 2 and result.final.paragraphs == [EASED]


def test_the_records_are_those_of_the_serial_order_whichever_check_answers_first(tmp_path):
    """Passes draft, ease, fix with a fact wrong until mended: the draft's check answers only
    after the ease's check, the opposite of the order they were asked in."""
    answers = lambda text: "yes" if SOURCE in text or "[1] 자주" in text else "no"  # noqa: E731
    serial, serial_calls = _rewrite(
        tmp_path / "serial",
        _one_job_model(fact_answers=answers),
        ("draft", "ease", "fix"),
    )
    eased_checked = threading.Event()
    base = _one_job_model(fact_answers=answers)

    def model(system: str, messages: list[dict]) -> str:
        reply = base(system, messages)
        text = content_text(messages[-1]["content"])
        if "<passage>" in text and EASED in text:
            eased_checked.set()
        return reply

    held = _checker_held(model, DRAFT, eased_checked, "the ease's check did not come first")
    overlapped, overlapped_calls = _rewrite(tmp_path / "overlapped", held, ("draft", "ease", "fix"))
    assert _summaries(overlapped) == _summaries(serial)
    assert overlapped.plan == serial.plan and overlapped.level == serial.level
    assert [c["messages"] for c in overlapped_calls] == [c["messages"] for c in serial_calls]
    assert overlapped.final.failed_facts == serial.final.failed_facts == 0
    assert [g.answered for g in overlapped.attempts[0].facts] == ["no"]


def test_a_failed_check_raises_when_its_result_is_read_at_the_latest_before_retell_returns(
    tmp_path,
):
    asked_rewriter = []
    base = _one_job_model()

    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        if text.endswith(EASE_TASK):
            asked_rewriter.append(text)
        if "<passage>" in text and DRAFT in text:
            raise ProviderError("the checker refused", PERMANENT)
        return base(system, messages)

    with pytest.raises(ProviderError, match="refused"):
        _rewrite(tmp_path, model, ("draft", "ease"))
    assert len(asked_rewriter) == 1  # the ease ran meanwhile: the error came at the end


def test_a_fix_reads_a_failed_check_and_raises_it_there(tmp_path):
    base = _one_job_model()

    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        if "<passage>" in text and EASED in text:
            raise ProviderError("the checker refused", PERMANENT)
        return base(system, messages)

    with pytest.raises(ProviderError, match="refused"):
        _rewrite(tmp_path, model, ("draft", "ease", "fix"))


def test_no_check_outlives_a_section_whose_pass_failed(tmp_path):
    checked = threading.Event()
    base = _one_job_model()

    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        if text.endswith(EASE_TASK):
            raise ValueError("the rewriter broke")
        if "<passage>" in text and DRAFT in text:
            threading.Event().wait(0.3)  # still out when the ease fails
            checked.set()
        return base(system, messages)

    threads_before = threading.active_count()
    with pytest.raises(ValueError, match="rewriter broke"):
        _rewrite(tmp_path, model, ("draft", "ease"))
    assert checked.is_set() and threading.active_count() == threads_before


OPEN, CLOSE = "\u201c", "\u201d"


def test_a_speech_that_kept_its_marks_is_not_listed():
    spoken = f"{OPEN}안녕 친구{CLOSE} 하고 말했다."
    assert paragraphs_that_lost_quotes([spoken, "그냥 글"], [spoken, "그냥 글"]) == []


def test_a_spoken_paragraph_with_all_its_marks_gone_is_listed():
    spoken = f"{OPEN}안녕 친구{CLOSE} 하고 말했다."
    assert paragraphs_that_lost_quotes(
        ["글", spoken, "글"], ["글", "안녕 친구 하고 말했다.", "글"]
    ) == [1]


def test_a_spoken_paragraph_that_kept_only_its_closing_mark_is_listed():
    spoken = f"{OPEN}안녕 친구{CLOSE} 하고 말했다."
    assert paragraphs_that_lost_quotes([spoken], [f"안녕 친구{CLOSE} 하고 말했다."]) == [0]
    assert paragraphs_that_lost_quotes([spoken], [f"{OPEN}안녕 친구 하고 말했다."]) == [0]


def test_a_speech_left_open_in_the_source_must_stay_open_in_the_retelling():
    open_source = f"{OPEN}안녕 친구, 오늘은 길게 말할게"
    assert paragraphs_that_lost_quotes([open_source], [f"{OPEN}안녕 친구, 길게 말할게"]) == []
    assert paragraphs_that_lost_quotes([open_source], [f"{OPEN}안녕 친구{CLOSE}"]) == [0]
    assert paragraphs_that_lost_quotes([open_source], ["안녕 친구, 길게 말할게"]) == [0]


def test_a_paragraph_without_speech_is_never_listed_even_if_the_retelling_adds_marks():
    assert paragraphs_that_lost_quotes(["그냥 글"], [f"{OPEN}그냥 글{CLOSE}"]) == []


def test_a_straight_quote_counts_as_a_mark_but_not_for_the_balance():
    assert paragraphs_that_lost_quotes(['"안녕" 했다'], ['"안녕" 했다']) == []
    assert paragraphs_that_lost_quotes(['"안녕" 했다'], ["안녕 했다"]) == [0]
    # the source's straight quotes balance at 0: a retelling that opens a speech differs
    assert paragraphs_that_lost_quotes(['"안녕" 했다'], [f"{OPEN}안녕 했다"]) == [0]
    assert paragraphs_that_lost_quotes([f"{OPEN}안녕{CLOSE} 했다"], ['"안녕" 했다']) == []


def test_a_different_number_of_paragraphs_raises():
    with pytest.raises(ValueError, match="2 paragraphs and the retelling 1"):
        paragraphs_that_lost_quotes(["가", "나"], ["가"])


def test_a_retelling_that_split_a_paragraph_is_checked_without_the_quotation_marks(tmp_path):
    def model(system: str, messages: list[dict]) -> str:
        reply = json.loads(_model(system, messages))
        if reply.get("note") == "draft":
            reply["changes"] = [{"paragraph": 1, "text": "쉬운 자주\n\n쉬운 쉬운"}]
        return json.dumps(reply)

    result, _ = _rewrite(tmp_path, model, ("draft", "fix"), source=f"{OPEN}{SOURCE}{CLOSE}")
    assert len(result.final.paragraphs) == 2
    assert result.plan["final_check"]["paragraphs_without_quotes"] is None


def _check_without_quotes(*lost: int, dropped=()) -> PlanCheck:
    return PlanCheck(None, list(dropped), [], [], False, list(lost))  # type: ignore[arg-type]


def test_the_fix_report_names_the_paragraphs_that_lost_their_marks():
    report = fix_report(_check_without_quotes(1, 4), None, [])  # type: ignore[arg-type]
    assert report == (
        "Paragraphs 2, 5 are spoken aloud in the source and have lost the quotation marks in "
        f"your rewrite; put the marks {OPEN} {CLOSE} back around exactly what is spoken, as in "
        "the same paragraph of the source, and change no other word."
    )
    single = fix_report(_check_without_quotes(0), None, [])  # type: ignore[arg-type]
    assert single.startswith("Paragraph 1 is spoken aloud in the source and has lost")
    assert fix_report(_check_without_quotes(), None, []) == ""  # type: ignore[arg-type]


def test_the_lost_marks_line_comes_after_the_lost_facts_and_the_dropped_words(tmp_path):
    source = f"{OPEN}{SOURCE}{CLOSE}"
    fact_answers = lambda text: "yes" if source in text else "no"  # noqa: E731
    model = _one_job_model(fact_answers=fact_answers, mended=f"{OPEN}{MENDED}{CLOSE}")
    result, calls = _rewrite(tmp_path, model, ("draft", "ease", "fix"), source=source)
    fix = _requests(calls)[-1]
    parts = [
        "Facts of the source that a reader of your rewrite got wrong",
        "Words of the keep list missing",
        "Paragraph 1 is spoken aloud in the source and has lost",
    ]
    present = [part for part in parts if part in fix]
    assert present == [parts[0], parts[2]] and fix.index(parts[0]) < fix.index(parts[2])
    assert fix.endswith(FIX_TASK)


def test_a_fix_is_made_when_the_only_fault_is_a_lost_quotation_mark(tmp_path):
    source = f"{OPEN}{SOURCE}{CLOSE}"
    mended = f"{OPEN}{MENDED}{CLOSE}"
    result, calls = _rewrite(
        tmp_path, _one_job_model(mended=mended), ("draft", "ease", "fix"), source=source
    )
    _, _, fix = _requests(calls)
    check = fix.split("<check_results>\n")[1].split("\n</check_results>")[0]
    assert check.startswith("Paragraph 1 is spoken aloud") and "\n" not in check
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease", "fix"]
    assert result.final.paragraphs == [mended]
    draft_check, eased_check, fixed_check = result.plan["attempt_checks"]
    assert eased_check["paragraphs_without_quotes"] == [0]
    assert (
        fixed_check["paragraphs_without_quotes"]
        == []
        == result.plan["final_check"]["paragraphs_without_quotes"]
    )


def test_no_fix_is_made_when_no_quotation_mark_was_lost(tmp_path):
    source = f"{OPEN}{SOURCE}{CLOSE}"
    eased = f"{OPEN}{EASED}{CLOSE}"
    result, calls = _rewrite(
        tmp_path, _one_job_model(eased=eased), ("draft", "ease", "fix"), source=source
    )
    assert len(calls) == 2
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease"]
    assert result.plan["final_check"]["paragraphs_without_quotes"] == []
