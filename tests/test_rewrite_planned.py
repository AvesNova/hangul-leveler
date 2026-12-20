"""The plan arm of the rewrite loop, with a made-up learner model and a scripted fake model."""

import json
from types import SimpleNamespace

from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.rewrite.difficulty import Band, Budget, SectionScorer
from leveler.rewrite.level import reader_level
from leveler.rewrite.loop import Context, rewrite_section
from leveler.rewrite.plan import BookWords, PlanSettings, plan_sections
from leveler.rewrite.planned import PlanArm, plan_system, words_to_avoid
from leveler.rewrite.prompts import (
    ANSWER_BLIND_SYSTEM,
    EASE_TASK,
    FACTS_SYSTEM,
    FIX_TASK,
    NATURAL_SYSTEM,
    PLAN_DRAFT_FORMAT,
    PLAN_REWRITER_SYSTEM,
    POLISH_TASK,
    QUIZ_SYSTEM,
    REDRAFT_TASK,
)
from leveler.rewrite.providers import FakeProvider, content_text
from leveler.rewrite.roles import Calls, roles_with
from leveler.rewrite.run import rewrite_sections
from leveler.rewrite.sections import Chapter, Section
from leveler.rewrite.style import pronoun_counts, pronoun_rate
from leveler.text import tags

# Tap chance per word at repeat count 0; every repeat ahead of the present halves it.
TAP = {"쉬운": 0.02, "자주": 0.6, "드문": 0.6, "낯선": 0.6}
SOURCE = "쉬운 자주 드문 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
LATER = " ".join(["자주 쉬운 쉬운 쉬운 쉬운"] * 4)
# the draft drops the keep word and brings in two uses of an unknown word: over the budget
DRAFT = "쉬운 쉬운 낯선 쉬운 낯선 드문 쉬운 쉬운 쉬운 쉬운"
REPAIRED = "쉬운 자주 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
# a target of 10 expected taps per 100 eojeol: one tap for a section of ten eojeol
BUDGET = Budget(target=Band(10.0, 10.0, ()), accept=Band(0.0, 10.0, ()), rewriter_aim=1.0)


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
                    lemma=word, rank=100, unit=SimpleNamespace(morphs=(morph,))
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

    return SectionScorer(analyse, forecast_reading)


def _model(system: str, messages: list[dict]) -> str:
    text = content_text(messages[-1]["content"])
    if system.startswith(FACTS_SYSTEM[:40]):
        fact = {"question": "Is it easy?", "kind": "yes_no", "options": [], "answer": "yes"}
        return json.dumps({"facts": [{**fact, "paragraphs": [1]}]})
    if system.startswith(QUIZ_SYSTEM[:40]):
        return json.dumps({"questions": [], "names": []})
    if system == ANSWER_BLIND_SYSTEM:
        return json.dumps({"answers": []})
    if "<passage>" in text:
        return json.dumps({"answers": [{"number": 1, "answer": "yes"}]})
    if "<your_rewrite>" in text:
        change = {"paragraph": 1, "text": REPAIRED}
        return json.dumps({"changes": [change], "kept_words": [], "note": "repaired"})
    change = {"paragraph": 1, "text": DRAFT}
    return json.dumps({"changes": [change], "kept_words": [], "note": "draft"})


def _rewrite(tmp_path, model=_model, passes=("draft", "repair", "repair"), brief=(), avoid=()):
    scorer = _scorer()
    section = Section(0, "장", 1, 1, (SOURCE,))
    chapters = [Chapter("장", [SOURCE], ()), Chapter("다음", [LATER], ())]
    (plan,) = plan_sections(
        scorer,
        BookWords(scorer, chapters),
        [section],
        {},
        BUDGET,
        PlanSettings(introduction_share=1.0),
    )
    calls = Calls(
        roles_with({}),
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=model),
    )
    planned = PlanArm(plan, "the reader", passes, brief, avoid)
    result = rewrite_section(calls, scorer, BUDGET, section, Context("책", ()), planned, ())
    records = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    return result, [record for record in records if record["role"] == "rewriter"]


def test_the_rewriter_gets_the_plan_and_no_tap_chances(tmp_path):
    _, (draft, _) = _rewrite(tmp_path)
    system = (tmp_path / "prompts" / f"{draft['system']}.txt").read_text()
    assert system.startswith(PLAN_REWRITER_SYSTEM[:40]) and "the reader" in system
    section_block = draft["messages"][0]["content"][1]["text"]
    assert "Words to keep (1): 자주" in section_block
    assert "Words the reader probably does not know (1): 드문" in section_block
    assert "%" not in section_block and "chance of a tap" not in section_block


def test_one_repair_for_a_dropped_keep_word_and_a_risky_substitute(tmp_path):
    result, (_, repair) = _rewrite(tmp_path)
    request = repair["messages"][0]["content"][2]["text"]
    assert "Words of the keep list missing from your rewrite" in request and "자주" in request
    # 낯선 came from the rewriter, not the source: listed like any other word, costliest first
    assert "Too hard overall" in request and "낯선 (paragraph 1)" in request
    assert [attempt.kind for attempt in result.attempts] == ["draft", "repair"]
    assert result.final.paragraphs == [REPAIRED]
    actions = {word["lemma"]: word["action"] for word in result.plan["words"]}
    assert actions == {"자주": "kept as told", "드문": "replaced"}
    draft_check, repair_check = result.plan["attempt_checks"]
    assert draft_check["dropped"] == ["자주"]
    assert [(word["lemma"], word["new"]) for word in draft_check["hard_words"]] == [
        ("낯선", True),
        ("드문", False),
    ]
    assert not repair_check["dropped"] and not repair_check["hard_words"]


EASED = "쉬운 자주 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
MENDED = "자주 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"


def _one_job_model(eased: str = EASED, mended: str = MENDED, fact_answers=lambda text: "yes"):
    """A model that answers an `ease` request with `eased` and a `fix` request with `mended`
    (None: no change), and the fact check of a passage with `fact_answers(the request)`."""

    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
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


def test_an_ease_that_gained_nothing_is_not_followed_by_another(tmp_path):
    result, calls = _rewrite(tmp_path, _one_job_model(eased=None), ("draft", "ease", "ease"))
    assert len(calls) == 2
    assert [attempt.kind for attempt in result.attempts] == ["draft", "ease"]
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
        # the eased text's first asking is wrong, its second right (asking 1 is the source,
        # asking 2 the draft)
        return "no" if len(asked) == 3 else "yes"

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
    assert result.final.failed_facts == 0 and result.accepted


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
    assert result.final.paragraphs == [MENDED] and result.accepted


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
    assert result.final.failed_facts == 1 and not result.accepted


def test_a_fix_brings_back_a_missing_keep_word(tmp_path):
    result, calls = _rewrite(tmp_path, _one_job_model(), ("draft", "fix"))
    _, fix = _requests(calls)
    assert "Words of the keep list missing from your rewrite" in fix and "자주" in fix
    assert "Facts of the source" not in fix
    assert [attempt.kind for attempt in result.attempts] == ["draft", "fix"]
    assert result.plan["final_check"]["dropped"] == []


def test_the_avoid_list_names_the_unknown_words_earlier_versions_brought_in(tmp_path):
    _, calls = _rewrite(tmp_path, _one_job_model(), ("draft", "ease"), ("avoid-list",), ("먼",))
    draft, ease = _requests(calls)
    # the draft knows only the words of earlier sections; the ease also the draft's own
    assert "<words_not_to_use>" in draft and "any of them:\n먼\n</words_not_to_use>" in draft
    assert draft.endswith(PLAN_DRAFT_FORMAT)
    assert "any of them:\n먼, 낯선\n</words_not_to_use>" in ease and ease.endswith(EASE_TASK)


def test_no_avoid_list_unless_asked_for(tmp_path):
    _, calls = _rewrite(tmp_path, _one_job_model(), ("draft", "ease"))
    assert all("<words_not_to_use>" not in request for request in _requests(calls))


def test_words_to_avoid_are_the_new_hard_words_of_finished_sections_still_hard_today():
    def record(*words):
        hard = [{"lemma": lemma, "new": new} for lemma, new in words]
        return {"plan": {"attempt_checks": [{"hard_words": hard}]}}

    records = [
        record(("가", True), ("나", True), ("다", False)),
        record(("나", True), ("라", True)),
        {"plan": {}},
    ]
    chances = {"가": 0.5, "나": 0.9, "라": 0.1}
    # 나 was brought in by two sections; 라 is no longer hard; 다 was the source's own
    assert words_to_avoid(records, lambda lemmas: [chances[lemma] for lemma in lemmas]) == (
        "나",
        "가",
    )


def test_the_best_of_three_drafts_is_what_the_next_pass_starts_from(tmp_path):
    drafts = iter([DRAFT, REPAIRED, DRAFT])

    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        if text.endswith(PLAN_DRAFT_FORMAT):
            change = {"paragraph": 1, "text": next(drafts)}
            return json.dumps({"changes": [change], "kept_words": [], "note": "draft"})
        return _model(system, messages)

    result, calls = _rewrite(tmp_path, model, ("best-draft", "ease"))
    assert len(calls) == 3  # the best draft is under the target: no ease
    assert [attempt.kind for attempt in result.attempts] == ["draft"] * 3
    assert result.chosen == 1 and result.final.paragraphs == [REPAIRED]
    assert result.plan["choices"] == [{"kind": "best-draft", "drafts": [0, 1, 2], "chosen": 1}]


def test_a_redraft_tells_the_whole_section_again_knowing_what_was_too_hard(tmp_path):
    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        if text.endswith(REDRAFT_TASK):
            assert "<words_to_tell_without>\n[1] 낯선, 드문\n" in text
            change = {"paragraph": 1, "text": EASED}
            return json.dumps({"changes": [change], "kept_words": [], "note": "again"})
        return _model(system, messages)

    result, calls = _rewrite(tmp_path, model, ("draft", "redraft", "redraft"))
    assert len(calls) == 2  # nothing is too hard in the second text
    assert [attempt.kind for attempt in result.attempts] == ["draft", "redraft"]
    assert result.final.paragraphs == [EASED]


def test_a_polish_writes_again_only_what_changed_since_the_naturalness_pass(tmp_path):
    natural = "쉬운 낯선 쉬운 쉬운 낯선 드문 쉬운 쉬운 쉬운 쉬운"
    polish_requests = []

    def model(system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        if system.startswith(NATURAL_SYSTEM[:40]):
            polishing = POLISH_TASK.format(numbers="[1]") in text
            if polishing:
                polish_requests.append(text)
            reply = [{"paragraph": 1, "versions": [MENDED if polishing else natural]}]
            return json.dumps({"paragraphs": reply, "note": "n"})
        return _one_job_model()(system, messages)

    passes = ("draft", "polish", "natural", "polish", "ease", "polish")
    result, _ = _rewrite(tmp_path, model, passes, ("no-referee",))
    # no polish before a naturalness pass, none right after it: only after the ease
    assert len(polish_requests) == 1 and EASED in polish_requests[0]
    assert [a.kind for a in result.attempts] == ["draft", "natural", "ease", "polish"]
    assert result.final.paragraphs == [MENDED]


def test_brief_switches_add_their_part_to_the_rewriters_instructions():
    plain = plan_system("the reader", BUDGET)
    closed = plan_system("the reader", BUDGET, ("closed-list",))
    guessable = plan_system("the reader", BUDGET, ("guessable-keeps", "avoid-list"))
    assert closed.startswith(plain) and "<only_the_reader's_words>" in closed
    assert guessable.startswith(plain) and "<meeting_a_word_to_keep>" in guessable
    assert "<only_the_reader's_words>" not in guessable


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
    result, _ = _rewrite(tmp_path, _naturalising(reordered), ("draft", "repair", "natural"))
    assert [attempt.kind for attempt in result.attempts] == ["draft", "repair", "natural"]
    assert result.final.paragraphs == [reordered]


def test_a_harder_paragraph_written_for_naturalness_is_not_taken(tmp_path):
    harder = "쉬운 자주 낯선 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
    result, _ = _rewrite(tmp_path, _naturalising(harder), ("draft", "repair", "natural"))
    assert [attempt.kind for attempt in result.attempts] == ["draft", "repair"]
    assert result.final.paragraphs == [REPAIRED]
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

    result, _ = _rewrite(tmp_path, model, ("draft", "repair", "natural"), ("no-referee",))
    assert [attempt.kind for attempt in result.attempts] == ["draft", "repair", "natural"]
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
    # accepted up to 5 expected taps per 100 eojeol: the repaired text alone is over it
    budget = Budget(target=Band(10.0, 10.0, ()), accept=Band(0.0, 5.0, ()), rewriter_aim=1.0)
    plans = plan_sections(
        scorer,
        BookWords(scorer, chapters),
        sections,
        {},
        budget,
        PlanSettings(introduction_share=1.0),
    )
    calls = Calls(
        roles_with({}),
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=_model),
    )
    arms = {plan.section.id: PlanArm(plan, "the reader", ("draft", "repair")) for plan in plans}
    first, second = rewrite_sections(
        sections, scorer, calls, budget, "책", lambda chapter: (), arms, None,
        lambda records: None, lambda message: None,
    )  # fmt: skip
    assert second["paragraphs"] == [REPAIRED]
    units_before = scorer.units_before([first["paragraphs"]])
    assert first["plan"]["units_before"] == 0
    assert second["plan"]["units_before"] == len(units_before)
    # the plan's check and the attempt's own difficulty: one number for each attempt
    checks = second["plan"]["attempt_checks"]
    assert [check["rate"] for check in checks] == [a["rate"] for a in second["attempts"]]
    # the first section's 자주 is in the text before it: its repeat costs half
    after_first = scorer.difficulty([REPAIRED], units_before)
    assert second["plan"]["final_check"]["rate"] == round(after_first.rate, 3)
    assert after_first.rate < 5.0 < scorer.difficulty([REPAIRED], ()).rate
    assert second["accepted"] and second["attempts"][second["chosen"]]["problems"] == []


def test_an_ease_can_be_sent_the_stretches_only():
    from types import SimpleNamespace

    import numpy as np

    from leveler.rewrite.difficulty import Difficulty, WordTap
    from leveler.rewrite.planned import ease_points

    # 300 eojeol at 2.4 expected taps per 100 (under the target): two hard words side by side
    # (1.8 in 8 eojeol, over 1.6) and six within 50 eojeol (5.4, over 4.5)
    places = [0, 1, 100, 108, 116, 124, 132, 140]
    taps = np.zeros(300)
    taps[places] = 0.9
    words = [WordTap(0, place, f"낱말{place}", f"낱말{place}", 0.9, 0.9) for place in places]
    check = SimpleNamespace(
        difficulty=Difficulty(["글"], [0], taps, words), hard=words, keep=frozenset()
    )
    everything = ease_points(check, Budget())
    assert [word.eojeol for word in everything[0]] == places
    stretches = ease_points(check, Budget(), small_places=False)
    assert [word.eojeol for word in stretches[0]] == places[2:]
