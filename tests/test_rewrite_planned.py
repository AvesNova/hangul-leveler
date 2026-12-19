"""The plan arm of the rewrite loop, with a made-up learner model and a scripted fake model."""

import json
from types import SimpleNamespace

from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.rewrite.difficulty import Band, Budget, SectionScorer
from leveler.rewrite.level import reader_level
from leveler.rewrite.loop import Context, rewrite_section
from leveler.rewrite.plan import BookWords, PlanSettings, plan_sections
from leveler.rewrite.planned import PlanArm
from leveler.rewrite.prompts import (
    ANSWER_BLIND_SYSTEM,
    FACTS_SYSTEM,
    NATURAL_SYSTEM,
    PLAN_REWRITER_SYSTEM,
    QUIZ_SYSTEM,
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


def _rewrite(tmp_path, model=_model, passes=("draft", "repair", "repair"), brief=()):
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
    planned = PlanArm(plan, "the reader", passes, brief)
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


def test_the_reader_parts_list_known_words_and_stars():
    entries = {
        (f"낱말{rank}", "NNG"): SimpleNamespace(lemma=f"낱말{rank}", rank=rank)
        for rank in range(1, 6)
    }
    lexicon = SimpleNamespace(entries=entries)
    chance = {"낱말1": 0.02, "낱말2": 0.25, "낱말3": 0.45, "낱말4": 0.65, "낱말5": 0.95}
    level = reader_level(
        lexicon,
        lambda lemmas: [chance[lemma] for lemma in lemmas],
        parts=("known-list", "star-list"),
    )
    assert "Known with a chance of 95% to 100% (1 words): 낱말1" in level
    assert "Known with a chance of 70% to 80% (1 words): 낱말2" in level
    assert "almost surely know" not in level  # the part named `level` was not asked for
    # the surest first: 98% known is 5 stars, 75% 4, 55% 3, 35% 2, 5% 1
    assert level.endswith("낱말1 5\n낱말2 4\n낱말3 3\n낱말4 2\n낱말5 1")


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
