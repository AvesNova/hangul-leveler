"""Sections of a chapter and their difficulty against the rewrite budget."""

from types import SimpleNamespace

import pytest

from leveler.rewrite.difficulty import Band, Budget, SectionScorer, WindowCap
from leveler.rewrite.sections import chapter_sections, section_breaks
from leveler.text import tags


def test_breaks_split_into_near_equal_sections_at_paragraph_breaks():
    # 10 paragraphs of 100 eojeol, target 300: round(1000 / 300) = 3 sections
    assert section_breaks([100] * 10, 300) == [3, 7]
    # shorter than half the target: one section
    assert section_breaks([50, 50], 300) == []


def test_sections_keep_every_paragraph_in_order():
    paragraphs = [f"문단 {number} " + "말 " * 99 for number in range(10)]
    sections = chapter_sections(4, "제목", paragraphs, target=300)
    assert [s.number for s in sections] == [1, 2, 3]
    assert [p for s in sections for p in s.paragraphs] == paragraphs
    assert sections[1].title == "제목 (2/3)"
    assert sections[0].id.startswith("ch04-s01-")


def _unit(paragraph: str, word: str, kind: str = tags.KIND_CONTENT):
    start = paragraph.index(word)
    morph = SimpleNamespace(end=start + len(word))
    return SimpleNamespace(
        start=start,
        kind=kind,
        resolved=SimpleNamespace(lemma=word, unit=SimpleNamespace(morphs=(morph,))),
    )


def _scorer(hard: dict[str, float]) -> SectionScorer:
    """Every eojeol is a content unit; `hard` gives a lemma's tap probability (default 0)."""

    def analyse(paragraphs):
        return [[_unit(p, word) for word in dict.fromkeys(p.split())] for p in paragraphs]

    def window_reading(resolved):
        return [1 - hard.get(r.lemma, 0.0) for r in resolved]

    return SectionScorer(analyse, window_reading)


def test_rate_band_and_dense_windows():
    words = [f"쉬운{number}" for number in range(100)]
    words[10], words[12], words[14] = "어려운a", "어려운b", "어려운c"
    paragraphs = [" ".join(words[:50]), " ".join(words[50:])]
    difficulty = _scorer({"어려운a": 0.5, "어려운b": 0.5, "어려운c": 0.5}).difficulty(paragraphs)
    assert difficulty.eojeol == 100
    assert difficulty.rate == pytest.approx(1.5)
    assert difficulty.window_max(8) == pytest.approx(1.5)
    band = Band(1.0, 3.0, (WindowCap(8, 1.0),))
    budget = Budget(target=band, accept=band)
    [problem] = difficulty.problems(budget)
    assert problem.kind == "dense"
    spot = problem.spot
    # windows over the cap are those holding all three hard words: starts 7 to 10
    assert (spot.start, spot.end) == (7, 18)
    assert spot.paragraphs == (0,)
    assert {w.lemma for w in spot.words[:3]} == {"어려운a", "어려운b", "어려운c"}


def test_too_easy_and_too_hard():
    paragraphs = [" ".join(f"말{number}" for number in range(100))]
    easy = _scorer({}).difficulty(paragraphs)
    loose = Budget(accept=Band(2.0, 7.0, ()), target=Band(3.0, 6.0, ()))
    assert [p.kind for p in easy.problems(loose)] == ["too_easy"]
    hard = _scorer({f"말{n}": 0.9 for n in range(10)}).difficulty(paragraphs)
    assert [p.kind for p in hard.problems(loose)] == ["too_hard"]
    # 6.5 per 100: over the target, inside the acceptance band
    near = _scorer({f"말{n}": 0.65 for n in range(10)}).difficulty(paragraphs)
    assert near.problems(loose) == []


def test_non_content_units_are_not_scored():
    def analyse(paragraphs):
        return [[_unit(p, "이름", kind=tags.KIND_NAME), _unit(p, "말")] for p in paragraphs]

    scorer = SectionScorer(analyse, lambda resolved: [0.0] * len(resolved))
    difficulty = scorer.difficulty(["이름 말"])
    assert [w.lemma for w in difficulty.words] == ["말"]
    assert difficulty.taps.tolist() == [0.0, 1.0]


def test_cue_counts_half_and_gloss_not_at_all():
    paragraphs = ["{잠옷}, 그러니까 잘 때 입는 옷을 입고 가운(gown)을 걸쳤다"]
    scorer = _scorer({"잠옷,": 0.8, "가운(gown)을": 0.8})
    difficulty = scorer.difficulty(paragraphs)
    assert difficulty.paragraphs == ["잠옷, 그러니까 잘 때 입는 옷을 입고 가운(gown)을 걸쳤다"]
    [cue] = difficulty.supported("cue")
    assert (cue.surface, cue.model_tap, cue.tap) == ("잠옷,", 0.8, 0.4)
    [gloss] = difficulty.supported("gloss")
    assert gloss.tap == 0.0 and gloss.model_tap == 0.8
    assert difficulty.expected_taps == pytest.approx(0.4)
    assert [
        p.kind
        for p in difficulty.problems(
            Budget(target=Band(0, 6, ()), accept=Band(0, 7, ()), english_glosses=0)
        )
    ] == ["glosses"]


def test_the_rewriter_aims_below_the_budget_to_leave_room_for_the_edit():
    budget = Budget(
        target=Band(3.0, 6.0, (WindowCap(50, 5.0), WindowCap(8, 1.5))),
        accept=Band(2.0, 7.0, (WindowCap(50, 6.0), WindowCap(8, 2.0))),
    )
    aimed = budget.for_rewriter()
    assert (aimed.target.low, aimed.target.high) == (2.55, 5.1)
    assert [cap.taps for cap in aimed.accept.caps] == [5.1, 1.7]
    assert aimed.rewriter_aim == 1.0 and aimed.english_glosses == 2
