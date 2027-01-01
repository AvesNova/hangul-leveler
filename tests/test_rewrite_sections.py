"""Sections of a chapter and their difficulty against the rewrite budget."""

from types import SimpleNamespace

import numpy as np
import pytest

from leveler.errors import Refusal
from leveler.learner.own_words import is_own
from leveler.rewrite.difficulty import (
    ABOVE_LEVEL,
    AT_LEVEL,
    BELOW_LEVEL,
    FAR_ABOVE_LEVEL,
    NOT_READ,
    Band,
    Budget,
    Difficulty,
    SectionScorer,
    WindowCap,
)
from leveler.rewrite.sections import (
    SectionSizes,
    book_chapters,
    chapter_sections,
    plan_breaks,
    section_count,
)
from leveler.text import tags
from names_in_text import resolved_name

SIZES = SectionSizes(target=300, low=200, high=400, weight=8.0)


def test_without_strong_breaks_the_plan_is_near_even():
    # 10 paragraphs of 100 eojeol, target 300: three or four sections near 300
    starts = plan_breaks([100] * 10, [0] * 11, SIZES)
    sizes = [b - a for a, b in zip([0, *starts], [*starts, 10], strict=True)]
    assert all(2 <= size <= 4 for size in sizes)
    # shorter than `low`: one section
    assert plan_breaks([50, 50], [0, 0, 0], SIZES) == []


def test_the_plan_moves_a_cut_to_a_strong_break():
    strengths = [0] * 11
    strengths[4] = 3  # a scene change after 400 eojeol: one section of 400, then 600
    assert plan_breaks([100] * 10, strengths, SIZES) == [4, 7]
    # bounds are hard: a scene change after 100 eojeol is too early to cut at
    strengths = [0] * 11
    strengths[1] = 3
    assert 1 not in plan_breaks([100] * 10, strengths, SIZES)


def test_a_paragraph_longer_than_high_is_a_section_of_its_own():
    assert plan_breaks([300, 900, 300], [0, 0, 0, 0], SIZES) == [1, 2]


def test_without_a_split_inside_the_bounds_only_the_penalty_counts():
    # 3 x 250 = 750: one section is over `high`, any cut leaves one under `low`; two are best
    assert plan_breaks([250, 250, 250], [0, 0, 0, 0], SectionSizes(400, 300, 600)) in ([1], [2])


def test_sections_keep_every_paragraph_in_order():
    paragraphs = [f"문단 {number} " + "말 " * 98 for number in range(9)]
    sections = chapter_sections(4, "제목", paragraphs, [0] * 10, sizes=SIZES)
    assert [s.number for s in sections] == [1, 2, 3]
    assert [p for s in sections for p in s.paragraphs] == paragraphs
    assert sections[1].title == "4-2"
    assert sections[0].id.startswith("ch04-s01-")


def test_sections_carry_the_scene_breaks_inside_them():
    paragraphs = [f"문단 {number} " + "말 " * 98 for number in range(9)]
    plain = chapter_sections(4, "제목", paragraphs, [0] * 10, sizes=SIZES)
    # markers before paragraphs 1 (inside the first section) and 3 (the second section's start)
    sections = chapter_sections(4, "제목", paragraphs, [0] * 10, sizes=SIZES, breaks=(1, 3))
    assert [len(s.paragraphs) for s in sections] == [3, 3, 3]
    assert [s.breaks for s in sections] == [(1,), (), ()]
    assert [s.id for s in sections] == [s.id for s in plain]  # a break is not identity


def test_finished_sections_are_kept_and_only_the_rest_is_planned():
    paragraphs = [f"문단 {number} " + "말 " * 98 for number in range(12)]
    strengths = [0] * 13
    strengths[9] = 3
    finished = [tuple(paragraphs[:5])]
    sections = chapter_sections(4, "제목", paragraphs, strengths, finished, SIZES)
    assert sections[0].paragraphs == finished[0]
    assert [len(s.paragraphs) for s in sections] == [5, 4, 3]
    with pytest.raises(Refusal):
        chapter_sections(4, "제목", paragraphs, strengths, [tuple(paragraphs[1:3])], SIZES)


def test_breaks_move_cuts_but_never_add_sections():
    # with a low weight, five sections of 200 would collect more strength than three of ~330;
    # the number of sections comes from the length alone
    assert plan_breaks([100] * 10, [1] * 11, SectionSizes(300, 200, 400, 2.0)) in (
        [3, 6],
        [3, 7],
        [4, 7],
    )


def test_section_count_is_about_one_per_target():
    sizes = SectionSizes()  # 750, 500-1,000
    counts = [section_count(n, sizes) for n in (327, 859, 1401, 1734, 1941, 5683)]
    assert counts == [1, 1, 2, 2, 3, 8]


def test_scene_breaks_always_cut_and_a_short_scene_stays_whole():
    # scenes of 1, 6 and 3 paragraphs of 100 eojeol: the first is too short for a section of
    # its own but stays whole; the second splits in two near 300; no section spans a scene break
    paragraphs = [f"문단 {number} " + "말 " * 98 for number in range(10)]
    sections = chapter_sections(4, "제목", paragraphs, [0] * 11, sizes=SIZES, scene_starts=(1, 7))
    assert [len(s.paragraphs) for s in sections] == [1, 3, 3, 3]


def test_finished_sections_may_end_inside_a_scene():
    paragraphs = [f"문단 {number} " + "말 " * 98 for number in range(9)]
    finished = [tuple(paragraphs[:2])]
    sections = chapter_sections(4, "제목", paragraphs, [0] * 10, finished, SIZES, scene_starts=(6,))
    assert [len(s.paragraphs) for s in sections] == [2, 4, 3]


def test_book_chapters_take_scene_markers_out_and_mark_where_scenes_start(tmp_path):
    long = "말 " * 160  # a scene needs SHORT_SCENE (150) eojeol to stand alone
    book = tmp_path / "book" / "book.md"
    book.parent.mkdir()
    book.write_text(
        f"# 하나\n\n☆ ☆ ☆\n\n첫 {long}\n\n“!”\n\n☆ ☆ ☆\n\n둘째 {long}\n\n*\n\n*\n\n"
        f"셋째 {long}\n\n* * *\n",
        encoding="utf-8",
    )
    [chapter] = book_chapters(book)
    assert [p.split()[0] for p in chapter.paragraphs] == ["첫", "“!”", "둘째", "셋째"]
    assert chapter.scene_starts == (2, 3)


def test_a_short_stretch_between_breaks_joins_its_neighbour(tmp_path):
    long = "말 " * 160
    book = tmp_path / "book" / "book.md"
    book.parent.mkdir()
    # an epigraph, a break, two scenes, a break, a closing line
    book.write_text(
        f"# 하나\n\n짧은 제사.\n\n* * *\n\n첫 {long}\n\n* * *\n\n둘째 {long}\n\n* * *\n\n끝.\n",
        encoding="utf-8",
    )
    [chapter] = book_chapters(book)
    assert len(chapter.paragraphs) == 4
    assert chapter.scene_starts == (2,)  # epigraph with the first scene, closing line with the last


def _unit(paragraph: str, word: str, kind: str = tags.KIND_CONTENT):
    start = paragraph.index(word)
    morph = SimpleNamespace(end=start + len(word))
    return SimpleNamespace(
        start=start,
        kind=kind,
        resolved=SimpleNamespace(lemma=word, word=word, unit=SimpleNamespace(morphs=(morph,))),
    )


def _scorer(hard: dict[str, float]) -> SectionScorer:
    """Every eojeol is a content unit; `hard` gives a lemma's tap probability (default 0)."""

    def analyse(paragraphs):
        return [[_unit(p, word) for word in dict.fromkeys(p.split())] for p in paragraphs]

    def forecast_reading(before, units):
        return [1 - hard.get(placed.unit.lemma, 0.0) for placed in units]

    return SectionScorer("book", analyse, forecast_reading, lambda section: NOT_READ)


def test_rate_band_and_dense_windows():
    words = [f"쉬운{number}" for number in range(100)]
    words[10], words[12], words[14] = "어려운a", "어려운b", "어려운c"
    paragraphs = [" ".join(words[:50]), " ".join(words[50:])]
    difficulty = _scorer({"어려운a": 0.5, "어려운b": 0.5, "어려운c": 0.5}).difficulty(
        paragraphs, ()
    )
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
    easy = _scorer({}).difficulty(paragraphs, ())
    loose = Budget(accept=Band(2.0, 7.0, ()), target=Band(3.0, 6.0, ()))
    assert [p.kind for p in easy.problems(loose)] == ["too_easy"]
    hard = _scorer({f"말{n}": 0.9 for n in range(10)}).difficulty(paragraphs, ())
    assert [p.kind for p in hard.problems(loose)] == ["too_hard"]
    # 6.5 per 100: over the target, inside the acceptance band
    near = _scorer({f"말{n}": 0.65 for n in range(10)}).difficulty(paragraphs, ())
    assert near.problems(loose) == []


def test_grammar_is_not_scored_and_a_name_counts_in_the_taps_but_in_no_word_list():
    asked = []

    def analyse(paragraphs):
        return [
            [
                SimpleNamespace(start=0, kind=tags.KIND_NAME, resolved=resolved_name(p.split()[0])),
                _unit(p, "말"),
                _unit(p, "은", kind=tags.KIND_GRAMMAR),
            ]
            for p in paragraphs
        ]

    def forecast_reading(before, units):
        asked.extend(placed.unit.word for placed in units)
        return [0.25 if is_own(placed.unit.word) else 0.0 for placed in units]

    scorer = SectionScorer("story", analyse, forecast_reading, lambda section: NOT_READ)
    difficulty = scorer.difficulty(["민지 말 은"], ())
    assert asked == ["own:story:민지", "말"]
    assert difficulty.taps.tolist() == [0.75, 1.0, 0.0]
    assert difficulty.own_word_taps == 0.75 and difficulty.expected_taps == 1.75
    assert difficulty.rate == pytest.approx(175 / 3)
    assert [w.lemma for w in difficulty.words] == ["말"]
    ((content,),) = scorer.content_units(["민지 말 은"])
    assert content.lemma == "말"
    # the name stands in the text before a later section, for its repeat count there
    text = scorer.text_units(["민지 말 은"], NOT_READ)
    assert [placed.unit.word for placed in text.units] == ["own:story:민지", "말"]


def test_a_glossed_word_counts_in_full_and_is_a_problem():
    paragraphs = ["잠옷을 입고 가운(gown)을 걸쳤다"]
    scorer = _scorer({"가운(gown)을": 0.8})
    difficulty = scorer.difficulty(paragraphs, ())
    [gloss] = difficulty.supported("gloss")
    assert gloss.tap == 0.8
    assert difficulty.expected_taps == pytest.approx(0.8)
    assert [
        p.kind for p in difficulty.problems(Budget(target=Band(0, 60, ()), accept=Band(0, 70, ())))
    ] == ["glosses"]


def test_the_rewriter_aims_below_the_budget_to_leave_room_for_the_edit():
    budget = Budget(
        target=Band(3.0, 6.0, (WindowCap(50, 5.0), WindowCap(8, 1.5))),
        accept=Band(2.0, 7.0, (WindowCap(50, 6.0), WindowCap(8, 2.0))),
    )
    aimed = budget.for_rewriter()
    assert (aimed.target.low, aimed.target.high) == (2.55, 5.1)
    assert [cap.taps for cap in aimed.accept.caps] == [5.1, 1.7]
    assert aimed.rewriter_aim == 1.0


def test_the_band_a_section_is_written_to():
    budget = Budget()
    assert (budget.target.low, budget.target.high) == (2.6, 4.6)
    assert [cap.taps for cap in budget.target.caps] == [3.5, 1.2]


def _level_of(taps: list[float]) -> str:
    """The level of a section of one paragraph with these expected taps per eojeol."""
    difficulty = Difficulty(["글"], [0], np.array(taps), [])
    return difficulty.level(Budget())


def _flat(rate: float, eojeol: int = 200) -> list[float]:
    return [rate / 100] * eojeol


@pytest.mark.parametrize(
    ("rate", "level"),
    [
        (2.09, BELOW_LEVEL),
        (2.11, AT_LEVEL),
        (5.59, AT_LEVEL),
        (5.61, ABOVE_LEVEL),
        (6.99, ABOVE_LEVEL),
        (7.01, FAR_ABOVE_LEVEL),
    ],
)
def test_a_section_rate_gives_its_level_at_each_boundary(rate, level):
    assert _level_of(_flat(rate)) == level


def test_a_stretch_over_a_cap_makes_a_section_above_level_and_far_over_it_far_above_level():
    def with_stretch(total: float, eojeol: int) -> list[float]:
        taps = _flat(3.0, 400)
        taps[100 : 100 + eojeol] = [total / eojeol] * eojeol
        return taps

    assert _level_of(with_stretch(4.4, 50)) == AT_LEVEL
    assert _level_of(with_stretch(4.6, 50)) == ABOVE_LEVEL
    assert _level_of(with_stretch(8.9, 50)) == ABOVE_LEVEL
    assert _level_of(with_stretch(9.1, 50)) == FAR_ABOVE_LEVEL


def test_a_few_hard_words_in_a_row_are_at_level_unless_the_wider_stretch_is_over_its_cap():
    def with_clause(total: float) -> list[float]:
        taps = _flat(3.0, 400)
        taps[100:108] = [total / 8] * 8
        return taps

    # 3.0 in 8 eojeol is allowed; 3.1 in 8 is over its cap, with the 50-eojeol window inside 4.5
    assert _level_of(with_clause(2.9)) == AT_LEVEL
    clause = Difficulty(["글"], [0], np.array(with_clause(3.1)), [])
    assert clause.window_max(50) < 4.5 and clause.window_max(8) > 3.0
    assert clause.level(Budget()) == ABOVE_LEVEL


def test_inline_glosses_are_not_part_of_the_level():
    from leveler.rewrite.difficulty import WordTap

    words = [WordTap(0, 0, "단어", "단어", 0.03, "gloss")]
    difficulty = Difficulty(["글"], [0], np.array(_flat(3.0)), words)
    assert difficulty.gloss_problems() and difficulty.level(Budget()) == AT_LEVEL


def test_the_far_marks_are_scaled_for_the_rewriter_with_the_rest_of_the_budget():
    aimed = Budget().for_rewriter()
    assert aimed.far_rate == 5.95 and aimed.far_stretch == WindowCap(50, 7.65)
