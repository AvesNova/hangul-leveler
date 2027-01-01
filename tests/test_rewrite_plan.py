"""The vocabulary plan: which hard words of a section code keeps, introduces or leaves to the
rewriter, with a made-up learner model."""

from collections import Counter
from fractions import Fraction
from math import exp
from types import SimpleNamespace

import pytest

from leveler.rewrite.difficulty import NOT_READ, Band, Budget, SectionScorer
from leveler.rewrite.plan import (
    BOOK,
    FREE,
    INTRODUCED,
    KEPT,
    REPLACE,
    BookWords,
    PlanSettings,
    plan_report,
    plan_sections,
)
from leveler.rewrite.sections import Chapter, Section
from leveler.text import tags
from names_in_text import resolved_name

# Tap chance per word at repeat count 0; every use before it halves it.
TAP = {"쉬운": 0.02, "자주": 0.6, "드문": 0.6, "흔한": 0.6, "민지": 0.4}
NAME_MARK = "님"
FIRST = "쉬운 자주 드문 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
SECOND = "쉬운 자주 흔한 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
LATER = " ".join(["자주 흔한 쉬운 쉬운 쉬운"] * 4)


def _settings(**changes) -> PlanSettings:
    """Plan settings for the tests' books of a few dozen eojeol, where every word passes the
    default book-word rate (uses per 10,000 eojeol): no book words unless a test asks."""
    return PlanSettings(**{"book_word_rate": float("inf"), "keep_scale_eojeol": 100.0, **changes})


def _scorer(read_share=lambda section: NOT_READ) -> SectionScorer:
    """Every eojeol is one unit whose lemma is the eojeol itself: a name of the book if it ends in
    NAME_MARK (the lemma is without it), else a content unit."""

    def analyse(paragraphs):
        analysed = []
        for paragraph in paragraphs:
            units, start = [], 0
            for word in paragraph.split():
                start = paragraph.index(word, start)
                if word.endswith(NAME_MARK):
                    kind, resolved = tags.KIND_NAME, resolved_name(word.removesuffix(NAME_MARK))
                else:
                    morph = SimpleNamespace(end=start + len(word))
                    kind, resolved = (
                        tags.KIND_CONTENT,
                        SimpleNamespace(
                            lemma=word,
                            word=word,
                            rank=100,
                            unit=SimpleNamespace(morphs=(morph,)),
                        ),
                    )
                units.append(SimpleNamespace(start=start, kind=kind, resolved=resolved))
                start += len(word)
            analysed.append(units)
        return analysed

    def forecast_reading(before, units):
        seen = Counter(placed.unit.word for placed in before)
        no_tap = []
        for placed in units:
            no_tap.append(1 - TAP[placed.unit.lemma] / 2 ** seen[placed.unit.word])
            seen[placed.unit.word] += 1
        return no_tap

    return SectionScorer("book", analyse, forecast_reading, read_share)


def _plans(settings: PlanSettings):
    chapters = [Chapter("one", [FIRST, SECOND], ()), Chapter("two", [LATER], ())]
    sections = [Section(0, "one", 1, 2, (FIRST,)), Section(0, "one", 2, 2, (SECOND,))]
    scorer = _scorer()
    # a budget of 10 expected taps per 100 eojeol: one tap for a section of ten eojeol
    budget = Budget(target=Band(10.0, 10.0, ()))
    return plan_sections(scorer, BookWords(scorer, chapters), sections, {}, budget, settings)


def _groups(plan) -> dict[str, str]:
    return {word.lemma: word.group for word in plan.words}


def test_book_words_count_appearances_from_a_position():
    book = BookWords(_scorer(), [Chapter("one", [FIRST, SECOND], ()), Chapter("two", [LATER], ())])
    assert book.chapter_starts == [0, 20]
    assert book.count("자주", 0) == 6
    assert book.count("자주", 10) == 5  # from the second paragraph on
    assert book.count("드문", 10) == 0


def test_book_words_discount_appearances_by_their_distance_ahead():
    book = BookWords(_scorer(), [Chapter("one", [FIRST, SECOND], ()), Chapter("two", [LATER], ())])
    # 자주 appears at eojeol 0 and 10 and four times at 20 (a paragraph counts at its start)
    assert round(book.discounted("자주", 0, 10.0), 9) == round(1 + exp(-1) + 4 * exp(-2), 9)
    assert round(book.discounted("자주", 10, 10.0), 9) == round(1 + 4 * exp(-1), 9)
    assert book.discounted("자주", 20, 10.0) == 4.0  # the ones at the start itself count in full
    assert book.discounted("자주", 30, 10.0) == 0.0
    assert book.discounted("없는", 0, 10.0) == 0.0


def test_a_recurring_word_is_introduced_and_a_one_off_left_to_the_rewriter():
    first, second = _plans(_settings(introduction_share=1.0, least_keep_value=3.0))
    # 자주 comes back five more times, close by; 드문 never does
    assert _groups(first) == {"쉬운": FREE, "자주": INTRODUCED, "드문": REPLACE}
    introduced = first.group(INTRODUCED)[0]
    assert (introduced.in_section, introduced.in_book) == (1, 6)
    assert round(introduced.keep_value, 6) == round(1 + exp(-0.1) + 4 * exp(-0.2), 6)
    assert introduced.keep_cost == 0.6


def test_an_introduced_word_stays_kept_and_gets_cheaper():
    first, second = _plans(_settings(introduction_share=1.0, least_keep_value=3.0))
    groups = _groups(second)
    assert groups["자주"] == KEPT
    kept = second.group(KEPT)[0]
    # its second meeting: the appearance in the first section counts as met
    assert round(kept.tap_chance, 6) == 0.3
    # the cheaper kept word leaves room to introduce 흔한, which also recurs
    assert groups["흔한"] == INTRODUCED


def test_no_introduction_fits_a_spent_budget():
    first, _ = _plans(_settings(introduction_share=0.5, least_keep_value=3.0))
    # half of what the free words leave (under 0.5 expected taps) cannot pay for 자주 (0.6)
    assert _groups(first)["자주"] == REPLACE


def test_a_word_the_whole_book_uses_often_stays_whatever_the_budget_pays_for():
    # uses per 10,000 eojeol of the 40-eojeol book: 자주 1,500 (6 uses), 흔한 1,250, 드문 250
    first, second = _plans(_settings(introduction_share=0.5, book_word_rate=1400.0))
    assert _groups(first) == {"쉬운": FREE, "자주": BOOK, "드문": REPLACE}
    groups = _groups(second)
    assert groups["자주"] == BOOK
    # as planned it was met in the first section, so it costs half here
    assert round(second.group(BOOK)[0].tap_chance, 6) == 0.3
    # and its cost comes off the budget before any introduction: none is left for 흔한
    assert groups["흔한"] == REPLACE
    assert "book: 1 words" in plan_report([first, second])


def test_report_lists_each_group():
    report = plan_report(_plans(_settings(introduction_share=1.0)))
    assert "introduced: 1 words" in report
    assert "자주 (자주): tap 60%" in report


def test_a_section_is_planned_after_the_text_before_it_as_written_or_planned():
    scorer = _scorer()
    chapters = [Chapter("one", [FIRST, SECOND], ()), Chapter("two", [SECOND], ())]
    sections = [
        Section(0, "one", 1, 2, (FIRST,)),
        Section(0, "one", 2, 2, (SECOND,)),
        Section(1, "two", 1, 1, (SECOND,)),
    ]
    budget = Budget(target=Band(10.0, 10.0, ()))
    # the first section is already written, and its retelling uses 흔한 twice
    written = {sections[0].id: ["쉬운 흔한 쉬운 흔한"]}

    first, second, next_chapter = plan_sections(
        scorer,
        BookWords(scorer, chapters),
        sections,
        written,
        budget,
        _settings(introduction_share=1.0, keep_scale_eojeol=1e9, least_keep_value=2.9),
    )

    def placed(plan):
        return [(unit.unit.lemma, unit.eojeol) for unit in plan.units_before]

    assert first.units_before == ()
    # the second section is scored after the first as written, not as planned, placed before it
    assert placed(second) == [("쉬운", -4), ("흔한", -3), ("쉬운", -2), ("흔한", -1)]
    assert round({word.lemma: word.tap_chance for word in second.words}["흔한"], 6) == 0.15
    assert second.source_taps == scorer.difficulty((SECOND,), second.units_before).expected_taps
    # the next chapter counts both, whatever the chapter: the first as written, the second as
    # planned (its kept words, where its source has them)
    assert placed(next_chapter)[:4] == [(lemma, at - 10) for lemma, at in placed(second)]
    assert len(next_chapter.units_before) > 4


def test_a_section_read_already_is_planned_on_and_scored_after_as_read():
    sections = [Section(0, "one", 1, 2, (FIRST,)), Section(0, "one", 2, 2, (SECOND,))]
    chapters = [Chapter("one", [FIRST, SECOND], ())]
    shares = {sections[0].id: Fraction(1), sections[1].id: Fraction(1, 2)}
    scorer, scored = _scorer(shares.__getitem__), []
    forecast = scorer.forecast_reading
    scorer.forecast_reading = lambda before, units: scored.append(units) or forecast(before, units)
    # the first as written, in as many eojeol
    _, second = plan_sections(
        scorer, BookWords(scorer, chapters), sections, {sections[0].id: [FIRST]}
    )
    assert [[unit.read for unit in units] for units in scored] == [
        [True] * 10,
        [True] * 5 + [False] * 5,
    ]
    assert second.units_before and all(unit.read for unit in second.units_before)


def test_a_word_that_recurs_only_far_ahead_is_not_introduced():
    # the same appearances, discounted so hard that 자주 is worth 1 + exp(-2) + 4 exp(-4) = 1.2
    first, second = _plans(_settings(introduction_share=1.0, keep_scale_eojeol=5.0))
    assert _groups(first)["자주"] == REPLACE
    assert not first.group(INTRODUCED) and not second.group(KEPT)


def test_a_kept_word_is_replaced_where_it_no_longer_recurs_enough():
    # with a scale of 100, 자주 is worth 1 + e^-0.1 + 4 e^-0.2 = 5.18 in the first section and
    # 1 + 4 e^-0.1 = 4.62 in the second
    first, second = _plans(_settings(introduction_share=1.0, least_keep_value=5.0, free_tap=0.2))
    assert _groups(first)["자주"] == INTRODUCED and _groups(second)["자주"] == REPLACE


def test_the_books_names_are_paid_first_and_are_no_words_of_the_plan():
    """A name stays: its expected taps leave the budget before any new word is paid for, and no
    group, and so no prompt, holds it, also when an ordinary word is spelled like it."""
    first = "민지님 자주님 자주 드문 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
    second = "민지님 자주 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"

    def plans(*texts, target=20.0):
        scorer = _scorer()
        sections = [Section(0, "one", n, len(texts), (text,)) for n, text in enumerate(texts, 1)]
        return plan_sections(
            scorer,
            BookWords(scorer, [Chapter("one", list(texts), ())]),
            sections,
            {},
            Budget(target=Band(target, target, ())),
            _settings(introduction_share=1.0, least_keep_value=1.5),
        )

    with_names, later = plans(first, second)
    assert with_names.own_word_taps == pytest.approx(0.4 + 0.6)
    assert _groups(with_names) == {"쉬운": FREE, "자주": INTRODUCED, "드문": REPLACE}
    (introduced,) = with_names.group(INTRODUCED)
    assert (introduced.in_section, introduced.keep_cost) == (1, 0.6)  # the name is another word
    assert with_names.planned_taps == pytest.approx(1.0 + 0.6 + with_names.taps(FREE))
    assert "= names 1.0 + free" in plan_report([with_names])
    # met in the section before as planned, where names stay: cheaper, as a kept word is
    assert later.own_word_taps == pytest.approx(0.2)
    # the budget that pays for 자주 beside the free words does not when the names took their part
    without = first.replace("민지님 자주님", "쉬운 쉬운")
    assert _groups(plans(without, second, target=8.0)[0])["자주"] == INTRODUCED
    assert _groups(plans(first, second, target=8.0)[0])["자주"] == REPLACE
