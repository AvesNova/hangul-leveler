"""The vocabulary plan: which hard words of a section code keeps, introduces or leaves to the
rewriter, with a made-up learner model."""

from types import SimpleNamespace

from leveler.rewrite.difficulty import Band, Budget, SectionScorer
from leveler.rewrite.plan import (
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

# First-meeting tap chance per word; every later appearance in a window halves it.
TAP = {"쉬운": 0.02, "자주": 0.6, "드문": 0.6, "흔한": 0.6}
FIRST = "쉬운 자주 드문 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
SECOND = "쉬운 자주 흔한 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운 쉬운"
LATER = " ".join(["자주 흔한 쉬운 쉬운 쉬운"] * 4)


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

    def window_reading(units):
        seen: dict[str, int] = {}
        no_tap = []
        for unit in units:
            no_tap.append(1 - TAP[unit.lemma] / 2 ** seen.get(unit.lemma, 0))
            seen[unit.lemma] = seen.get(unit.lemma, 0) + 1
        return no_tap

    return SectionScorer(analyse, window_reading)


def _plans(settings: PlanSettings):
    chapters = [Chapter("one", [FIRST, SECOND], ()), Chapter("two", [LATER], ())]
    sections = [Section(0, "one", 1, 2, (FIRST,)), Section(0, "one", 2, 2, (SECOND,))]
    scorer = _scorer()
    # a budget of 10 expected taps per 100 eojeol: one tap for a section of ten eojeol
    budget = Budget(target=Band(10.0, 10.0, ()))
    return plan_sections(scorer, BookWords(scorer, chapters), sections, budget, settings)


def _groups(plan) -> dict[str, str]:
    return {word.lemma: word.group for word in plan.words}


def test_book_words_count_appearances_from_a_position():
    book = BookWords(_scorer(), [Chapter("one", [FIRST, SECOND], ()), Chapter("two", [LATER], ())])
    assert book.chapter_starts == [0, 20]
    assert book.count("자주", 0) == 6
    assert book.count("자주", 10) == 5  # from the second paragraph on
    assert book.count("자주", 0, 20) == 2
    assert book.count("드문", 10) == 0


def test_a_recurring_word_is_introduced_and_a_one_off_left_to_the_rewriter():
    first, second = _plans(PlanSettings(introduction_share=1.0, least_keep_value=3.0))
    # 자주 comes back five more times; 드문 never does
    assert _groups(first) == {"쉬운": FREE, "자주": INTRODUCED, "드문": REPLACE}
    introduced = first.group(INTRODUCED)[0]
    assert (introduced.in_section, introduced.near, introduced.in_book) == (1, 6, 6)
    assert introduced.keep_cost == 0.6


def test_an_introduced_word_stays_kept_and_gets_cheaper():
    first, second = _plans(PlanSettings(introduction_share=1.0, least_keep_value=3.0))
    groups = _groups(second)
    assert groups["자주"] == KEPT
    kept = second.group(KEPT)[0]
    # its second meeting: the appearance in the first section counts as met
    assert round(kept.tap_chance, 6) == 0.3
    # the cheaper kept word leaves room to introduce 흔한, which also recurs
    assert groups["흔한"] == INTRODUCED


def test_no_introduction_fits_a_spent_budget():
    first, _ = _plans(PlanSettings(introduction_share=0.5, least_keep_value=3.0))
    # half of what the free words leave (under 0.5 expected taps) cannot pay for 자주 (0.6)
    assert _groups(first)["자주"] == REPLACE


def test_a_cap_on_new_words_stops_introductions_the_budget_would_pay_for():
    first, second = _plans(PlanSettings(introduction_share=1.0, most_new_words=0))
    assert _groups(first)["자주"] == REPLACE
    assert not second.group(INTRODUCED)


def test_report_lists_each_group():
    report = plan_report(_plans(PlanSettings(introduction_share=1.0)))
    assert "introduced: 1 words" in report
    assert "자주 (자주): tap 60%" in report
