"""What `leveler study` prints: the running checks of the study blocks, bare fronts against phrases,
and the replay of a block."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime

from leveler.app.reader import Reader
from leveler.app.settings import AppSettings
from leveler.app.study_logs import StudyLogs
from leveler.app.study_replay import replay_block
from leveler.app.word_fronts import WordFronts
from leveler.learner.reading_evidence import page_alignment
from leveler.study.checks import (
    LEAST_REVIEWS,
    RECALL_DAYS,
    USUAL_RECALL,
    Comparison,
    PageRead,
    meetings_of_chosen_words,
    recall_at_review,
    seconds_per_taught_word,
    tests_failed,
)
from leveler.study.front_checks import (
    LEAST_WORDS,
    FrontComparison,
    Range,
    both_kinds_could_come,
    compare_fronts,
    items_with_drawn_front,
    one_over_chance,
    phrase_tests_by_sense,
)
from leveler.study.fronts import BARE, PHRASE, Sense
from leveler.study.state import (
    ACTION_REVIEW,
    ACTION_TEACH,
    ACTION_TEST,
    Item,
    StudyState,
)
from leveler.study.word_memory import Step


def pages_read(reader: Reader, logs: StudyLogs, now: datetime) -> list[PageRead]:
    """The pages read for the first time up to `now`, by time, with the words met on each."""
    pages = []
    for view in logs.reading(now).views:
        if view.first_reading and view.completed_at <= now:
            alignment = page_alignment(view.shown, reader.units_of_shown_page)
            pages.append(
                PageRead(
                    view.shown.book,
                    view.completed_at,
                    view.counted_groups,
                    tuple(
                        word for id_, word in alignment.words.items() if id_ in view.counted_words
                    ),
                )
            )
    return sorted(pages, key=lambda page: page.completed_at)


def _line(name: str, comparison: Comparison, unit: str, cases: str) -> str:
    if not comparison.count:
        return f"{name}: no {cases} yet"
    return (
        f"{name}: {comparison.happened:.2f} {unit} (standard error "
        f"{comparison.standard_error:.2f}), forecast {comparison.forecast:.2f}; "
        f"{comparison.count} {cases}"
    )


def checks_report(
    state: StudyState, steps: Mapping[str, Step], pages: list[PageRead], now: datetime
) -> str:
    recall = recall_at_review(state, steps, now)
    low, high = USUAL_RECALL
    lines = [
        _line("tests of the best words", tests_failed(state, False), "of them failed", "tests"),
        _line("tests of random words", tests_failed(state, True), "of them failed", "tests"),
        _line(
            "taught words, first seven days",
            seconds_per_taught_word(state, now),
            "seconds a word",
            "words followed for a week",
        ),
        _line(
            "chosen words in the pages read since",
            meetings_of_chosen_words(state, pages),
            "meetings a word",
            "words with pages read after the choice",
        ),
        _line(f"recall at review, last {RECALL_DAYS:g} days", recall.reviews, "passed", "reviews"),
    ]
    if recall.outside_usual:
        lines.append(f"  FLAG: the recall lies outside {low:.2f} to {high:.2f}")
    elif recall.reviews.count < LEAST_REVIEWS:
        lines.append(f"  under {LEAST_REVIEWS} reviews: too few to flag")
    return "\n".join(lines)


def print_checks() -> None:
    reader, now = Reader(AppSettings()), datetime.now(UTC)
    logs = StudyLogs(reader)
    pages, steps = pages_read(reader, logs, now), logs.memories(now).steps
    print(checks_report(logs.cards(now).state, steps, pages, now))


FRONT_ROWS = (
    ("tests", ACTION_TEST),
    ("first cards", ACTION_TEACH),
    ("first reviews of a day", ACTION_REVIEW),
)


def _range(value: Range, digits: int) -> str:
    if value.low is None:
        return f"{value.mean:.{digits}f} (under {LEAST_WORDS} words: no range)"
    return f"{value.mean:.{digits}f} [{value.low:.{digits}f}, {value.high:.{digits}f}]"


def _front_lines(name: str, comparison: FrontComparison, with_difference: bool) -> list[str]:
    lines = [f"  {name}"]
    for kind, result in ((BARE, comparison.bare), (PHRASE, comparison.phrase)):
        if result is None:
            lines.append(f"    {kind:<7} none yet")
            continue
        lines.append(
            f"    {kind:<7} {result.items} items of {result.words} words: "
            f"{_range(result.seconds, 1)} s an item, {_range(result.passed, 2)} passed"
        )
    if with_difference and comparison.more_seconds is not None:
        lines.append(
            f"    phrase - bare: {_range(comparison.more_seconds, 1)} s, "
            f"{_range(comparison.more_passed, 2)} passed"
        )
    return lines


def _sense_lines(items: list[Item], first_sense: Callable[[str], Sense | None]) -> list[str]:
    lines = [
        "Front-only tests with a phrase, by the sense the phrase uses. Observational: no coin "
        "decided the sense, so the words of the two rows differ",
    ]
    names = ("first-listed sense", "another sense")
    for name, tests in zip(names, phrase_tests_by_sense(items, first_sense), strict=True):
        result = "none yet"
        if tests.tests:
            result = (
                f"{tests.failed} of {tests.tests} tests failed, share "
                f"{tests.failed / tests.tests:.2f} ({tests.words} words)"
            )
        lines.append(f"    {name:<18} {result}")
    return lines


def fronts_report(state: StudyState, first_sense: Callable[[str], Sense | None]) -> str:
    """Seconds per item and share passed by the kind of front (`study/front_checks.py`): first the
    fair comparison, with the difference; then the other answers, with why they are none; last the
    tests by the sense of their phrase. `first_sense`: the first-listed one of a word."""
    items = items_with_drawn_front(state)
    left_out = len(state.answered()) - len(items)
    fair = [item for item in items if both_kinds_could_come(item)]
    kept = [item for item in items if not item.shown["front"]["first_in_span"]]
    one_kind = [
        item
        for item in items
        if item.shown["front"]["first_in_span"] and not both_kinds_could_come(item)
    ]
    lines = [
        "Seconds are counted seconds (at most 60 an item). In brackets: 95% ranges over words.",
        f"{len(items)} answers with a drawn front; {left_out} older ones are left out.",
        "A fair comparison: the front was drawn for this very showing and both kinds could come; "
        "each answer is weighted by one over the chance of its kind",
    ]
    for name, action in FRONT_ROWS:
        of_action = [item for item in fair if item.action == action]
        lines += _front_lines(
            name, compare_fronts(of_action, one_over_chance), with_difference=True
        )
    for title, group, rows in (
        (
            "Not comparable: the kind of front was kept from earlier in the study day (before data "
            "format 19: in the block), and the word came again because of its answer to that kind",
            kept,
            (
                ("first cards, after a failed test", ACTION_TEACH),
                ("cards shown again", ACTION_REVIEW),
            ),
        ),
        (
            "Not comparable: one kind alone could come, so the words differ (one with homonyms "
            "gets a phrase when one fits; a word without a fitting phrase stands bare; of a word "
            "with few fronts those shown lately are left out)",
            one_kind,
            FRONT_ROWS,
        ),
    ):
        lines.append(title)
        for name, action in rows:
            of_action = [item for item in group if item.action == action]
            lines += _front_lines(name, compare_fronts(of_action), with_difference=False)
    lines += _sense_lines(items, first_sense)
    return "\n".join(lines)


def print_fronts() -> None:
    reader = Reader(AppSettings())
    print(fronts_report(StudyState.from_log(reader.study_log), WordFronts(reader).first_sense))


def print_replay(block: str) -> None:
    choices = replay_block(Reader(AppSettings()), block)
    different = [choice for choice in choices if not choice.same]
    print(f"{len(choices) - len(different)} of {len(choices)} choices come out the same")
    for choice in different:
        reasons = [
            reason
            for reason, holds in (
                ("the learner fit is not kept", not choice.fit_kept),
                ("the texts have changed", not choice.same_texts),
                ("the evidence about words is not the same", not choice.same_evidence),
                ("the dictionary tables or the lexicon have changed", not choice.same_tables),
            )
            if holds
        ]
        print(f"  {choice.number}: {choice.logged} -> {choice.replayed} {'; '.join(reasons)}")
