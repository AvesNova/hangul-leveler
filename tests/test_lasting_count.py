"""The lasting count: the earlier meetings of a word that passed without an opening."""

from datetime import UTC, datetime, timedelta

import pytest

from leveler.learner.event_replay import GLOSSED_USE, QUIZ, READING, READING_GROUP, Occasion
from leveler.learner.lasting_count import MeetingsRead, TextRead, passed_counts
from leveler.learner.reading_evidence import ResolvedSpan
from leveler.learner.rolling_origin import (
    BookOccurrence,
    fits_at_presents,
    lasting_counts,
    reading_occasions,
)

NOON = datetime(2026, 12, 3, 12, tzinfo=UTC)


def use(word, outcome, minutes=0, book="book", place=(0, 0)):
    at = NOON + timedelta(minutes=minutes)
    emission = GLOSSED_USE if outcome == "glossed" else (READING_GROUP, outcome)
    result = None if outcome == "glossed" else outcome == "no_tap"
    return Occasion(word, READING, at, at, result, (emission,), book=book, place=place)


def test_every_meeting_in_any_book_counts_but_those_opened():
    read = TextRead.of(
        [
            use("가", "no_tap"),
            use("가", "no_tap", book="another", place=(3, 8)),
            use("가", "glossed", place=(0, 4)),  # its English was there: passed
            use("가", "tap", place=(1, 2)),
            use("가", "check", place=(1, 2)),
            use("나", "tap", place=(1, 6)),
            Occasion("다", QUIZ, NOON, NOON, True, (("first", "know"),)),  # not met in a text
        ]
    )
    assert [read.passed_so_far(word) for word in "가나다"] == [3, 0, 0]
    assert read.groups("book", 0) == {0, 4}
    assert read.groups("book", 1) == {2, 6}
    assert read.groups("another", 3) == {8}
    assert read.groups("book", 9) == read.groups("unread", 0) == read.groups(None, 0) == set()


def test_a_use_read_at_no_known_place_is_refused():
    with pytest.raises(ValueError, match="has no place"):
        TextRead.of([use("가", "no_tap", place=None)])


def test_an_opening_counts_as_passed_until_it_is_known():
    meetings = MeetingsRead()
    meetings.add("가", None)
    meetings.add("가", NOON)
    assert meetings.passed("가") == 1  # by now
    assert meetings.passed("가", NOON) == 2  # not known before noon
    assert meetings.passed("가", NOON + timedelta(seconds=1)) == 1


def test_a_use_read_is_in_the_count_of_the_text_read_and_not_counted_again():
    passed = {"가": 4}.get  # of all text read, the read uses below among them

    def counts(words, read, first=0):
        return passed_counts(words, read, lambda word: passed(word, 0), first)

    # unread text: each use counts for the later ones, on the same page too
    assert counts("가나가가", [False] * 4) == [4, 0, 5, 6]
    # the first two were read: they are among the four
    assert counts("가가가가", [True, True, False, False], first=2) == [4, 5]
    # an unread use before the last place read was skipped
    assert counts("가가가", [False, True, False], first=2) == [4]
    # several sections ahead, all uses in between count, from the first unread one on
    assert counts("가" * 12, [True] * 2 + [False] * 10, first=11) == [13]


def book_text(book, *pages):
    """The text of a book as the log shows it: per page (minute shown, minute the outcomes were
    known, "word outcome" pairs)."""
    text = []
    for number, (shown, known, *uses) in enumerate(pages):
        for place, (word, outcome) in enumerate(pair.split() for pair in uses):
            at = NOON + timedelta(minutes=known)
            group = 10 * number + 2 * place
            text.append(
                BookOccurrence(
                    book=book,
                    section=0,
                    page=number,
                    shown_at=NOON + timedelta(minutes=shown),
                    available_at=at,
                    outcome_at=at,
                    unit=ResolvedSpan.unresolved(0, 1, word),
                    outcome=outcome,
                    word_ids=(),
                    surface=word,
                    logged_tap=None,
                    groups=(10 * number, 10 * number + 10),
                    group=group,
                    eojeol=group,
                )
            )
    return text


TEXTS = {
    "book": book_text(
        "book",
        (0, 1, "가 tap", "가 no_tap", "가 glossed", "가 no_tap"),
        (1, 3, "가 check"),  # shown at the moment the lookup became known, not after it
        (2, 3, "가 no_tap"),  # now the lookup is known; the check is not
        (9, 9, "가 no_tap", "나 no_tap"),
    ),
    "another": book_text("another", (5, 6, "가 no_tap", "나 tap")),
}


def test_an_outcome_of_the_log_is_counted_as_when_its_page_was_shown():
    counts = lasting_counts(TEXTS)
    assert counts["book"] == [
        *(0, 1, 2, 3),  # the earlier uses on the page, looked up or glossed
        4,
        4,  # five met, one of them known to have been looked up
        5,  # seven met before, in both books, two of them opened
        0,  # met once, in the other book, and looked up
    ]
    assert counts["another"] == [4, 0]  # six met, two opened, in the book read before
    evidence = reading_occasions({"book": TEXTS["book"]})
    assert [e.passed_meetings for e in evidence if e.result is None] == [2]  # the glossed use
    read = TextRead.of(reading_occasions(TEXTS))
    assert (read.passed_so_far(TEXTS["book"][0].unit.word)) == 6  # of eight, by now


def test_pages_ahead_that_were_read_before_are_not_counted_again():
    """The second page was read first, then the first, then the third."""
    texts = {
        "book": book_text(
            "book", (5, 6, "가 no_tap"), (0, 1, "가 no_tap", "가 no_tap"), (9, 9, "가 no_tap")
        )
    }
    fits = fits_at_presents(texts, reading_occasions(texts), lambda training, warm: object())
    at_first_page = [
        (fits.occurrence(row).page, count)
        for row, count in enumerate(fits.passed)
        if fits.presents[fits.present_index[row]].page == 0
    ]
    # two meetings read; the page at hand comes before them in the book and was skipped then
    assert at_first_page == [(0, 2), (2, 2)]


def test_the_forecasts_ahead_of_a_page_turn_count_what_was_read_then_and_the_uses_between():
    texts = {"book": TEXTS["book"]}
    fits = fits_at_presents(texts, reading_occasions(texts), lambda training, warm: object())
    ahead = {}
    for row, count in enumerate(fits.passed):
        ahead.setdefault(fits.present_index[row], []).append(count)
    assert list(ahead.values()) == [
        [0, 1, 3, 4, 5, 6, 0],  # at the first page: every use ahead counts as passed
        [4, 5, 6, 0],
        [4, 5, 0],  # the lookup is known
        [4, 0],  # and the check
    ]
