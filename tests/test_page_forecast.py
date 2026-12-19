"""Per-page outcomes and the chronological forecast of completed pages."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from leveler.learner.current_strength import fit_strength_learner
from leveler.learner.event_replay import READING, occasions
from leveler.learner.features import WordFeatureSource
from leveler.learner.observations import FollowUp, Observation
from leveler.learner.page_forecast import forecast_pages
from leveler.learner.page_forecast_report import format_page_report
from leveler.learner.reading_events import BOOK, ReadingEvent
from leveler.learner.reading_evidence import (
    CHECKS_UNRECORDED,
    ResolvedSpan,
    align_occurrences,
    evidence_outcome,
    page_views,
    reading_evidence,
    unit_outcomes,
)
from leveler.learner.rolling_origin import (
    book_texts,
    causal_forecasts,
    fits_at_presents,
    reading_occasions,
)
from reading_snapshots import page_snapshot_fields, word_per_token_resolver

START = datetime(2026, 12, 1, tzinfo=UTC)


def page_events(
    lemmas: dict[str, str], at: datetime, marks=(), start: int = 0, chapter: int = 0
) -> list[ReadingEvent]:
    """A completed page view of `lemmas` (page groups `start` on), with (kind, word id) marks
    before it is advanced."""
    common = dict(
        visit=uuid4(),
        page_view=uuid4(),
        chapter=chapter,
        version="a" * 16,
        start=start,
        end=start + len(lemmas),
    )
    events = [
        ReadingEvent(
            id=uuid4(),
            time=at,
            elapsed_ms=0,
            kind="shown",
            baseline=dict.fromkeys(lemmas),
            **page_snapshot_fields(lemmas),
            **common,
        )
    ]
    for number, (kind, word) in enumerate(marks, start=1):
        events.append(
            ReadingEvent(
                id=uuid4(),
                time=at + timedelta(seconds=number),
                elapsed_ms=number * 1000,
                kind=kind,
                word=word,
                **common,
            )
        )
    events.append(
        ReadingEvent(
            id=uuid4(),
            time=at + timedelta(minutes=1),
            elapsed_ms=60_000,
            kind="advance",
            **common,
        )
    )
    return events


def merged(book: str, context_text: str) -> list[ResolvedSpan]:
    """The current analysis reads the stored "이 병" as one word."""
    return [ResolvedSpan(0, len(context_text), "이병")]


def test_stored_occurrences_in_one_current_unit_are_one_sighting_tapped_if_any_was():
    events = page_events({"0:0": "이", "0:2": "병"}, START, [("tap", "0:2")])
    (view,) = page_views(events)
    outcomes = unit_outcomes(view, align_occurrences(view.shown, merged("", "이 병")))
    assert [(o.word_ids, o.unit.lemma, o.tapped) for o in outcomes] == [
        (("0:0", "0:2"), "이병", True)
    ]
    assert [(e.word, e.outcome) for e in reading_evidence(events, merged)] == [("이병", "tap")]


def test_an_undone_tap_is_a_misclick_and_a_check_is_its_own_outcome():
    events = page_events({"0:0": "이", "0:2": "병"}, START, [("tap", "0:0"), ("undo", "0:0")])
    assert [item.outcome for item in reading_evidence(events, merged)] == ["no_tap"]
    events = page_events({"0:0": "이", "0:2": "병"}, START, [("tap", "0:0"), ("check", "0:0")])
    assert [item.outcome for item in reading_evidence(events, merged)] == ["check"]


def quiz(word: str, answer: str, at: datetime) -> Observation:
    return Observation(
        id=f"{word}-{at.isoformat()}",
        time=at.isoformat(),
        source="synthetic",
        kind="vocabulary_answer",
        word=word,
        part_of_speech=None,
        is_real_word=True,
        answer_scale="know_familiar_new",
        answer=answer,
        response_ms=None,
        purpose="general",
        selection=None,
        follow_up=FollowUp.none(),
        screen_times=None,
    )


def test_a_page_is_forecast_from_evidence_known_before_it_was_shown(lexicon):
    words = sorted(lexicon.by_lemma)[:6]
    quizzes = [
        quiz(word, "know" if index % 2 else "new", START - timedelta(days=1))
        for index, word in enumerate(words)
    ]
    first = {f"0:{3 * index}": word for index, word in enumerate(words[:3])}
    # the same section's next page: its word ids go on where the first page's stop
    second = {f"0:{3 * index}": word for index, word in enumerate(words[2:5], start=3)}
    third = {f"0:{3 * index}": word for index, word in enumerate(words[2:5])}
    events = (
        page_events(first, START, [("tap", "0:0"), ("tap", "0:3"), ("check", "0:3")])
        + page_events(second, START + timedelta(hours=1), start=3)
        + page_events(third, START + timedelta(hours=2), chapter=1)
    )
    pages = forecast_pages(
        events, quizzes, word_per_token_resolver, WordFeatureSource(lexicon, {}), BOOK
    )
    # Each page is forecast at its own page turn: it knows the pages completed before it.
    assert [page.book_reading for page in pages] == [0, 3, 6]
    assert [page.training_quiz for page in pages] == [6, 6, 6]
    assert [[o.outcome for o in page.occurrences] for page in pages] == [
        ["tap", "check", "no_tap"],
        ["no_tap", "no_tap", "no_tap"],
        ["no_tap", "no_tap", "no_tap"],
    ]
    # the forecast is three-way; the gloss-opening chance is lookups plus checks
    for occurrence in (o for page in pages for o in page.occurrences):
        assert occurrence.forecast_tap > 0 and occurrence.forecast_check > 0
        assert occurrence.forecast_gloss_opened == pytest.approx(
            occurrence.forecast_tap + occurrence.forecast_check
        )
        assert occurrence.forecast_gloss_opened < 1
    report = format_page_report(pages, BOOK)
    assert "9 content occurrences, 1 lookups and 1 checks" in report
    assert "| Lookups | Forecast lookups | Checks | Forecast checks |" in report
    # Every occurrence ahead of a page turn, up to SECTIONS_AHEAD sections on, is a pair; its
    # repeat count counts the lemma's uses within one section's length before it, read or not.
    texts = book_texts(events, word_per_token_resolver)
    all_occasions = [*occasions([], quizzes), *reading_occasions(texts)]
    # every reading outcome is evidence at its own repeat count
    assert sorted(
        (o.word, o.repeat_count) for o in all_occasions if o.channel == READING
    ) == sorted(
        [
            *((word, 0) for word in words[:3]),
            (words[2], 1),
            *((word, 0) for word in words[3:5]),
            (words[2], 2),
            (words[3], 1),
            (words[4], 1),
        ]
    )
    fits = fits_at_presents(
        texts,
        all_occasions,
        lambda training, warm: fit_strength_learner(WordFeatureSource(lexicon, {}), training),
    )
    by_present = {}
    for row, count in enumerate(fits.counts):
        present = fits.presents[fits.present_index[row]]
        by_present.setdefault(present.page, []).append((fits.occurrence(row).unit.lemma, count))
    assert (
        by_present[0]
        == [
            *((word, 0) for word in words[:3]),
            (words[2], 1),  # met on page 0
            *((word, 0) for word in words[3:5]),
            (words[2], 2),
            (words[3], 1),
            (words[4], 1),
        ]
    )
    assert by_present[1][0] == (words[2], 1)  # page 0 is read: it counts all the same
    # causal: each present's pairs are forecast by the fit made on the evidence before it
    forecasts = causal_forecasts(fits)
    last = fits.presents[-1]
    known = [o for o in all_occasions if o.available_at < last.at]
    expected = fit_strength_learner(WordFeatureSource(lexicon, {}), known).unit_outcomes(
        [words[2]], [2], BOOK
    )
    final = next(f for f in forecasts if f.present == last and f.occurrence.unit.lemma == words[2])
    assert final.tap == pytest.approx(expected[0, 0], abs=1e-4)


def test_taps_count_from_every_view_of_the_page_until_another_chapter_is_started():
    lemmas = {"0:0": "이", "0:2": "병"}

    def view(at, marks, chapter=0, completed=True):
        events = page_events(lemmas, at, marks, chapter=chapter)
        return events if completed else events[:-1]

    def mark(view_events, kind, word, at):
        common = {
            key: getattr(view_events[0], key)
            for key in ("visit", "page_view", "chapter", "version", "start", "end")
        }
        elapsed = (at - view_events[0].time).total_seconds() * 1000
        return ReadingEvent(id=uuid4(), time=at, elapsed_ms=elapsed, kind=kind, word=word, **common)

    hour = timedelta(hours=1)
    before = view(START, [("tap", "0:0")], completed=False)  # left before turning the page
    finished = view(START + hour, [])
    back = view(START + 2 * hour, [], completed=False)  # went back to check after reading on
    back.append(mark(back, "tap", "0:2", START + 2 * hour + timedelta(seconds=5)))
    other_chapter = view(START + 3 * hour, [], chapter=1)
    late = view(START + 4 * hour, [], completed=False)  # a re-read after the next chapter
    late.append(mark(late, "tap", "0:0", START + 4 * hour + timedelta(seconds=5)))
    events = before + finished + back + other_chapter + late
    evidence = [
        (item.word, item.outcome, item.chapter)
        for item in reading_evidence(events, word_per_token_resolver)
    ]
    assert sorted(evidence) == [
        ("병", "no_tap", 1),
        ("병", "tap", 0),  # tapped when going back after finishing the page
        ("이", "no_tap", 1),
        ("이", "tap", 0),  # tapped on a view left before the page was finished
    ]  # the re-read tap after chapter 1 was started does not count


def test_a_word_looked_up_only_as_part_of_a_grammar_point_is_no_evidence():
    events = page_events({"0:0": "이", "0:2": "병"}, START, [("tap", "0:2")])
    tap = events[1]
    events[1] = ReadingEvent(**{**tap.model_dump(), "construction": ["0:0", "0:2"]})
    evidence = reading_evidence(events, word_per_token_resolver)
    assert [(item.word, item.outcome) for item in evidence] == [("병", "tap")]


def test_a_tap_made_while_checks_could_not_be_recorded_is_an_opening_of_unknown_kind():
    start, end = CHECKS_UNRECORDED
    assert evidence_outcome("tap", start - timedelta(seconds=1)) == "tap"
    assert evidence_outcome("tap", start) == "opened"
    assert evidence_outcome("tap", end - timedelta(seconds=1)) == "opened"
    assert evidence_outcome("tap", end) == "tap"
    assert evidence_outcome("check", start) == "check"
    assert evidence_outcome("no_tap", start) == "no_tap"
