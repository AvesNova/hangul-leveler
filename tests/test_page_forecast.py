"""Per-page outcomes and the chronological forecast of completed pages."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from leveler.learner.features import WordFeatureSource
from leveler.learner.observations import FollowUp, Observation
from leveler.learner.page_forecast import forecast_pages
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import (
    ResolvedSpan,
    align_occurrences,
    page_views,
    reading_evidence,
    unit_outcomes,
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
        end=start + 2,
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


def test_an_undone_tap_on_any_part_leaves_an_untapped_unit_without_evidence():
    events = page_events({"0:0": "이", "0:2": "병"}, START, [("tap", "0:0"), ("undo", "0:0")])
    assert reading_evidence(events, merged) == []


def quiz(word: str, answer: str, at: datetime) -> Observation:
    return Observation(
        id=f"{word}-{at.isoformat()}",
        time=at.isoformat(),
        source="synthetic",
        kind="vocabulary_answer",
        word=word,
        part_of_speech=None,
        is_real_word=True,
        answer=answer,
        response_ms=None,
        purpose="general",
        selection=None,
        follow_up=FollowUp.none(),
        screen_times=None,
    )


def test_a_chapter_is_forecast_from_evidence_completed_before_it_started(lexicon):
    words = sorted(lexicon.by_lemma)[:6]
    quizzes = [
        quiz(word, "know" if index % 2 else "new", START - timedelta(days=1))
        for index, word in enumerate(words)
    ]
    first = {f"0:{3 * index}": word for index, word in enumerate(words[:3])}
    second = {f"0:{3 * index}": word for index, word in enumerate(words[2:5])}
    third = {f"0:{3 * index}": word for index, word in enumerate(words[2:5])}
    events = (
        page_events(first, START, [("tap", "0:0")])
        + page_events(second, START + timedelta(hours=1), start=2)
        + page_events(third, START + timedelta(hours=2), chapter=1)
    )
    pages = forecast_pages(events, quizzes, word_per_token_resolver, WordFeatureSource(lexicon, {}))
    # Pages 1 and 2 share chapter 0: both are forecast before its first page; chapter 1 knows both.
    assert [page.training_reading for page in pages] == [0, 0, 6]
    assert [page.training_quiz for page in pages] == [6, 6, 6]
    assert [[o.tapped for o in page.occurrences] for page in pages] == [
        [True, False, False],
        [False, False, False],
        [False, False, False],
    ]
    evidence = reading_evidence(events, word_per_token_resolver)
    appearances = {(item.chapter, item.word): item.appearance for item in evidence}
    assert appearances[0, words[2]] == 1  # second appearance in chapter 0
    assert appearances[1, words[2]] == 0  # a new chapter starts the count again
    assert {item.window_start for item in evidence if item.chapter == 0} == {START}
