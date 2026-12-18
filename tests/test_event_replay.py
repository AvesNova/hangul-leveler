"""Prevent future evidence and misclicks from leaking into the comparison."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from leveler.learner.chronological_check import compare, format_report
from leveler.learner.event_replay import (
    EMISSION_INDEX,
    EMISSIONS,
    QUIZ,
    READING,
    READING_GROUP,
    Occasion,
    evidence_books,
    occasions,
    replay,
    word_emission_counts,
)
from leveler.learner.features import WordFeatureSource
from leveler.learner.observations import FOUR_BUTTON_SCALE
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import ReadingEvidence, reading_evidence
from occasion_simulation import observation
from reading_snapshots import page_snapshot_fields, word_per_token_resolver

NOW = datetime(2026, 12, 3, tzinfo=UTC)


def test_reader_replay_keeps_gloss_after_a_misclick_and_waits_for_page_completion():
    visit = uuid4()
    page_view = uuid4()

    def event(kind, seconds, **fields):
        return ReadingEvent(
            id=uuid4(),
            visit=visit,
            page_view=page_view,
            book="book",
            chapter=0,
            version="a" * 16,
            time=NOW + timedelta(seconds=seconds),
            elapsed_ms=seconds * 1000,
            kind=kind,
            start=0,
            end=3,
            **fields,
        )

    shown = event(
        "shown",
        0,
        baseline={"0:0": None, "0:1": None, "0:2": None},
        **page_snapshot_fields({"0:0": "undo", "0:1": "tap", "0:2": "read"}),
    )
    tap = event("tap", 1, word="0:0")
    gloss = event("gloss", 2, word="0:0", meaning_shown=True)
    undo = event("undo", 3, word="0:0")
    second_tap = event("tap", 4, word="0:1")
    advance = event("advance", 6)

    assert [
        item.outcome for item in reading_evidence([shown, tap, gloss], word_per_token_resolver)
    ] == ["gloss"]
    evidence = reading_evidence(
        [advance, gloss, shown, undo, tap, second_tap, tap], word_per_token_resolver
    )
    # an undone tap is a misclick: no tap
    assert [(item.word, item.outcome) for item in evidence] == [
        ("undo", "gloss"),
        ("tap", "tap"),
        ("undo", "no_tap"),
        ("read", "no_tap"),
    ]
    events = occasions(evidence, [])
    scored = [event for event in events if event.result is not None]
    # dated when they happened, known once the page was completed
    assert [event.at for event in scored] == [second_tap.time, advance.time, advance.time]
    assert all(event.available_at == advance.time for event in scored)


def test_repeated_completed_views_of_a_page_count_once_but_glosses_stay():
    visit = uuid4()

    def view(minutes, *, complete=True, version="a" * 16, end=2):
        page_view = uuid4()

        def event(kind, ms, **fields):
            return ReadingEvent(
                id=uuid4(), visit=visit, page_view=page_view, book="book", chapter=0,
                version=version, time=NOW + timedelta(minutes=minutes, milliseconds=ms),
                elapsed_ms=ms, kind=kind, start=0, end=end, **fields,
            )  # fmt: skip

        events = [
            event("shown", 0, baseline={"0:0": None}, **page_snapshot_fields({"0:0": "word"})),
            event("gloss", 1, word="0:0", meaning_shown=True),
        ]
        return events + ([event("advance", 5)] if complete else [])

    def outcomes(*views):
        found = reading_evidence([e for v in views for e in v], word_per_token_resolver)
        return [item.outcome for item in found]

    assert outcomes(view(0), view(10)) == ["gloss", "no_tap", "gloss"]  # second view: gloss only
    assert outcomes(view(10), view(0)) == ["gloss", "no_tap", "gloss"]  # the earlier one is first
    assert outcomes(view(0, complete=False), view(10)) == ["gloss", "gloss", "no_tap"]
    assert outcomes(view(0), view(10, end=3)).count("no_tap") == 2  # another span: another page
    assert outcomes(view(0), view(10, version="b" * 16)).count("no_tap") == 2


def test_comparison_holds_out_later_events_and_tracks_both_history_sources(lexicon):
    events = []
    words = sorted(lexicon.by_lemma)[:8]
    for index, word in enumerate(words):
        for phase, channel in enumerate((READING, QUIZ, READING, QUIZ)):
            at = NOW + timedelta(hours=phase, seconds=index)
            outcome = bool(index % 2)
            evidence = (
                ((READING_GROUP, "no_tap" if outcome else "tap"),)
                if channel == READING
                else (("first", "know"), ("after_know", "match" if outcome else "miss"))
            )
            events.append(Occasion(word, channel, at, at + timedelta(seconds=1), outcome, evidence))
    events.sort(key=lambda event: event.at)
    assert all(row.history == "unseen" for row in replay(events)[: len(words)])
    cutoff = NOW + timedelta(hours=2)
    scores = compare(events, cutoff, WordFeatureSource(lexicon, {}))
    assert {score.model for score in scores} == {
        "direct",
        "two-class",
        "three-class",
        "three-point strength",
        "continuous strength",
        "coupled strengths",
    }
    assert len(scores) == 18
    for score in scores:
        assert len(score.rows) == len(words) * 2
        assert all(row.history == "both" for row in score.rows)
        assert all(0 < value < 1 for value in score.probabilities)
    assert "Calibration by forecast band" in format_report(scores, cutoff, [], [])


def test_reading_evidence_is_counted_per_book_slot_most_recent_book_last():
    def read(word, book, hours, outcome="tap"):
        at = NOW + timedelta(hours=hours)
        group = ((READING_GROUP, outcome),)
        return Occasion(word, READING, at, at, outcome == "no_tap", group, book=book)

    quiz = Occasion("가", QUIZ, NOW, NOW, True, (("first", "know"),))
    events = [quiz, read("가", "old", 1), read("가", "new", 3, "no_tap"), read("가", "old", 2)]
    books = evidence_books(events)
    assert books == ("old", "new")
    counts = word_emission_counts(events, books)["가"]
    assert counts.shape == (3, len(EMISSIONS))
    assert counts[0, EMISSION_INDEX["first", "know"]] == 1
    assert counts[1, EMISSION_INDEX[READING_GROUP, "tap"]] == 2
    assert counts[2, EMISSION_INDEX[READING_GROUP, "no_tap"]] == 1
    # Without books, every reading outcome is pooled into slot 0.
    assert word_emission_counts(events)["가"][0, EMISSION_INDEX[READING_GROUP, "tap"]] == 2


def test_a_check_is_its_own_reading_outcome_between_tap_and_no_tap():
    """The model's reading outcome is three-way: a check is neither read as a no-tap nor as a
    tap. The yes/no target of an occasion is "read without opening the gloss". A glossed
    word stays no evidence."""
    assert EMISSIONS[:3] == tuple((READING_GROUP, o) for o in ("tap", "check", "no_tap"))
    evidence = [
        ReadingEvidence("가", "book", 0, NOW + timedelta(seconds=number), NOW, outcome)
        for number, outcome in enumerate(("tap", "check", "no_tap", "gloss"))
    ]
    events = occasions(evidence, [])
    assert [event.emissions for event in events] == [
        ((READING_GROUP, "tap"),),
        ((READING_GROUP, "check"),),
        ((READING_GROUP, "no_tap"),),
        (("exposure", "gloss"),),
    ]
    assert [event.result for event in events] == [False, False, True, None]
    counts = word_emission_counts(events)["가"][0]
    assert [counts[EMISSION_INDEX[READING_GROUP, o]] for o in ("tap", "check", "no_tap")] == [
        1,
        1,
        1,
    ]
    assert counts.sum() == 3  # the gloss exposure is not an emission


def test_a_four_button_answer_is_evidence_in_its_own_groups_and_no_recall_target():
    """Both taps are counted as pressed, in groups no three-button answer counts in; the
    second tap's group is the one of the first tap it followed. The yes/no recall target stays
    the three-button one, so a four-button answer has none."""
    quizzes = [
        observation(0, "가", "guess", True, scale=FOUR_BUTTON_SCALE),
        observation(1, "가", "guess", True, grade="unknown", scale=FOUR_BUTTON_SCALE),
        observation(2, "가", "known", True, grade="known", scale=FOUR_BUTTON_SCALE),
        observation(3, "가", "familiar", True, grade="recognized"),
        observation(4, "가짜", "known", False, scale=FOUR_BUTTON_SCALE),  # made up: no occasion
    ]
    events = occasions([], quizzes)
    assert [event.emissions for event in events] == [
        (("first_of_four", "guess"),),
        (("first_of_four", "guess"), ("second_after_guess", "unknown"), ("exposure", "reveal")),
        (("first_of_four", "known"), ("second_after_known", "known"), ("exposure", "reveal")),
        (("first", "familiar"), ("after_familiar", "recognized"), ("exposure", "reveal")),
    ]
    assert [event.result for event in events] == [None, None, None, False]
    counts = word_emission_counts(events)["가"][0]
    assert counts[EMISSION_INDEX["first_of_four", "guess"]] == 2
    assert counts[EMISSION_INDEX["second_after_guess", "unknown"]] == 1
    assert counts[EMISSION_INDEX["second_after_known", "known"]] == 1
    assert counts[EMISSION_INDEX["first", "familiar"]] == 1
    assert counts[EMISSION_INDEX["first", "know"]] == 0  # "known" is not "know"
    assert counts.sum() == 7
    four_button_groups = {group for group, _ in EMISSIONS if "four" in group or "second" in group}
    assert four_button_groups == {
        "first_of_four",
        "second_after_unknown",
        "second_after_familiar",
        "second_after_guess",
        "second_after_known",
    }
