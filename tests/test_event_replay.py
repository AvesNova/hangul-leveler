"""Occasions from the reading and quiz logs: misclicks, page completion and evidence counts."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from leveler.learner.event_replay import (
    EMISSION_INDEX,
    EMISSIONS,
    QUIZ,
    READING,
    READING_GROUP,
    Occasion,
    evidence_books,
    observed_word,
    occasions,
    reading_cells,
    word_emission_counts,
)
from leveler.learner.observations import FOUR_BUTTON_SCALE
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import ReadingEvidence, reading_evidence
from leveler.learner.repeat_curve import REPEAT_COUNT_CAP
from leveler.text import tags
from leveler.text.lexicon.words import UnknownWord, WordIndex, spelled
from occasion_simulation import observation
from reading_snapshots import page_snapshot_fields, word_per_token_resolver
from test_distinct_words import EYE, MESH, SNOW, TODAY_ADVERB, TODAY_NOUN, index_of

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
        (spelled("undo"), "gloss"),
        (spelled("tap"), "tap"),
        (spelled("undo"), "no_tap"),
        (spelled("read"), "no_tap"),
    ]
    events = occasions(evidence, [], WordIndex())
    scored = [event for event in events if event.result is not None]
    # dated when they happened, known once the page was completed
    assert [event.at for event in scored] == [second_tap.time, advance.time, advance.time]
    assert all(event.available_at == advance.time for event in scored)


def test_text_read_again_counts_once_but_glosses_stay():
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
            event("gloss", 1000, word="0:0", meaning_shown=True),
        ]
        return events + ([event("advance", 5000)] if complete else [])

    def outcomes(*views):
        found = reading_evidence([e for v in views for e in v], word_per_token_resolver)
        return [item.outcome for item in found]

    assert outcomes(view(0), view(10)) == ["gloss", "no_tap", "gloss"]  # second view: gloss only
    assert outcomes(view(10), view(0)) == ["gloss", "no_tap", "gloss"]  # the earlier one is first
    assert outcomes(view(0, complete=False), view(10)) == ["gloss", "gloss", "no_tap"]
    assert outcomes(view(0), view(10, end=3)).count("no_tap") == 1  # other pages, the same text
    assert outcomes(view(0), view(10, version="b" * 16)).count("no_tap") == 2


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


def test_reading_outcomes_are_counted_per_book_slot_repeat_count_and_lasting_count():
    def read(book, outcome, repeat_count, passed_meetings):
        group = ((READING_GROUP, outcome),)
        return Occasion(
            "가",
            READING,
            NOW,
            NOW,
            outcome == "no_tap",
            group,
            book=book,
            repeat_count=repeat_count,
            passed_meetings=passed_meetings,
        )

    events = [
        Occasion("가", QUIZ, NOW, NOW, True, (("first", "know"),)),
        read("old", "tap", 0, 0),
        read("old", "no_tap", 2, 7),
        read("old", "no_tap", 2, 7),
        read("old", "no_tap", 2, 8),
        read("new", "check", REPEAT_COUNT_CAP + 5, 40),  # above the cap: read as the cap
    ]
    counts = reading_cells(events, ("old", "new"))
    # (word, book slot, k, u, outcome); the quiz answer is not a reading outcome
    assert counts == {
        ("가", 1, 0, 0, 0): 1,
        ("가", 1, 2, 7, 2): 2,
        ("가", 1, 2, 8, 2): 1,
        ("가", 2, REPEAT_COUNT_CAP, 40, 1): 1,
    }
    with pytest.raises(ValueError, match="no repeat count"):
        reading_cells([read("old", "tap", None, 0)], ("old",))
    with pytest.raises(ValueError, match="no count of passed meetings"):
        reading_cells([read("old", "tap", 0, None)], ("old",))


def test_a_check_is_its_own_reading_outcome_between_tap_and_no_tap():
    """The model's reading outcome is three-way: a check is neither read as a no-tap nor as a
    tap. The yes/no target of an occasion is "read without opening the gloss". A glossed
    word stays no evidence."""
    assert EMISSIONS[:3] == tuple((READING_GROUP, o) for o in ("tap", "check", "no_tap"))
    evidence = [
        ReadingEvidence(spelled("가"), "book", 0, NOW + timedelta(seconds=number), NOW, outcome)
        for number, outcome in enumerate(("tap", "check", "no_tap", "gloss"))
    ]
    events = occasions(evidence, [], WordIndex())
    assert [event.emissions for event in events] == [
        ((READING_GROUP, "tap"),),
        ((READING_GROUP, "check"),),
        ((READING_GROUP, "no_tap"),),
        (("exposure", "gloss"),),
    ]
    assert [event.result for event in events] == [False, False, True, None]
    counts = word_emission_counts(events)[spelled("가")][0]
    assert [counts[EMISSION_INDEX[READING_GROUP, o]] for o in ("tap", "check", "no_tap")] == [
        1,
        1,
        1,
    ]
    assert counts.sum() == 3  # the gloss exposure is not an emission


def test_a_four_button_answer_is_evidence_in_its_own_groups_and_its_first_tap_is_the_target():
    """Both taps are counted as pressed, in groups no three-button answer counts in; the
    second tap's group is the one of the first tap it followed. The yes/no target is whether the
    first tap was "known", the top button; a three-button answer has none."""
    quizzes = [
        observation(0, "가", "guess", True, scale=FOUR_BUTTON_SCALE),
        observation(1, "가", "guess", True, grade="unknown", scale=FOUR_BUTTON_SCALE),
        observation(2, "가", "known", True, grade="known", scale=FOUR_BUTTON_SCALE),
        observation(3, "가", "familiar", True, grade="recognized"),
        observation(4, "가짜", "known", False, scale=FOUR_BUTTON_SCALE),  # made up: no occasion
    ]
    events = occasions([], quizzes, WordIndex())
    assert [event.emissions for event in events] == [
        (("first_of_four", "guess"),),
        (("first_of_four", "guess"), ("second_after_guess", "unknown"), ("exposure", "reveal")),
        (("first_of_four", "known"), ("second_after_known", "known"), ("exposure", "reveal")),
        (("first", "familiar"), ("after_familiar", "recognized"), ("exposure", "reveal")),
    ]
    assert [event.result for event in events] == [False, False, True, None]
    counts = word_emission_counts(events)[spelled("가")][0]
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


def test_an_answer_is_about_the_word_it_names_else_the_only_one_of_its_spelling():
    index = index_of(MESH, SNOW, TODAY_NOUN, TODAY_ADVERB)
    shown_alone = replace(observation(0, "눈", "know", True), part_of_speech=tags.NOUN)
    # nobody can say which word of a shared spelling a bare answer is about
    for part_of_speech in (tags.NOUN, tags.ADV, None):
        bare = replace(shown_alone, part_of_speech=part_of_speech)
        with pytest.raises(ValueError, match="several words are spelled '눈'.*" + MESH.identity):
            observed_word(bare, index)
        with pytest.raises(ValueError, match="'눈'"):
            occasions([], [bare], index)
    # a spelling only one word has, in whatever word class, and one the dictionary does not have
    assert observed_word(observation(1, "오늘", "know", True), index) == TODAY_NOUN.identity
    assert observed_word(observation(1, "클록", "know", True), index) == spelled("클록")
    # the asker knew which word of the spelling it showed: that word, as its entry is grouped now
    of_a_text = replace(shown_alone, distinct_word=MESH.identity)
    assert observed_word(of_a_text, index) == index.canonical(MESH.identity) == MESH.identity
    adverb = replace(observation(2, "오늘", "know", True), distinct_word=TODAY_ADVERB.identity)
    assert observed_word(adverb, index) == index.canonical(TODAY_ADVERB.identity)
    assert observed_word(adverb, index) == TODAY_NOUN.identity  # one word in two word classes
    spelled_word = replace(shown_alone, distinct_word=spelled("눈"))
    assert observed_word(spelled_word, index) == spelled("눈")
    # the occasions are booked under the same words
    booked = occasions([], [of_a_text, adverb], index)
    assert [event.word for event in booked] == [
        MESH.identity,
        TODAY_NOUN.identity,
    ]
    # an entry the dictionary does not have is refused, and a made-up word is no distinct word
    with pytest.raises(UnknownWord):
        observed_word(replace(shown_alone, distinct_word=EYE.identity), index)
    with pytest.raises(ValueError, match="no distinct word"):
        replace(observation(3, "가짜", "new", False), distinct_word=spelled("가짜"))
