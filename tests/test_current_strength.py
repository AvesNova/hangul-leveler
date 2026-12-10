"""The shared learner forecasts reading per book: its own offset, else the latest book's."""

from datetime import UTC, datetime, timedelta

from leveler.learner.current_strength import fit_strength_learner
from leveler.learner.event_replay import QUIZ, READING, READING_FIRST, Occasion
from leveler.learner.features import WordFeatureSource

NOW = datetime(2026, 12, 3, tzinfo=UTC)


def test_reading_forecasts_use_the_book_offset_and_the_latest_book_for_a_new_one(lexicon):
    words = sorted(lexicon.by_lemma)[:30]
    events = [Occasion(w, QUIZ, NOW, NOW, True, (("first", "know"),)) for w in words[:10]]
    # The same words: tapped often in "hard", rarely in "easy" (read later).
    for hours, book, tap_every in ((1, "hard", 2), (2, "easy", 10)):
        for index, word in enumerate(words):
            at = NOW + timedelta(hours=hours)
            outcome = "tap" if index % tap_every == 0 else "no_tap"
            group = ((READING_FIRST, outcome),)
            events.append(Occasion(word, READING, at, at, outcome == "no_tap", group, book=book))
    learner = fit_strength_learner(WordFeatureSource(lexicon, {}), events)
    assert learner.books == ("hard", "easy")
    assert [learner.book_slot(b) for b in ("hard", "easy", "unread", None)] == [1, 2, 2, 2]
    hard, easy, unread = (learner.reading(words, book=b).mean() for b in ("hard", "easy", "new"))
    assert easy > hard  # more no-tap in the book read with fewer taps
    assert unread == easy
