"""The shared learner forecasts reading per book (its own offset, else the latest book's) and
three ways (tap, check, no tap); the budget counts gloss openings; cached fits of an older
model version are refitted."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from leveler.learner import current_strength
from leveler.learner.current_strength import CachedStaticFits, fit_identity, fit_strength_learner
from leveler.learner.event_replay import QUIZ, READING, READING_GROUP, Occasion
from leveler.learner.features import WordFeatureSource
from leveler.learner.strength_models import StrengthModel
from leveler.rewrite.difficulty import SectionScorer
from leveler.text import tags

NOW = datetime(2026, 12, 3, tzinfo=UTC)


def test_reading_forecasts_use_the_book_offset_and_the_latest_book_for_a_new_one(lexicon):
    words = sorted(lexicon.by_lemma)[:30]
    events = [Occasion(w, QUIZ, NOW, NOW, True, (("first", "know"),)) for w in words[:10]]
    # The same words: tapped often in "hard", rarely in "easy" (read later).
    for hours, book, tap_every in ((1, "hard", 2), (2, "easy", 10)):
        for index, word in enumerate(words):
            at = NOW + timedelta(hours=hours)
            outcome = "tap" if index % tap_every == 0 else "no_tap"
            group = ((READING_GROUP, outcome),)
            events.append(
                Occasion(
                    word, READING, at, at, outcome == "no_tap", group, book=book, repeat_count=0
                )
            )
    learner = fit_strength_learner(WordFeatureSource(lexicon, {}), events)
    assert learner.books == ("hard", "easy")
    assert [learner.book_slot(b) for b in ("hard", "easy", "unread", None)] == [1, 2, 2, 2]
    hard, easy, unread = (learner.reading(words, book=b).mean() for b in ("hard", "easy", "new"))
    assert easy > hard  # more no-tap in the book read with fewer taps
    assert unread == easy


def reading_events(words, book="book"):
    """Each word read six times in a row (repeat counts 0 to 5): the first third of the words
    mostly tapped, the second third mostly checked, the rest mostly left alone."""
    events = []
    for index, word in enumerate(words):
        usual = ("tap", "check", "no_tap")[3 * index // len(words)]
        for time in range(6):
            outcome = usual if time else ("no_tap", "tap", "check")[index % 3]
            at = NOW + timedelta(minutes=time)
            group = ((READING_GROUP, outcome),)
            events.append(
                Occasion(
                    word, READING, at, at, outcome == "no_tap", group, book=book, repeat_count=time
                )
            )
    return events


def test_the_budget_counts_gloss_openings_lookups_plus_checks(lexicon):
    """A section's expected count (what the plan's budget is spent on) is the sum over its
    words of 1 - P(no tap) = P(tap) + P(check) under the one learner model."""
    words = sorted(lexicon.by_lemma)[:30]
    learner = fit_strength_learner(WordFeatureSource(lexicon, {}), reading_events(words))

    def analyse(paragraphs):
        analysed = []
        for paragraph in paragraphs:
            units, start = [], 0
            for word in paragraph.split():
                start = paragraph.index(word, start)
                resolved = SimpleNamespace(
                    lemma=word,
                    parts=(),
                    scored_entries=[SimpleNamespace(lemma=word)],
                    unit=SimpleNamespace(morphs=(SimpleNamespace(end=start + len(word)),)),
                )
                units.append(
                    SimpleNamespace(start=start, kind=tags.KIND_CONTENT, resolved=resolved)
                )
                start += len(word)
            analysed.append(units)
        return analysed

    scorer = SectionScorer(
        analyse, lambda before, units: learner.forecast_reading(before, units, "book")
    )
    text = [words[0], words[12], words[25], words[0]]  # the last is a repeat (k = 1)
    difficulty = scorer.difficulty([" ".join(text)], ())
    outcomes = learner.reading_outcomes(text, [0, 0, 0, 1], "book")
    np.testing.assert_allclose(outcomes.sum(axis=1), 1.0)
    assert (outcomes[:, 1] > 0.02).all()  # checks are a real share of the forecast
    gloss_openings = outcomes[:, 0] + outcomes[:, 1]
    assert difficulty.expected_taps == pytest.approx(gloss_openings.sum())
    assert difficulty.expected_taps > outcomes[:, 0].sum() + 0.05  # more than lookups alone
    assert [word.tap for word in difficulty.words] == pytest.approx(gloss_openings.tolist())
    # the unit forecast splits the same total into lookups and checks
    units = [unit.resolved for unit in analyse([" ".join(text)])[0]]
    np.testing.assert_allclose(learner.unit_outcomes(units, [0, 0, 0, 1], "book"), outcomes)


def test_a_cached_fit_of_an_older_model_version_is_refitted(lexicon, tmp_path, monkeypatch):
    """The model version is part of every cached fit's key: after a bump a cached fit is not
    found, the model is fitted again and the stale entry leaves the file."""
    source = WordFeatureSource(lexicon, {})
    events = reading_events(sorted(lexicon.by_lemma)[:12])
    path = tmp_path / "static_fits.pickle"
    fitted = []
    fit = StrengthModel.fit

    def counting_fit(*arguments, **keywords):
        fitted.append(1)
        return fit(*arguments, **keywords)

    monkeypatch.setattr(StrengthModel, "fit", counting_fit)

    def run() -> tuple[str, set[str]]:
        fits = CachedStaticFits(source, fit_identity(b"{}", lexicon, source), path)
        key = fits.fit(events).fingerprint
        fits.save()
        return key, set(CachedStaticFits(source, b"", path).fits)

    old_key, stored = run()
    assert (len(fitted), stored) == (1, {old_key})
    assert run() == (old_key, {old_key}) and len(fitted) == 1  # same version: reused
    monkeypatch.setattr(current_strength, "MODEL_VERSION", current_strength.MODEL_VERSION + 1)
    new_key, stored = run()
    assert new_key != old_key
    assert (len(fitted), stored) == (2, {new_key})  # refitted; the stale fit is dropped
