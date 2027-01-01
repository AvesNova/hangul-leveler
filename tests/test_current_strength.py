"""The shared learner forecasts reading per book (its own offset, else the latest book's) and
three ways (tap, check, no tap); the budget counts gloss openings; cached fits of an older
model version are refitted."""

from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from leveler.learner import current_strength
from leveler.learner.current_strength import (
    FORECAST_MODEL,
    MODEL_VERSION,
    CachedStaticFits,
    fit_identity,
    fit_strength_learner,
)
from leveler.learner.event_replay import (
    EMISSION_INDEX,
    GLOSSED_USE,
    QUIZ,
    READING,
    READING_GROUP,
    Occasion,
    occasions,
    word_emission_counts,
)
from leveler.learner.features import WordFeatureSource
from leveler.learner.repeat_curve import RepeatCurve
from leveler.learner.strength_models import StrengthModel
from leveler.rewrite.difficulty import NOT_READ, SectionScorer
from leveler.text import tags
from leveler.text.lexicon.table import Entry, Lexicon
from leveler.text.lexicon.words import spelled
from occasion_simulation import observation
from test_distinct_words import EYE, SNOW, index_of

NOW = datetime(2026, 12, 3, tzinfo=UTC)


def test_reading_forecasts_use_the_book_offset_and_the_latest_book_for_a_new_one(lexicon):
    words = [spelled(lemma) for lemma in sorted(lexicon.by_lemma)[:30]]
    events = [Occasion(w, QUIZ, NOW, NOW, True, (("first", "know"),)) for w in words[:10]]
    # The same words: tapped often in "hard", rarely in "easy" (read later).
    for hours, book, tap_every in ((1, "hard", 2), (2, "easy", 10)):
        for index, word in enumerate(words):
            at = NOW + timedelta(hours=hours)
            outcome = "tap" if index % tap_every == 0 else "no_tap"
            group = ((READING_GROUP, outcome),)
            events.append(
                Occasion(
                    word,
                    READING,
                    at,
                    at,
                    outcome == "no_tap",
                    group,
                    book=book,
                    repeat_count=0,
                    passed_meetings=0,
                    place=(0, 2 * index),
                )
            )
    learner = fit_strength_learner(WordFeatureSource(lexicon, {}), events)
    assert learner.books == ("hard", "easy")
    assert [learner.book_slot(b) for b in ("hard", "easy", "unread", None)] == [1, 2, 2, 2]
    hard, easy, unread = (
        learner.reading(words, [0] * len(words), book=b).mean() for b in ("hard", "easy", "new")
    )
    assert easy > hard  # more no-tap in the book read with fewer taps
    assert unread == easy


def reading_events(lemmas, book="book"):
    """Each word (the one spelled as each of `lemmas`) read six times in a row (repeat counts
    0 to 5): the first third of the words mostly tapped, the second third mostly checked, the
    rest mostly left alone."""
    events = []
    words = [spelled(lemma) for lemma in lemmas]
    for index, word in enumerate(words):
        usual = ("tap", "check", "no_tap")[3 * index // len(words)]
        for time in range(6):
            outcome = usual if time else ("no_tap", "tap", "check")[index % 3]
            at = NOW + timedelta(minutes=time)
            group = ((READING_GROUP, outcome),)
            events.append(
                Occasion(
                    word,
                    READING,
                    at,
                    at,
                    outcome == "no_tap",
                    group,
                    book=book,
                    repeat_count=time,
                    passed_meetings=time if outcome == "no_tap" else 0,
                    place=(0, 2 * time),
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
                    word=spelled(word),
                    parts=(),
                    scored_entry=SimpleNamespace(lemma=word),
                    unit=SimpleNamespace(
                        category=tags.CONTENT,
                        morphs=(SimpleNamespace(end=start + len(word)),),
                    ),
                )
                units.append(
                    SimpleNamespace(start=start, kind=tags.KIND_CONTENT, resolved=resolved)
                )
                start += len(word)
            analysed.append(units)
        return analysed

    scorer = SectionScorer(
        "book",
        analyse,
        lambda before, units: learner.forecast_reading(before, units, "book"),
        lambda section: NOT_READ,
    )
    text = [words[0], words[12], words[25], words[0]]  # the last is a repeat (k = 1)
    difficulty = scorer.difficulty([" ".join(text)], ())
    distinct = [spelled(lemma) for lemma in text]
    # met six times already; the repeat comes after one more meeting, which counts as passed
    passed = learner.passed_meetings(distinct)
    passed[3] += 1
    outcomes = learner.reading_outcomes(distinct, passed, [0, 0, 0, 1], "book")
    np.testing.assert_allclose(outcomes.sum(axis=1), 1.0)
    assert (outcomes[:, 1] > 0.02).all()  # checks are a real share of the forecast
    gloss_openings = outcomes[:, 0] + outcomes[:, 1]
    assert difficulty.expected_taps == pytest.approx(gloss_openings.sum())
    assert difficulty.expected_taps > outcomes[:, 0].sum() + 0.05  # more than lookups alone
    assert [word.tap for word in difficulty.words] == pytest.approx(gloss_openings.tolist())
    # the unit forecast splits the same total into lookups and checks
    units = [unit.resolved for unit in analyse([" ".join(text)])[0]]
    np.testing.assert_allclose(learner.unit_outcomes(units, [0, 0, 0, 1], passed, "book"), outcomes)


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


def test_the_version_was_raised_for_the_terms_of_the_model():
    """A change of the reading scale's terms is a new version: cached fits are made again, and
    page views and retold sections name what forecast them. Change both here together."""
    terms = tuple(field.name for field in fields(RepeatCurve))
    assert (MODEL_VERSION, terms) == (13, ("shift", "lasting", "decay"))
    assert FORECAST_MODEL == "shared_continuous_strength_v13"


def test_a_word_of_a_text_is_scored_after_the_meetings_of_the_log(lexicon):
    lemmas = sorted(lexicon.by_lemma)[:12]
    learner = fit_strength_learner(WordFeatureSource(lexicon, {}), reading_events(lemmas))
    curve = replace(learner.fit.repeat_curve, lasting=1.0)
    learner.fit = replace(learner.fit, repeat_curve=curve)
    word = spelled(lemmas[-1])
    (met,) = learner.passed_meetings([word])
    assert met >= 5  # mostly left alone
    for appearance in (0, 2):
        (expected,) = learner.reading([word], [met + appearance], [appearance])
        (without,) = learner.reading([word], [appearance], [appearance])
        assert learner.word_reading(word, word, appearance) == expected > without


def test_a_meeting_without_an_outcome_changes_what_is_believed(lexicon):
    """A use shown with its English is no evidence of strength but is a meeting passed."""
    lemmas = sorted(lexicon.by_lemma)[:12]
    events = reading_events(lemmas)
    learner = fit_strength_learner(WordFeatureSource(lexicon, {}), events)
    assert learner.with_evidence(events, learner.count_readings(events)) is learner
    word, at = spelled(lemmas[3]), NOW + timedelta(hours=1)
    glossed = Occasion(word, READING, at, at, None, (GLOSSED_USE,), book="book", place=(1, 0))
    after = learner.with_evidence(events, learner.count_readings([*events, glossed]))
    assert learner.words_believed_otherwise(after) == [word]
    again = learner.with_evidence(events, learner.count_readings([*events, glossed, glossed]))
    assert len({learner.fingerprint, after.fingerprint, again.fingerprint}) == 3


def test_two_words_of_one_spelling_keep_their_evidence_apart():
    """Homonyms are two words of the model: each has its own evidence row and forecast, while
    the frequency rank, counted per spelling, is shared."""
    ranks = {"눈": 300, "낱말": 5, "드문말": 5000}
    entries = [
        Entry(lemma, tags.NOUN, rank, "test", {"test": rank}, {}) for lemma, rank in ranks.items()
    ]
    source = WordFeatureSource(Lexicon(entries, words=index_of(EYE, SNOW)), {})
    eye, snow = EYE.identity, SNOW.identity
    assert source.rank_of_word(eye) == source.rank_of_word(snow) == source.frequency_rank("눈")

    def read(word, outcome, minutes):
        at = NOW + timedelta(minutes=minutes)
        group = ((READING_GROUP, outcome),)
        return Occasion(
            word,
            READING,
            at,
            at,
            outcome == "no_tap",
            group,
            book="book",
            repeat_count=0,
            passed_meetings=0,
            place=(0, 2 * minutes),
        )

    # two answers, each about one of the words spelled 눈
    answer_on_snow = replace(
        observation(0, "눈", "new", True, grade="unrecognized"), distinct_word=snow
    )
    answer_on_eye = replace(observation(1, "눈", "know", True, grade="match"), distinct_word=eye)
    events = occasions([], [answer_on_snow, answer_on_eye], source.lexicon.words)
    assert [event.word for event in events] == [snow, eye]
    # "eye" is read without a tap, "snow" is looked up every time
    events += [read(eye, "no_tap", minutes) for minutes in range(6)]
    events += [read(snow, "tap", minutes) for minutes in range(6)]
    events += [read(spelled("낱말"), "no_tap", 7), read(spelled("드문말"), "tap", 8)]
    counts = word_emission_counts(events)
    assert set(counts) == {eye, snow, spelled("낱말"), spelled("드문말")}  # no row of the spelling
    assert counts[eye][0, EMISSION_INDEX[READING_GROUP, "no_tap"]] == 6
    assert counts[eye][0, EMISSION_INDEX["first", "know"]] == 1
    assert counts[snow][0, EMISSION_INDEX[READING_GROUP, "tap"]] == 6
    assert counts[snow][0, EMISSION_INDEX["first", "new"]] == 1
    assert counts[snow][0, EMISSION_INDEX[READING_GROUP, "no_tap"]] == 0

    learner = fit_strength_learner(source, events)
    assert set(learner.rows) == set(counts) and learner.rows[eye] != learner.rows[snow]
    assert learner.quiz_count == 2
    no_tap_eye, no_tap_snow = learner.reading([eye, snow], [0, 0], book="book")
    assert no_tap_eye > no_tap_snow  # the same spelling and rank: only the evidence differs
