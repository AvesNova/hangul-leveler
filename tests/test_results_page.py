"""The results page: the strength model's words known, and the counts from the logs."""

import csv
import io
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from dictionary_tables import write_headwords
from glossary_runs import write_active_run
from leveler.app.reader import Reader, revision
from leveler.app.results import (
    Activity,
    activity,
    chance_by_rank,
    dictionary_words,
    level_rank,
    vocabulary,
    words_counted,
)
from leveler.learner.item_bank import MAX_RANK
from leveler.learner.own_words import is_own, own_word
from leveler.stored import append_jsonl
from leveler.study.chance_known import recall_now
from leveler.study.state import LONGEST_ANSWER_SECONDS
from leveler.study.study_day import end_of_study_day, study_day
from leveler.text.lexicon.krdict import KRDICT_FILE
from occasion_simulation import observation
from private_repo import answer_read_before
from study_lines import FAIL, NOW, PASS, ZONE, StudyLog
from test_study_numbers import (  # noqa: F401
    View,
    add_reading,
    answer_in_the_evening_and_the_morning,
    fail_then_pass,
    read_first_section,
    reader,
)
from test_study_routes import Phone
from test_word_record import KRDICT_ROWS

SHARED = "가게"
UNRANKED = "아무도모르는말"
# two nouns, one word used as a pronoun (5) and as an adverb (6), and a word of each other class
HOMONYMS = {
    3: "명사", 4: "명사", 5: "대명사", 6: "부사", 7: "수사", 8: "관형사", 9: "감탄사",
    10: "의존 명사", 11: "보조 동사", 12: "보조 형용사", 13: "동사", 14: "형용사",
}  # fmt: skip
NO_WORDS = {20: "조사", 21: "어미", 22: "접사", 23: "품사 없음"}  # what the dictionary has besides


@pytest.fixture
def phone(reader, tmp_path, coarse_new_card_forecasts) -> Phone:  # noqa: F811
    """The reader of a made-up book, whose dictionary has an entry for every second ranked spelling
    of the lexicon too, `SHARED` in every word class, and one for a spelling it does not rank."""
    lexicon = reader.lexicon(revision(reader.settings.lexicon))
    ranked = [word for word, entries in lexicon.by_lemma.items() if any(e.rank for e in entries)]
    there = {row["lemma"] for row in csv.DictReader(io.StringIO(KRDICT_ROWS))}
    entries = [
        (lemma, "명사", 0, 1000 + number)
        for number, lemma in enumerate([*ranked[::2], UNRANKED])
        if lemma not in there | {SHARED}
    ]
    every_class = (HOMONYMS | NO_WORDS).items()
    entries += [(SHARED, word_class, n, id_) for n, (id_, word_class) in enumerate(every_class, 1)]
    rows = [f"{e[0]},{e[1]},{e[2]},1,meaning {e[3]},,없음,{e[3]},test\n" for e in entries]
    (tmp_path / KRDICT_FILE).write_text(KRDICT_ROWS + "".join(rows), encoding="utf-8")
    write_headwords(tmp_path, {"5": "one word", "6": "one word"})
    return Phone(reader.settings, read_first_section(reader) + timedelta(hours=1))


def body(phone: Phone) -> str:
    reply = phone.client.get("/results/body", params={"time_zone": ZONE})
    assert reply.status_code == 200, reply.text
    return " ".join(reply.text.split())


def drawn(page: str) -> list[str]:
    """The names of the charts the page asks for, in order."""
    return re.findall(r'data-spec-url="/results/charts/(\w+)\.json"', page)


def chart(phone: Phone, name: str, time_zone: str = ZONE):
    return phone.client.get(f"/results/charts/{name}.json", params={"time_zone": time_zone})


def add_first_cards(phone: Phone, words: list[str], at: datetime, answer: str = PASS) -> None:
    """The first card of each word, in a block of their own."""
    log = StudyLog()
    log.start(at=at)
    for word in words:
        log.answer(log.show(word, "teach", at), answer, at)
    for sight in log.state.answers_seen():
        log.write("first_sight", at, word=sight.word, event=sight.id, read_without_lookup=0.4)
    append_lines(phone, log)


def append_lines(phone: Phone, log: StudyLog) -> None:
    path = phone.app.state.reader.study_log
    path.parent.mkdir(parents=True, exist_ok=True)
    for line in log.lines:
        append_jsonl(path, line)


def test_every_word_counts_once_with_its_one_chance():
    dictionary = {"half": 10, "never seen": 20, "fading": 30}
    remembered = {"half": 0.98, "fading": 0.3, "elsewhere": 0.9}
    model = {"half": 0.5, "never seen": 0.4, "fading": 0.7, "elsewhere": 0.6}
    counted = words_counted(dictionary, remembered)
    assert counted == ("half", "never seen", "fading", "elsewhere")
    found = vocabulary(dictionary, counted, {**model, **remembered}, [])
    # the word at one half counts its recall, not one and a half; the one without a memory counts
    # the model's chance; the one outside the list counts its recall
    assert found.words_known == pytest.approx(0.98 + 0.4 + 0.3 + 0.9)
    assert found.words_counted == 4


def test_the_list_is_the_distinct_words_of_the_ranked_spellings(phone):
    phone.prepare()
    source = phone.app.state.reader.last_learner.source
    found = dictionary_words(source)
    rank = source.frequency_rank(SHARED)
    # the word of every class that stands by itself, all at the rank of the spelling; the pronoun
    # and the adverb are one word, and a particle, an ending, an affix or an expression is none
    ids = [*HOMONYMS, *NO_WORDS]
    at_rank = {id_ for id_ in ids if found.get(f"krdict:{id_}") == rank}
    assert at_rank == HOMONYMS.keys() - {6}
    assert not [id_ for id_ in ids if f"krdict:{id_}" in found and id_ not in at_rank]
    assert {"krdict:101", "krdict:102"} <= found.keys()  # eye and snow
    spellings = source.lexicon.words.by_headword
    assert source.frequency_rank(UNRANKED) is None  # so its word is not in the list
    ranked = [s for s in spellings if (source.frequency_rank(s) or MAX_RANK + 1) <= MAX_RANK]
    assert len(found) == sum(len(spellings[s]) for s in ranked)
    assert list(found.values()) == sorted(found.values())


def test_the_total_is_the_study_blocks_chance_of_every_word(phone):
    phone.prepare()
    model, results = phone.app.state.reader, phone.app.state.results
    learner, now = model.last_learner, phone.now
    source = learner.source
    listed = set(dictionary_words(source))
    memories = results.numbers.logs.memories(now).memories
    # a further noun of a spelling, and the word of a spelling without a rank
    taught, outside = "krdict:4", source.lexicon.words.default(UNRANKED, "")
    assert taught in listed and outside not in listed and not {taught, outside} & memories.keys()
    before = results.vocabulary(ZONE, now)
    add_first_cards(phone, [taught, outside], now - timedelta(days=1))

    def models_chance(word):
        return learner.recall([word], [source.features_of_word(word)])[0]

    memories = results.numbers.logs.memories(now).memories
    recalls = {word: recall_now(memory, now) for word, memory in memories.items()}
    found = results.vocabulary(ZONE, now)
    assert found.words_counted == len(listed | memories.keys()) == before.words_counted + 1
    expected = [recalls[w] if w in recalls else models_chance(w) for w in listed | memories.keys()]
    assert found.words_known == pytest.approx(sum(expected), rel=1e-6)
    # a first card moves the total by what it changes of its word's chance; the model's fit is as
    # it was, and the chances of the words like it do not move before the next
    assert found.words_known - before.words_known == pytest.approx(
        recalls[taught] - models_chance(taught) + recalls[outside], abs=1e-4
    )
    assert model.last_learner is learner
    # the recall fades
    later = results.vocabulary(ZONE, now + timedelta(days=100))
    assert later.words_known < found.words_known

    answered = found.chart_specs["chance_known"]["datasets"]["answered"]
    (dot,) = [row for row in answered if row["word"] == taught]
    assert f"chance known {recalls[taught]:.2f}" in dot["details"]


def test_the_page_starts_no_fit_and_moves_with_an_answer_and_the_next_fit(phone):
    page = body(phone)
    assert "not ready yet" in page and 'hx-trigger="load delay:3s"' in page
    # the counts and the charts of reading need no model
    assert "eojeol read" in page and drawn(page) == ["eojeol_read", "minutes_read", "view_lengths"]
    assert phone.app.state.reader.last_learner is None  # the page started no fit
    assert chart(phone, "bands").status_code == chart(phone, "words_known").status_code == 404
    assert chart(phone, "test_calibration").status_code == 404  # no test yet

    phone.prepare()
    results, model = phone.app.state.results, phone.app.state.reader
    fitted = model.last_learner
    assert "not ready yet" not in body(phone)
    # static/charts.js draws what lies inside an element that was swapped in
    assert body(phone).startswith("<div>") and drawn(body(phone)) == [
        "words_known", "known_by_band", "chance_known", "bands",
        "eojeol_read", "minutes_read", "view_lengths",
    ]  # fmt: skip
    for name in drawn(body(phone)):
        assert chart(phone, name).status_code == 200, name

    shown = results.vocabulary(ZONE)
    assert f'<span class="value">{shown.words_known:,.0f}</span>' in body(phone)
    assert f"of {shown.words_counted:,} words" in body(phone)
    now = phone.now + timedelta(minutes=5)
    first = results.vocabulary(ZONE, now)
    assert results.vocabulary(ZONE, now) == first
    listed = tuple(dictionary_words(fitted.source))
    chances = results.numbers.chance_known(listed, now, ZONE, fitted)
    log, word = StudyLog(), listed[np.abs(chances - 0.5).argmin()]  # one the model is unsure of
    log.start(at=phone.now)
    log.test(word, FAIL, phone.now)
    append_lines(phone, log)
    page = body(phone)
    assert '<span class="value">1</span> <span class="label">tests</span>' in page
    tested = results.vocabulary(ZONE, now)
    assert tested.words_known != first.words_known
    assert model.last_learner is fitted  # asking for the page did not fit either
    model.learner()
    assert model.last_learner is not fitted
    assert results.vocabulary(ZONE, now).words_known != tested.words_known


def test_a_page_read_moves_the_words_known(reader, phone):  # noqa: F811
    phone.prepare()
    results, model = phone.app.state.results, phone.app.state.reader
    now = phone.now + timedelta(hours=1)
    first, read = results.vocabulary(ZONE, now), results.activity(ZONE)
    assert read.eojeol_read > 0 and read.reading_days == 1 and read.reading_seconds > 0
    add_reading(Reader(phone.settings), 1, phone.now)
    later = results.activity(ZONE)
    assert later.eojeol_read > read.eojeol_read and later.reading_seconds > read.reading_seconds
    after_reading = results.vocabulary(ZONE, now)
    assert after_reading.words_known != first.words_known
    model.learner()
    assert results.vocabulary(ZONE, now).words_known != after_reading.words_known


def test_a_books_own_words_are_nowhere_on_the_page(reader, request):  # noqa: F811
    """The book's name is spelled as a word of the dictionary, which the page does count."""
    source = reader.books()["story"]
    write_active_run(source, ["아이"])
    answer_read_before(reader.settings.private_repo, "story", "other")
    phone = request.getfixturevalue("phone")
    phone.prepare()
    results, learner = phone.app.state.results, phone.app.state.reader.last_learner
    name, now = own_word("story", "아이"), phone.now + timedelta(hours=1)
    assert name in learner.rows  # the page read is evidence about it
    first = results.vocabulary(ZONE, now)
    assert first.words_counted == len(dictionary_words(learner.source))
    assert "krdict:103" in dictionary_words(learner.source)
    assert not [word for word in results.numbers.logs.memories(now).memories if is_own(word)]
    answered = first.chart_specs["chance_known"]["datasets"]["answered"]
    assert answered and not [row for row in answered if is_own(row["word"])]

    # nor does evidence about it that came after the fit add anything
    add_reading(Reader(phone.settings), 1, phone.now)
    later = results.numbers.learner_at(now, learner)
    assert name in learner.words_believed_otherwise(later)
    words = tuple(dictionary_words(learner.source))
    assert len(results.numbers.chance_known(words, now, ZONE, learner)) == len(words)
    assert results.vocabulary(ZONE, now).words_counted == first.words_counted
    assert "words known" in body(phone)


def test_without_any_evidence_the_page_says_so_and_does_not_ask_again(phone, monkeypatch):
    model = phone.app.state.reader
    monkeypatch.setattr(model, "load_model", lambda *key: None)
    model.learner()
    page = body(phone)
    assert "Nothing is known about your words yet" in page and "hx-trigger" not in page


def test_an_unknown_time_zone_is_refused_and_the_page_sends_its_own(phone):
    assert phone.client.get("/results/body", params={"time_zone": "Nowhere"}).status_code == 422
    assert chart(phone, "eojeol_read", "Nowhere").status_code == 422
    page = phone.client.get("/results").text
    assert 'hx-get="/results/body"' in page and "resolvedOptions().timeZone" in page


def test_the_counts_by_hand():
    at = datetime(2026, 12, 1, 18, 30, tzinfo=UTC)  # 03:30 in Seoul: still the day before
    views = [
        View(at, 100, 120.0),
        View(at + timedelta(hours=1), 50, 5000.0),  # left open, and after 4 in the morning
        View(at + timedelta(hours=2), 0, 30.0),  # nothing new read, but time on a page
    ]
    log = StudyLog()
    log.start()
    log.test("가")
    left_open = log.show("나", "teach")
    log.answer(left_open, seconds=4000.0)
    log.answer(log.show("나", "review", NOW + timedelta(days=1)), at=NOW + timedelta(days=1))
    log.show("다")  # never answered
    copied = log.lines[-2]["id"]
    quiz = [
        observation(1, "라", "know", True),
        observation(2, "라라라", "new", False),
        replace(observation(3, "나", "know", True), id=copied),  # the study log holds it too
    ]
    assert activity(views, log.state, quiz, ZONE) == Activity(
        eojeol_read=150,
        reading_days=2,
        reading_seconds=120.0 + 600.0 + 30.0,
        # the median of the two views of new text, 1.2 and 12 seconds an eojeol
        eojeol_per_minute=9.1,
        cards=1,
        card_answers=2,
        tests=1,
        card_days=2,
        card_seconds=6.0 + LONGEST_ANSWER_SECONDS + 6.0,
        quiz_answers=2,
        made_up_answers=1,
    )


def test_eojeol_read_are_also_shown_in_pages(phone, monkeypatch):
    results = phone.app.state.results
    counts = results.activity(ZONE)
    pages = {0: 0, 100: 0, 230: 1, 2_400: 10, 2_500: 11, 276_000: 1_200}
    assert {n: replace(counts, eojeol_read=n).pages_read for n in pages} == pages
    read = replace(counts, eojeol_read=276_000)
    monkeypatch.setattr(results, "activity", lambda time_zone: read)
    page = body(phone)
    assert '<span class="value">276,000</span> <span class="label">eojeol read</span>' in page
    assert '<span class="value">1,200</span> <span class="label">pages</span>' in page


def test_the_reading_pace_is_shown_once_there_is_reading_time(phone, monkeypatch):
    results = phone.app.state.results
    counts = results.activity(ZONE)
    assert counts.eojeol_read > 0 and counts.eojeol_per_minute is None  # under five minutes of it
    for pace, shown in ((41.6, True), (None, False)):
        of_pace = replace(counts, eojeol_per_minute=pace)
        monkeypatch.setattr(results, "activity", lambda time_zone, found=of_pace: found)
        figure = '<span class="value">42</span> <span class="label">eojeol/min</span>'
        assert (figure in body(phone)) == ("eojeol/min" in body(phone)) == shown
    log = StudyLog()
    for views in ([], [View(NOW, 0, 30.0)], [View(NOW, 10, 0.0)]):
        assert activity(views, log.state, [], ZONE).eojeol_per_minute is None
    # the figure is the chart's last point: 2 seconds an eojeol
    views = [View(NOW, 100, 400.0), View(NOW + timedelta(days=30), 200, 400.0)]
    assert activity(views, log.state, [], ZONE).eojeol_per_minute == 30.0


def test_the_level_is_the_first_rank_where_the_chance_is_below_half():
    ranks = np.arange(1, MAX_RANK + 1)
    curve = chance_by_rank(ranks, np.where(ranks < 1000, 0.9, 0.1))
    assert 750 < level_rank(curve) < 1400 and sum(row["words"] for row in curve) == MAX_RANK
    assert level_rank(chance_by_rank(ranks, np.full(MAX_RANK, 0.9))) == MAX_RANK
    # a bin of a few words does not decide it
    assert level_rank(chance_by_rank(ranks, np.where(ranks < 4, 0.1, 0.9))) == MAX_RANK


def test_the_words_known_by_day_end_at_the_pages_total_and_follow_the_logs(phone):
    phone.prepare()
    results, learner = phone.app.state.results, phone.app.state.reader.last_learner
    now = phone.now + timedelta(days=3)
    before = results.words_known_chart(ZONE, now)["data"]["values"]
    taught, outside = "krdict:4", learner.source.lexicon.words.default(UNRANKED, "")
    add_first_cards(phone, [taught, outside], phone.now)
    rows = results.words_known_chart(ZONE, now)["data"]["values"]
    days = [datetime.fromisoformat(row["day"]) for row in rows]
    assert days[-1].date() == study_day(now, ZONE)
    assert {b - a for a, b in zip(days, days[1:], strict=False)} == {timedelta(days=1)}
    assert rows[-1]["words"] == pytest.approx(results.vocabulary(ZONE, now).words_known, abs=0.1)
    assert [row["day"] for row in rows] == [row["day"] for row in before]

    # the cards were passed on the study day three days ago: the words were known as well before it
    memories = results.numbers.logs.memories(now).memories
    prior = learner.recall([taught], [learner.source.features_of_word(taught)])[0]
    for place in range(-len(rows), 0):
        end = min(end_of_study_day(now + timedelta(days=max(place, -4) + 1), ZONE), now)
        known = sum(recall_now(memories[word], end) for word in (taught, outside))
        gained = rows[place]["words"] - before[place]["words"]
        assert gained == pytest.approx(known - prior, abs=0.11)
    assert phone.app.state.reader.last_learner is learner  # no fit


def test_a_word_failed_and_not_passed_since_counts_the_models_chance_in_the_total_and_the_chart(
    phone,
):
    phone.prepare()
    results, learner = phone.app.state.results, phone.app.state.reader.last_learner
    now = phone.now + timedelta(days=3)
    before = results.words_known_chart(ZONE, now)["data"]["values"]
    total_before = results.vocabulary(ZONE, now).words_known
    taught, outside = "krdict:4", learner.source.lexicon.words.default(UNRANKED, "")
    add_first_cards(phone, [taught, outside], phone.now, FAIL)
    memories = results.numbers.logs.memories(now).memories
    assert {taught, outside} <= memories.keys()

    believing, pair = results.numbers.learner_at(now, learner), (taught, outside)
    features = [learner.source.features_of_word(word) for word in pair]
    known, prior = believing.recall(pair, features), learner.recall([taught], features[:1])[0]
    recalls = [recall_now(memories[word], now) for word in pair]
    assert (abs(known - recalls) > 0.2).all()
    found = results.vocabulary(ZONE, now)
    assert found.words_known - total_before == pytest.approx(known.sum() - prior, abs=1e-4)
    rows = results.words_known_chart(ZONE, now)["data"]["values"]
    assert rows[-1]["words"] == pytest.approx(found.words_known, abs=0.051)
    gained = [row["words"] - old["words"] for row, old in zip(rows, before, strict=True)]
    assert gained == pytest.approx([known.sum() - prior] * len(rows), abs=0.11)


def test_the_page_goes_by_the_study_days_of_the_readers_time_zone(phone, monkeypatch):
    """Words failed late in the evening and passed early the next morning, which are two study days
    in Seoul and one in UTC, so many that the page's rounded total shows it; and a few failed and
    passed around noon, which is the other way round."""
    phone.prepare()
    results, learner = phone.app.state.results, phone.app.state.reader.last_learner
    memories = results.numbers.logs.memories(phone.now).memories
    words = [word for word in dictionary_words(learner.source) if word not in memories][:220]
    over_night, at_noon = words[:200], words[200:]
    reader = phone.app.state.reader  # noqa: F811
    morning = answer_in_the_evening_and_the_morning(reader, over_night, phone.now)
    failed_at, passed_at = (morning - timedelta(hours=hours) for hours in (19, 15))
    assert study_day(failed_at, ZONE) == study_day(passed_at, ZONE)
    assert study_day(failed_at, "UTC") != study_day(passed_at, "UTC")
    fail_then_pass(reader, at_noon, failed_at, passed_at)
    phone.now = now = morning + timedelta(hours=1)
    phone.overview()  # the blocks take the first sights in
    memories = results.numbers.logs.memories(now).memories
    believing = results.numbers.learner_at(now, learner)
    features = [learner.source.features_of_word(word) for word in words]
    models = dict(zip(words, believing.recall(words, features).tolist(), strict=True))
    recalls = {word: recall_now(memories[word], now) for word in words}
    known = {word: (recalls if word in over_night else models)[word] for word in words}

    found, in_utc = (results.vocabulary(zone, now) for zone in (ZONE, "UTC"))
    over_night_gain = sum(recalls[word] - models[word] for word in over_night)
    at_noon_gain = sum(models[word] - recalls[word] for word in at_noon)
    assert abs(at_noon_gain) > 0.2 and abs(over_night_gain + at_noon_gain) > 2
    gained = found.words_known - in_utc.words_known
    assert gained == pytest.approx(over_night_gain + at_noon_gain, abs=1e-4)

    # the page and its charts as they are asked for, at that moment
    for name in ("vocabulary", "words_known_chart"):
        made = getattr(results, name)
        monkeypatch.setattr(results, name, lambda time_zone, made=made: made(time_zone, now))
    assert f'<span class="value">{found.words_known:,.0f}</span>' in body(phone)
    line = chart(phone, "words_known").json()["data"]["values"]
    assert line[-1]["words"] == pytest.approx(found.words_known, abs=0.051)
    dots = chart(phone, "chance_known").json()["datasets"]["answered"]
    shown = {dot["word"]: dot["details"] for dot in dots}
    assert all(f"chance known {known[word]:.2f}" in shown[word] for word in words)
