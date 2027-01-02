"""The glossary's reader view without a model: how the terms and the ambiguity pass's decisions
change the units shown, in `shown_units`, `reader_step` and the app's chapter view. Invented
Korean text and names only."""

import threading
from functools import lru_cache

import pytest

from glossary_runs import activate_for_whole_book
from leveler.app.main import create_app
from leveler.books.annotation.steps import book_steps, written_words
from leveler.books.glossary.decisions import (
    Decisions,
    ReadingCorrection,
    TermDecision,
    sentence_key,
)
from leveler.books.glossary.reader import (
    GlossaryRun,
    description_versions,
    reader_step,
    shown_units,
)
from leveler.books.glossary.rewrite_view import rewrite_ambiguity_path
from leveler.books.glossary.store import RunStore, glossary_dir
from leveler.books.glossary.terms import (
    KIND_ALIAS,
    KIND_INVENTED,
    KIND_NAME,
    KIND_UPDATE,
    Proposal,
    TermList,
)
from leveler.books.rewritten import section_id
from leveler.learner.reading_pages import page_snapshot
from leveler.rewrite.run import write_book
from leveler.stored import append_jsonl
from leveler.text.analyser import READER_MODEL, shared_analyser
from leveler.text.lexicon.krdict import KrdictIndex
from leveler.text.lexicon.table import Entry, Lexicon
from leveler.text.resolver import Resolver
from test_reading_log import _SNAPSHOT_FIELDS, make_reader, shown_event, shown_page


def entry(lemma, pos, rank):
    return Entry(lemma, pos, rank, "test", {"test": rank}, {})


@pytest.fixture(scope="module")
def base(analyser):
    lexicon = Lexicon(
        [
            entry("하늘", "NOUN", 100),
            entry("보이다", "PRED", 50),
            entry("쳐다보다", "PRED", 3000),
            entry("되다", "PRED", 5),
            entry("친구", "NOUN", 200),
        ],
        krdict=KrdictIndex({"오색찬란하다": {"PRED": "고급"}}),
    )
    return Resolver(shared_analyser(READER_MODEL), lexicon)


def term_list(*terms):
    listed = TermList()
    listed.fold([Proposal(kind, term, "x", gloss) for kind, term, gloss in terms], 1, 0)
    return listed


def test_a_terms_description_is_the_one_the_list_had_by_the_step_and_never_a_later_one():
    first = Proposal(KIND_NAME, "도윤", "a boy at the gate")
    alias = Proposal(KIND_ALIAS, "윤이", alias_of="도윤")
    update = Proposal(KIND_UPDATE, "도윤", "the boy who stole the key")
    listed = TermList()
    listed.fold([first], 2, 0)
    listed.fold([alias], 4, 1)
    listed.fold([update], 5, 1)
    assert listed["도윤"].description == "the boy who stole the key"  # the stored list: the latest
    records = [
        {"step": 2, "accepted": [first.to_json()]},
        {"step": 4, "accepted": [alias.to_json()]},
        {"step": 5, "accepted": [update.to_json()]},
    ]
    glossary = GlossaryRun(listed, descriptions=description_versions(listed, records))
    assert glossary.description("도윤", 1) is None  # the list had not named him yet
    assert glossary.description("도윤", 2) == "a boy at the gate"
    assert glossary.description("도윤", 4) == "a boy at the gate"  # not what step 5 tells
    assert glossary.description("도윤", 5) == "the boy who stole the key"
    assert glossary.description("윤이", 4) == "a boy at the gate"  # an alias: its term's
    assert glossary.description("윤이", 5) == "the boy who stole the key"
    # before the step that listed it as his name the list had not said whose name it is
    assert glossary.description("윤이", 3) is None
    assert glossary.description("도윤", None) is None  # a text that lies in no step
    assert glossary.description("하늘", 5) is None  # no term
    # without the record of the step that listed him, the first description is not known:
    # nothing is shown before the update, rather than the update
    bare = GlossaryRun(listed, descriptions=description_versions(listed, []))
    assert bare.description("도윤", 4) is None
    assert bare.description("도윤", 5) == "the boy who stole the key"


S1 = "하늘이 오색찬란한 새로 보였다."
S2 = "친구가 일이 됬다."
S3 = "도윤은 하늘을 보았다."
TEXT = f"{S1} {S2} {S3}"


def correction(sentence, word, lemma):
    return ReadingCorrection(sentence_key(sentence), word, lemma)


def decisions(*items):
    result = Decisions()
    for item in items:
        table = result.readings if isinstance(item, ReadingCorrection) else result.terms
        table.setdefault(item.sentence, []).append(item)
    return result


def lemmas(units):
    return [u.resolved.lemma for u in units if u.resolved.unit.category in ("content", "proper")]


def test_written_words_strip_punctuation_and_quotes():
    assert [w for _, _, w in written_words('"안녕," 그가 말했다.')] == ["안녕", "그가", "말했다"]
    assert written_words("…") == []


# --- applying decisions ------------------------------------------------------------------


def test_without_decisions_names_and_homographs_are_as_the_terms_say(base):
    glossary = GlossaryRun(term_list((KIND_NAME, "하늘", None), (KIND_INVENTED, "도윤", "a boy")))
    units = shown_units(TEXT, base, glossary, 1)
    names = [(u.term, u.gloss, u.homograph) for u in units if u.term]
    assert names == [("하늘", None, True), ("도윤", "a boy", False), ("하늘", None, True)]


def test_an_invented_term_after_a_digit_is_the_term_and_a_name_is_not(base):
    sentence = "송이는 50반짝만 냈다. 장미 5송이를 샀다."
    glossary = GlossaryRun(term_list((KIND_INVENTED, "반짝", "a coin"), (KIND_NAME, "송이", None)))
    terms = [(u.term, u.gloss) for u in shown_units(sentence, base, glossary, 1) if u.term]
    assert terms == [("송이", None), ("반짝", "a coin")]  # 5송이: five flowers


def test_a_term_decided_as_the_word_is_ordinary_text_in_that_sentence_only(base):
    glossary = GlossaryRun(
        term_list((KIND_NAME, "하늘", None)),
        decisions(TermDecision(sentence_key(S3), "하늘", "하늘을", "word")),
    )
    units = shown_units(TEXT, base, glossary, 1)
    kinds = [
        (u.resolved.lemma, u.resolved.unit.category) for u in units if u.resolved.lemma == "하늘"
    ]
    assert kinds == [("하늘", "proper"), ("하늘", "content")]  # S1 stays a name, S3 is the word
    word = [
        u for u in units if u.resolved.lemma == "하늘" and u.resolved.unit.category == "content"
    ][0]
    assert TEXT[word.start : word.end] == "하늘" and word.resolved.rank == 100


def test_a_term_decision_applies_to_its_written_word_only(base):
    sentence = "하늘은 하늘을 보았다."
    glossary = GlossaryRun(
        term_list((KIND_NAME, "하늘", None)),
        decisions(TermDecision(sentence_key(sentence), "하늘", "하늘을", "word")),
    )
    units = shown_units(sentence, base, glossary, 1)
    kinds = [u.resolved.unit.category for u in units if u.resolved.lemma == "하늘"]
    assert kinds == ["proper", "content"]  # the man looks at the sky
    assert [u.resolved.lemma for u in units if u.start > TEXT.index(S3) and u.term] == []


def test_a_reading_correction_changes_the_shown_lemma_for_that_written_word_only(base):
    spread = f"{S1} {S1}"
    glossary = GlossaryRun(term_list(), decisions(correction(S1, "보였다", "쳐다보다")))
    units = shown_units(spread, base, glossary, 1)
    stare = [u for u in units if u.resolved.lemma == "쳐다보다"]
    assert [spread[u.start : u.end] for u in stare] == ["보였", "보였"]  # same sentence text
    assert stare[0].gloss is None and stare[0].resolved.rank == 3000  # resolution for scoring
    elsewhere = shown_units(f"{S2} 그가 보였다.", base, glossary, 1)
    assert "쳐다보다" not in lemmas(elsewhere)  # no spreading to other sentences


def test_a_reading_correction_leaves_a_name_a_name(base):
    glossary = GlossaryRun(
        term_list((KIND_NAME, "도윤", None)), decisions(correction(S3, "도윤은", "돌다"))
    )
    units = shown_units(S3, base, glossary, 1)
    assert [u.term for u in units if u.term] == ["도윤"] and "돌다" not in lemmas(units)


def test_joined_word_is_one_reader_unit_with_its_resolution(base):
    unit = next(u for u in shown_units(S1, base) if u.resolved.lemma == "오색찬란하다")
    assert S1[unit.start : unit.end] == "오색찬란한"


def test_reader_step_gives_the_resolution_of_every_unit(base):
    step = book_steps(f"# 장\n\n{S1}\n")[0]
    glossary = GlossaryRun(term_list(), decisions(correction(S1, "보였다", "쳐다보다")))
    units = reader_step(step, glossary, base)
    assert all(unit.resolved is not None for unit in units)
    assert [unit.lemma for unit in units if unit.kind == "content"][-2:] == ["새", "쳐다보다"]


# --- the app -----------------------------------------------------------------------------

LIVES = "친구가 사는 곳이 좋다."


def make_run_json(run_id, settings):
    """What run.json holds after a terms pass."""
    return {
        "run_id": run_id, "book": "story", "started": "2026-01-01T00:00:00Z", "model": "m",
        "settings": settings, "prompt_version": "p", "code": {"commit": None, "dirty": False},
    }  # fmt: skip


@pytest.mark.parametrize("settings", [{}, {"step_characters": None}, {"step_characters": 0}])
def test_a_run_that_does_not_name_its_step_size_is_refused(tmp_path, settings):
    book = tmp_path / "book.md"
    book.write_text(f"# 장\n\n{LIVES}\n", encoding="utf-8")
    store = RunStore(glossary_dir(book) / "20260101-000000-test")
    store.create(make_run_json(store.run_id, settings))
    store.write_terms(term_list((KIND_NAME, "친구", None)))
    activate_for_whole_book(book, store.run_id)
    with pytest.raises(ValueError, match="run.json does not name the run's step size"):
        GlossaryRun.load(book)


def test_app_chapter_shows_the_glossary_reader_view(tmp_path, lexicon_path):
    text = f"{LIVES} 하늘을 오색찬란한 집에 갔다."
    reader, source = make_reader(tmp_path, lexicon_path, text=f"# 장\n\n{text}\n")
    section = {
        "id": section_id(0, 1, text), "title": "장", "level": "at level", "lost_facts": 0,
        "number": 1, "count": 1, "paragraphs": [text],
    }  # fmt: skip
    book = write_book(source.parent.parent, "book", tmp_path / "run", [section])
    title, body = reader.chapters(book)[0]

    def lemma_rows():
        data = reader.chapter_data(book, 0, title, body)
        return data["version"], {row["lemma"]: row for row in data["words"].values()}

    plain_version, plain = lemma_rows()
    assert "친구" in plain and plain["친구"]["kind"] == "content"
    assert "사다" in plain and "살다" not in plain  # the analyser's reading of 사는
    # marks made on this analysis: a tap on 친구, a check on 사는 and a tap on its ending 는
    before = reader.chapter_data(book, 0, title, body)
    place = {
        row["surface"]: (key, row) for key, row in before["layout"]["words"].items()
    }  # the first sentence's surfaces are distinct
    after_shown = dict(book="book-rewrite", version=plain_version, baseline=None)
    after_shown.update(dict.fromkeys(_SNAPSHOT_FIELDS))
    reader.reading_log.append(
        [
            shown_event(**after_shown, kind=kind, word=place[surface][0], elapsed_ms=elapsed)
            for elapsed, (kind, surface) in enumerate(
                [("tap", "친구"), ("check", "사"), ("tap", "는")], start=1
            )
        ]
    )
    marked = reader.chapter_data(book, 0, title, body)
    assert marked["marks"] == sorted([place["친구"][0], place["는"][0]])
    assert marked["checks"] == [place["사"][0]]
    # an active run of the source book: 친구 is an invented term with a gloss
    store = RunStore(glossary_dir(source) / "20260101-000000-test")
    store.create(make_run_json(store.run_id, {"step_characters": 8000}))
    store.write_terms(term_list((KIND_INVENTED, "친구", "pal")))
    activate_for_whole_book(source, store.run_id)
    named_version, named = lemma_rows()
    # its gloss, then the description the list has of it (the helper's "x")
    assert named["친구"]["kind"] == "name" and named["친구"]["meanings"] == ("pal", "x")
    assert named_version == plain_version  # the same text: recorded marks stay with it
    # an ambiguity record of the retold book: the corrected lemma is shown
    accepted = [correction(LIVES, "사는", "살다").to_json()]
    glossary_dir(book).mkdir()
    record = {"source_run": store.run_id, "accepted": accepted}
    append_jsonl(rewrite_ambiguity_path(book), record)
    corrected_version, corrected = lemma_rows()
    assert "살다" in corrected and "사다" not in corrected and corrected_version == named_version
    # the marks made on the first analysis are still on their words
    corrected_data = reader.chapter_data(book, 0, title, body)
    assert (corrected_data["marks"], corrected_data["checks"]) == (
        marked["marks"],
        marked["checks"],
    )
    # the stored page context resolves with the same view
    chapter = reader.rendered_chapter("book-rewrite", 0)
    layout = chapter["layout"]
    snapshot = page_snapshot(layout, 0, len(layout.groups))
    shown = shown_page(snapshot, chapter["units"], "book-rewrite")
    assert {u.lemma for u in reader.units_of_shown_page(shown)} >= {"살다", "친구"}


def test_a_page_built_while_the_glossary_changes_is_not_saved_as_the_new_glossarys(
    tmp_path, lexicon_path
):
    """A build that started before the term list changed saves its page under the glossary it
    read: after a restart the page is built with the new list, not served stale."""
    reader, book = make_reader(tmp_path, lexicon_path, text=f"# 장\n\n{LIVES}\n")
    title, body = reader.chapters(book)[0]
    store = RunStore(glossary_dir(book) / "20260101-000000-test")
    store.create(make_run_json(store.run_id, {"step_characters": 8000}))
    store.write_terms(term_list((KIND_INVENTED, "친구", "pal")))
    activate_for_whole_book(book, store.run_id)
    text_before_the_change = reader.page_text(book, 0, title, body)
    store.write_terms(term_list((KIND_INVENTED, "친구", "mate")))
    reader.build_page(book, 0, text_before_the_change, None)  # the build ends after the change

    restarted = create_app(reader.settings).state.reader
    words = restarted.chapter_data(book, 0, title, body)["words"].values()
    assert [row["meanings"] for row in words if row["lemma"] == "친구"] == [("mate", "x")]


def test_two_threads_asking_for_the_glossary_at_once_get_the_same_run(tmp_path, lexicon_path):
    """Pages are compared by the glossary object they were built with: a run loaded twice at
    the same stamp would make a page just built look like a page of another text."""
    reader, book = make_reader(tmp_path, lexicon_path, text=f"# 장\n\n{LIVES}\n")
    store = RunStore(glossary_dir(book) / "20260101-000000-test")
    store.create(make_run_json(store.run_id, {"step_characters": 8000}))
    store.write_terms(term_list((KIND_INVENTED, "친구", "pal")))
    activate_for_whole_book(book, store.run_id)
    # Both loads would meet here if two could run at once; one alone gives up waiting.
    both_loading = threading.Barrier(2, timeout=1)
    load_run = reader.load_glossary.__wrapped__

    def load_when_both_are_here_or_alone(*arguments):
        try:
            both_loading.wait()
        except threading.BrokenBarrierError:
            pass
        return load_run(*arguments)

    reader.load_glossary = lru_cache(maxsize=4)(load_when_both_are_here_or_alone)
    loaded = []
    threads = [
        threading.Thread(target=lambda: loaded.append(reader.glossary(book))) for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert loaded[0] is not None and loaded[0] is loaded[1]
