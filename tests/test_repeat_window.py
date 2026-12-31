"""A word's repeat count counts its lemma's uses within one section's length of text before it,
read or not: the same in the reader and in the rewrite loop."""

import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import numpy as np
import pytest

from leveler.app.reader import Reader
from leveler.app.settings import AppSettings
from leveler.books.blocks import page_group_count
from leveler.books.rewritten import REWRITE_FILE, section_id
from leveler.learner.current_strength import StrengthLearner
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.repeat_curve import REPEAT_WINDOW_EOJEOL
from leveler.rewrite.library import Library
from private_repo import current_format_repo


class MadeUpLearner:
    """The shared scorer over made-up readings: no-tap 0.5 at repeat count 0, 0.75 at 1, and
    so on."""

    forecast_reading = StrengthLearner.forecast_reading
    unit_no_tap = StrengthLearner.unit_no_tap
    unit_outcomes = StrengthLearner.unit_outcomes

    def reading_outcomes(self, words, repeats=None, book=None):
        """(tap, check, no tap): the gloss is opened half by lookups, half by checks."""
        opened = np.array([0.5 / (1 + count) for count in repeats])
        return np.column_stack((opened / 2, opened / 2, 1 - opened))


SCHOOL = "학교에 갔다."
HOME = "집에 갔다."
START = datetime(2026, 12, 1, tzinfo=UTC)


def _settings(tmp_path, lexicon_path) -> AppSettings:
    return AppSettings(
        lexicon=lexicon_path,
        private_repo=current_format_repo(tmp_path / "private"),
        data_dir=tmp_path,
        observations=tmp_path / "no-observations.jsonl",
        facts=tmp_path / "no-facts.json",
        cache_dir=tmp_path / "cache",
        prepare_plans_on_startup=False,
    )


def _write_rewrite(settings: AppSettings, second_section: str):
    """A source book and its rewrite: section 0 (school, then home), section 1
    (`second_section`) and section 2 (school)."""
    books = settings.private_repo / "books"
    source = books / "story" / "book.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(f"# 하나\n\n{SCHOOL}\n\n# 둘\n\n{SCHOOL}", encoding="utf-8")
    rewrite = books / "story-rewrite" / "book.md"
    rewrite.parent.mkdir(parents=True, exist_ok=True)
    texts = [(0, 1, f"{SCHOOL}\n\n{HOME}"), (0, 2, second_section), (1, 1, SCHOOL)]
    rewrite.write_text(
        "\n\n".join(f"# {chapter}-{number}\n\n{text}" for chapter, number, text in texts),
        encoding="utf-8",
    )
    sections = [
        {"id": section_id(chapter, number, text), "title": f"{chapter}-{number}", "quiz": []}
        for chapter, number, text in texts
    ]
    info = {"source_book": "story", "run": "run", "sections": sections}
    (rewrite.parent / REWRITE_FILE).write_text(json.dumps(info), encoding="utf-8")
    return source, rewrite


def _read_up_to(reader: Reader, chapter: int, end: int, minutes: int) -> None:
    """The reader completes a page of the rewrite ending at page group `end` of `chapter`."""
    event = ReadingEvent(
        id=uuid4(),
        visit=uuid4(),
        book="story-rewrite",
        chapter=chapter,
        version="a" * 16,
        time=START + timedelta(minutes=minutes),
        elapsed_ms=0,
        kind="advance",
        page_view=uuid4(),
        start=max(end - 2, 0),
        end=end,
    )
    reader.reading_log.append([event])


def _reader(settings: AppSettings) -> Reader:
    reader = Reader(settings)
    reader.load_model = lambda *evidence: MadeUpLearner()
    reader.learner()  # the server fits when it starts; a page is built with the model at hand
    return reader


def _page(reader: Reader, path, chapter: int) -> dict:
    title, body = reader.chapters(path)[chapter]
    return reader.chapter_data(path, chapter, title, body)


def _school(page: dict) -> float:
    (baseline,) = [word["baseline"] for word in page["words"].values() if word["lemma"] == "학교"]
    return baseline


def test_page_groups_count_a_chapter_as_the_reader_pages_it():
    assert page_group_count(f"{SCHOOL}\n\n{HOME}", "t") == 4


def test_uses_before_a_section_count_read_or_not(tmp_path, lexicon_path):
    settings = _settings(tmp_path, lexicon_path)
    _, rewrite = _write_rewrite(settings, SCHOOL)
    reader = _reader(settings)
    # 학교 twice in the sections before section 2, both within the window
    assert _school(_page(reader, rewrite, 2)) == pytest.approx(1 - 0.5 / 3)
    # reading them changes nothing: read text counts like unread text
    _read_up_to(reader, 0, 2, minutes=1)
    _read_up_to(reader, 1, 2, minutes=2)
    assert [_school(_page(reader, rewrite, c)) for c in (1, 2)] == [
        0.75,
        pytest.approx(1 - 0.5 / 3),
    ]


def test_only_the_chapters_within_one_sections_length_are_part_of_a_page(tmp_path, lexicon_path):
    settings = _settings(tmp_path, lexicon_path)
    long_section = " ".join(["집에"] * REPEAT_WINDOW_EOJEOL)
    _, rewrite = _write_rewrite(settings, long_section)
    reader = _reader(settings)
    title, body = reader.chapters(rewrite)[2]
    before = reader.page_text(rewrite, 2, title, body).before
    # section 1 alone fills the window: section 0, and its 학교, are too far back
    assert [index for index, *_ in before] == [1]
    assert _school(_page(reader, rewrite, 2)) == 0.5


def test_the_reader_and_the_rewrite_loop_score_a_section_alike(tmp_path, lexicon_path):
    settings = _settings(tmp_path, lexicon_path)
    source, rewrite = _write_rewrite(settings, SCHOOL)
    reader = _reader(settings)
    page = _page(reader, rewrite, 2)

    library = Library(settings)
    library.reader.load_model = lambda *evidence: MadeUpLearner()
    scorer = library.scorer(source)
    before = scorer.units_before([[SCHOOL, HOME], [SCHOOL]])
    assert scorer.difficulty([SCHOOL], before).expected_taps == pytest.approx(
        page["difficulty"]["expected_lookups"]
    )


def test_a_sections_page_is_built_again_when_text_before_it_changes(tmp_path, lexicon_path):
    settings = _settings(tmp_path, lexicon_path)
    _, rewrite = _write_rewrite(settings, SCHOOL)
    reader = _reader(settings)
    before = _page(reader, rewrite, 2)
    # its refresh in the background is done before the text changes: run after, it would save
    # the page of the new text, which the restarted reader below must not find
    reader.background.wait()
    assert _school(before) == pytest.approx(1 - 0.5 / 3)
    title, body = reader.chapters(rewrite)[2]
    restarted = _reader(settings)
    assert restarted.saved_page(rewrite, 2, restarted.page_text(rewrite, 2, title, body))

    _write_rewrite(settings, HOME)  # section 1 no longer has 학교; section 2 is as it was
    assert reader.chapters(rewrite)[2] == (title, body)
    # on disk: the page saved after the old section 1 is not the page after the new one
    restarted = _reader(settings)
    assert restarted.saved_page(rewrite, 2, restarted.page_text(rewrite, 2, title, body)) is None
    # in memory: the page is built again
    after = _page(reader, rewrite, 2)
    assert after["version"] == before["version"] and _school(after) == 0.75


def test_the_rewrite_loop_reads_the_terms_listed_by_the_end_of_a_sections_chapter(
    tmp_path, lexicon_path
):
    from glossary_runs import activate_for_whole_book
    from leveler.books.glossary.store import RunStore, glossary_dir
    from leveler.books.glossary.terms import KIND_NAME, Proposal, TermList

    settings = _settings(tmp_path, lexicon_path)
    source, _ = _write_rewrite(settings, SCHOOL)
    store = RunStore(glossary_dir(source) / "20260101-000000-test")
    store.create({"run_id": store.run_id, "settings": {"step_characters": 8000}})
    terms = TermList()
    terms.fold([Proposal(KIND_NAME, "학교", "a made-up name")], 2, 1)  # listed in chapter 1
    store.write_terms(terms)
    activate_for_whole_book(source, store.run_id)

    library = Library(settings)
    library.reader.load_model = lambda *evidence: MadeUpLearner()
    scorer = library.scorer(source)

    def content_lemmas(chapter: int) -> list[str]:
        (units,) = scorer.for_chapter(chapter).content_units([SCHOOL])
        return [unit.lemma for unit in units]

    assert "학교" in content_lemmas(0)  # not a name yet: a word to score
    assert "학교" not in content_lemmas(1)


def test_a_chapter_beyond_the_books_list_is_refused_except_for_counting_the_books_words(
    tmp_path, lexicon_path
):
    """A list accepted through chapter 0 of a book of two chapters: the reader and the rewrite
    loop read chapter 0 with it and refuse chapter 1; only the count of the whole book's words
    reads chapter 1, with the list so far."""
    from leveler.books.glossary.reader import ChapterBeyondList
    from leveler.books.glossary.rewrite_view import load_rewrite_glossary
    from leveler.books.glossary.store import RunStore, glossary_dir, set_active
    from leveler.books.glossary.terms import KIND_NAME, Proposal, TermList

    settings = _settings(tmp_path, lexicon_path)
    source, rewrite = _write_rewrite(settings, SCHOOL)
    store = RunStore(glossary_dir(source) / "20260101-000000-test")
    store.create({"run_id": store.run_id, "settings": {"step_characters": 8000}})
    terms = TermList()
    terms.fold([Proposal(KIND_NAME, "학교", "a made-up name")], 1, 0)
    store.write_terms(terms)
    set_active(glossary_dir(source), store.run_id, 0)

    library = Library(settings)
    library.reader.load_model = lambda *evidence: MadeUpLearner()
    scorer = library.scorer(source)
    beyond = "chapter 1 is beyond the book's term list, which is accepted through chapter 0"

    def content_lemmas(chapter_scorer) -> list[str]:
        (units,) = chapter_scorer.content_units([SCHOOL])
        return [unit.lemma for unit in units]

    assert "학교" not in content_lemmas(scorer.for_chapter(0))
    with pytest.raises(ChapterBeyondList, match=beyond):
        scorer.for_chapter(1)
    assert "학교" not in content_lemmas(scorer.for_counting(1))  # the list so far
    names = library.names(source)
    assert names(0) == ("학교",)
    with pytest.raises(ChapterBeyondList, match=beyond):
        names(1)

    reader = library.reader
    assert _page(reader, source, 0)["words"]
    with pytest.raises(ChapterBeyondList, match=beyond):
        _page(reader, source, 1)
    # the retold book holds a section of chapter 1: it has no list to be read with either
    with pytest.raises(ChapterBeyondList, match=beyond):
        load_rewrite_glossary(rewrite)
    set_active(glossary_dir(source), store.run_id, 1)  # the list reaches the chapter
    assert _page(_reader(settings), source, 1)["words"]
    assert load_rewrite_glossary(rewrite) is not None
