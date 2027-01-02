"""The two counts of a word's earlier uses, the same in the reader and in the rewrite loop: its
repeat count, the uses within one section's length of text before it, read or not; and its lasting
count, the meetings passed in what was read and the uses in the text between."""

import json
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from uuid import uuid4

import numpy as np
import pytest

from leveler.app import reader as reader_module
from leveler.app.reader import Reader
from leveler.app.settings import AppSettings
from leveler.books.blocks import page_group_count
from leveler.books.rewritten import REWRITE_FILE, section_id
from leveler.learner.current_strength import StrengthLearner
from leveler.learner.lasting_count import TextRead
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.repeat_curve import REPEAT_WINDOW_EOJEOL
from leveler.rewrite.library import Library
from leveler.rewrite.run import SECTIONS_FILE
from leveler.rewrite.sections import Section
from private_repo import answer_read_before, current_format_repo

NOTHING_READ = TextRead({}, {})


class MadeUpLearner:
    """The shared scorer over made-up readings: no-tap 0.5 at repeat count 0, 0.75 at 1, and
    so on; `of_passed`: at the lasting count instead. `read`: what was read."""

    def __init__(self, read=NOTHING_READ, of_passed=False):
        self.read = read
        self.of_passed = of_passed

    forecast_reading = StrengthLearner.forecast_reading
    unit_no_tap = StrengthLearner.unit_no_tap
    unit_outcomes = StrengthLearner.unit_outcomes

    def reading_outcomes(self, words, passed, repeats=None, book=None):
        """(tap, check, no tap): the gloss is opened half by lookups, half by checks."""
        opened = np.array([0.5 / (1 + count) for count in (passed if self.of_passed else repeats)])
        return np.column_stack((opened / 2, opened / 2, 1 - opened))


SCHOOL = "학교에 갔다."
HOME = "집에 갔다."
START = datetime(2026, 12, 1, tzinfo=UTC)


def _settings(tmp_path, lexicon_path) -> AppSettings:
    private = current_format_repo(tmp_path / "private")
    answer_read_before(private, "story")
    return AppSettings(
        lexicon=lexicon_path,
        private_repo=private,
        data_dir=tmp_path,
        observations=tmp_path / "no-observations.jsonl",
        facts=tmp_path / "no-facts.json",
        cache_dir=tmp_path / "cache",
        prepare_plans_on_startup=False,
    )


def _write_rewrite(settings: AppSettings, second_section: str, second_source: str | None = None):
    """A source book and its rewrite: section 0 (school, then home), section 1
    (`second_section`) and section 2 (school). The source says the same, but `second_source` in
    place of section 1 if given."""
    books = settings.private_repo / "books"
    told_from = second_source or second_section
    source = books / "story" / "book.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        f"# 하나\n\n{SCHOOL}\n\n{HOME}\n\n{told_from}\n\n# 둘\n\n{SCHOOL}",
        encoding="utf-8",
    )
    rewrite = books / "story-rewrite" / "book.md"
    rewrite.parent.mkdir(parents=True, exist_ok=True)
    texts = [(0, 1, f"{SCHOOL}\n\n{HOME}"), (0, 2, second_section), (1, 1, SCHOOL)]
    rewrite.write_text(
        "\n\n".join(f"# {chapter}-{number}\n\n{text}" for chapter, number, text in texts),
        encoding="utf-8",
    )
    sections = [
        {"id": section_id(*text), "title": f"{text[0]}-{text[1]}", "ends_chapter": ends_chapter}
        for text, ends_chapter in zip(texts, (False, True, True), strict=True)
    ]
    sources = [[SCHOOL, HOME], [told_from], [SCHOOL]]
    records = [
        {"id": section["id"], "source": source}
        for section, source in zip(sections, sources, strict=True)
    ]
    run = settings.private_repo / "rewrites" / "story" / "reading"
    run.mkdir(parents=True, exist_ok=True)
    (run / SECTIONS_FILE).write_text("".join(json.dumps(r) + "\n" for r in records))
    info = {"source_book": "story", "run": "run", "sections": sections}
    (rewrite.parent / REWRITE_FILE).write_text(json.dumps(info), encoding="utf-8")
    return source, rewrite


def _cut(*chapter_zero: list[str]) -> list[Section]:
    """The source cut into sections: chapter 0 as given, chapter 1 whole."""
    count = len(chapter_zero)
    return [
        *(Section(0, "하나", n, count, tuple(texts)) for n, texts in enumerate(chapter_zero, 1)),
        Section(1, "둘", 1, 1, (SCHOOL,)),
    ]


AS_RETOLD = _cut([SCHOOL, HOME], [SCHOOL])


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


def _reader(settings: AppSettings, learner: MadeUpLearner | None = None) -> Reader:
    reader = Reader(settings)
    reader.load_model = lambda *evidence: learner or MadeUpLearner()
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


def test_only_the_chapters_within_reach_are_part_of_a_page(tmp_path, lexicon_path, monkeypatch):
    monkeypatch.setattr(reader_module, "TEXT_BEFORE_EOJEOL", REPEAT_WINDOW_EOJEOL)
    settings = _settings(tmp_path, lexicon_path)
    long_section = " ".join(["집에"] * REPEAT_WINDOW_EOJEOL)
    _, rewrite = _write_rewrite(settings, long_section)
    reader = _reader(settings)
    title, body = reader.chapters(rewrite)[2]
    before = reader.page_text(rewrite, 2, title, body).before
    # section 1 alone is that long: section 0, and its 학교, are too far back
    assert [index for index, *_ in before] == [1]
    assert _school(_page(reader, rewrite, 2)) == 0.5


def test_the_reader_and_the_rewrite_loop_score_a_section_alike(tmp_path, lexicon_path):
    settings = _settings(tmp_path, lexicon_path)
    source, rewrite = _write_rewrite(settings, SCHOOL)
    reader = _reader(settings)
    page = _page(reader, rewrite, 2)

    library = Library(settings)
    library.reader.load_model = lambda *evidence: MadeUpLearner()
    scorer = library.scorer(source, AS_RETOLD)
    before = scorer.units_before([(s.id, s.paragraphs) for s in AS_RETOLD[:2]])
    assert scorer.difficulty([SCHOOL], before).expected_taps == pytest.approx(
        page["difficulty"]["expected_lookups"]
    )


def _lasting(read: TextRead) -> MadeUpLearner:
    return MadeUpLearner(read, of_passed=True)


def _passed(no_tap: float) -> int:
    """The lasting count a made-up forecast was made at."""
    return round(0.5 / (1 - no_tap)) - 1


# What was read of the retold story (학교 in sections 0, 1 and 2, once each; 집 in section 0): the
# passed meetings of 학교 and the places; and then the lasting count of 학교 in section 2 and of 집
# if it came there.
READING_STATES = {
    "nothing read": (0, {}, 2, 1),
    "met in another book": (5, {"other": {0: {0}}}, 7, 1),
    "section 0 read": (1, {"story-rewrite": {0: {0, 2}}}, 2, 0),
    "only the page of 학교 in section 0 read": (1, {"story-rewrite": {0: {0}}}, 2, 1),
    "section 0 read, 학교 opened": (0, {"story-rewrite": {0: {0, 2}}}, 1, 0),
    "both read": (2, {"story-rewrite": {0: {0, 2}, 1: {0}}}, 2, 0),
    "section 0 skipped, 1 read": (1, {"story-rewrite": {1: {0}}}, 1, 0),
}


@pytest.mark.parametrize("state", READING_STATES)
def test_no_use_before_a_section_is_counted_twice_in_the_reader_or_the_rewrite_loop(
    tmp_path, lexicon_path, state
):
    """Read text is counted by what was read, the text from there to the section by its uses."""
    met, places, expected, expected_home = READING_STATES[state]
    settings = _settings(tmp_path, lexicon_path)
    source, rewrite = _write_rewrite(settings, SCHOOL)
    (school,) = {
        unit.unit.word
        for unit in _reader(settings)
        .placed_content_once(2, *_reader(settings).chapters(rewrite)[2], None, None, None)
        .units
        if unit.unit.lemma == "학교"
    }
    read = TextRead({school: met}, places)

    page = _page(_reader(settings, _lasting(read)), rewrite, 2)
    assert _passed(_school(page)) == expected

    library = Library(settings)
    library.reader.load_model = lambda *evidence: _lasting(read)
    for sections in (AS_RETOLD, _cut([SCHOOL, HOME, SCHOOL]), _cut([SCHOOL], [HOME, SCHOOL])):
        scorer = library.scorer(source, sections)
        before = scorer.units_before([(s.id, s.paragraphs) for s in sections[:-1]])
        words = {word.lemma: word.tap for word in scorer.difficulty([SCHOOL, HOME], before).words}
        assert _passed(1 - words["학교"]) == expected
        assert _passed(1 - words["집"]) == expected_home


def test_what_was_read_is_found_in_the_source_however_it_is_cut(tmp_path, lexicon_path):
    """Section 1 was told from four eojeol and its retelling of two was read to the half."""
    settings = _settings(tmp_path, lexicon_path)
    twice = f"{HOME} {HOME}"
    source, _ = _write_rewrite(settings, HOME, second_source=twice)
    library = Library(settings)

    def shares(read, *chapter_zero):
        sections = _cut(*chapter_zero)
        found = library.read_shares(source, sections, TextRead({}, {"story-rewrite": read}))
        return [found[section.id] for section in sections]

    half = {0: {0, 2}, 1: {0}}
    assert shares(half, [SCHOOL, HOME], [twice]) == [1, Fraction(1, 2), 0]
    assert shares(half, [SCHOOL, HOME, twice]) == [Fraction(6, 8), 0]
    assert shares(half, [SCHOOL], [HOME, twice]) == [1, Fraction(4, 6), 0]
    assert shares({1: {0}}, [SCHOOL, HOME], [twice]) == [0, Fraction(1, 2), 0]  # 0 skipped
    assert shares({**half, 2: {0}}, [SCHOOL], [HOME, twice]) == [1, 1, Fraction(1, 2)]
    assert shares({}, [SCHOOL, HOME, twice]) == [0, 0]


def test_text_not_read_counts_from_further_back_than_one_sections_length(tmp_path, lexicon_path):
    settings = _settings(tmp_path, lexicon_path)
    long_section = " ".join(["집에"] * (REPEAT_WINDOW_EOJEOL + 1))
    source, rewrite = _write_rewrite(settings, long_section)
    page = _page(_reader(settings, _lasting(NOTHING_READ)), rewrite, 2)
    assert _passed(_school(page)) == 1  # the one in section 0

    library = Library(settings)
    library.reader.load_model = lambda *evidence: _lasting(NOTHING_READ)
    sections = _cut([SCHOOL, HOME], [long_section])
    scorer = library.scorer(source, sections)
    before = scorer.units_before([(s.id, s.paragraphs) for s in sections[:-1]])
    (school,) = [w.tap for w in scorer.difficulty([SCHOOL], before).words if w.lemma == "학교"]
    assert _passed(1 - school) == 1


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
    scorer = library.scorer(source, AS_RETOLD)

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
    scorer = library.scorer(source, AS_RETOLD)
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
