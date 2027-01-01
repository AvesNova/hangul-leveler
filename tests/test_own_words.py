"""A book's own words (its names and invented words) as words of the strength model: their
identity, their two lexical columns, their evidence and forecasts, and every place they stay out
of."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from glossary_runs import activate_for_whole_book
from leveler.app.future_text import FutureText
from leveler.app.reader import Reader
from leveler.books.glossary.store import RunStore, glossary_dir
from leveler.books.glossary.terms import KIND_ALIAS, KIND_INVENTED, Term, TermList
from leveler.books.glossary.terms import KIND_NAME as TERM_NAME
from leveler.books.read_before import NotAnswered
from leveler.books.rewritten import source_book
from leveler.learner.current_strength import fit_strength_learner
from leveler.learner.event_replay import READING, READING_GROUP, Occasion
from leveler.learner.features import OWN_WORD_CATEGORIES, LexicalDesign, WordFeatureSource
from leveler.learner.own_words import as_read, book_of, is_own, own_word
from leveler.learner.reading_evidence import reading_evidence
from leveler.rewrite.library import Library
from leveler.rewrite.sections import Section
from leveler.text.lexicon.words import spelled
from leveler.text.names import term_of
from leveler.text.tags import KIND_CONTENT, KIND_GRAMMAR, KIND_NAME, KIND_TITLE
from names_in_text import resolved_name
from test_current_strength import NOW
from test_reading_log import make_reader
from test_repeat_window import MadeUpLearner
from test_word_record import page_of, whole_section_read

MINJI, CITY = "민지", "루미나크"


def test_an_own_word_is_its_source_book_and_its_term():
    minji = own_word("story", MINJI)
    assert minji == own_word("story-rewrite", MINJI) == "own:story:민지"
    assert minji != own_word("other", MINJI) and minji != own_word("story", "민지 언니")
    assert is_own(minji) and book_of(minji) == "story"
    assert not is_own(spelled(MINJI)) and not is_own("krdict:102")
    assert source_book("story") == source_book("story-rewrite") == "story"


def test_a_unit_is_read_as_the_model_reads_it():
    name = resolved_name(MINJI)
    assert name.word == ""
    assert as_read(name, KIND_NAME, "story-rewrite").word == own_word("story", MINJI)
    assert as_read(name, KIND_CONTENT, "story") is name
    assert as_read(name, KIND_GRAMMAR, "story") is as_read(name, KIND_TITLE, "story") is None


def test_a_term_is_the_first_morpheme_without_what_is_attached():
    name = resolved_name(MINJI).unit
    (stem,) = name.morphs
    attached = replace(name, morphs=(stem, replace(stem, form="네", tag="XSN")))
    assert term_of(attached) == term_of(name) == MINJI


def read_before(book: str) -> bool:
    """`read` was read before, `new` was not; no other book has an answer."""
    if book not in ("read", "new"):
        raise NotAnswered(book)
    return book == "read"


def test_an_own_word_has_its_category_alone_and_no_part_in_the_scaling(lexicon):
    source = WordFeatureSource(lexicon, {}, read_before)
    ordinary = [spelled(lemma) for lemma in sorted(lexicon.by_lemma)[:20]]
    names = [own_word("read", MINJI), own_word("new", MINJI)]
    design = LexicalDesign(source, [*ordinary, *names])
    alone = LexicalDesign(source, ordinary)
    both = design.transform([names[1], *ordinary, names[0]])
    np.testing.assert_array_equal(both[1:-1], alone.transform(ordinary))
    dictionary_columns = both.shape[1] - len(OWN_WORD_CATEGORIES)
    assert not both[[0, -1], :dictionary_columns].any()
    assert not both[1:-1, dictionary_columns:].any()
    assert both[-1, dictionary_columns:].tolist() == [1, 0]
    assert both[0, dictionary_columns:].tolist() == [0, 1]


def test_the_category_of_a_book_without_an_answer_raises(lexicon):
    words = [spelled(lemma) for lemma in sorted(lexicon.by_lemma)[:3]]
    design = LexicalDesign(WordFeatureSource(lexicon, {}, read_before), words)
    with pytest.raises(NotAnswered, match="the book third has no answer"):
        design.transform([own_word("third", MINJI)])
    without_answers = LexicalDesign(WordFeatureSource(lexicon, {}), words)
    with pytest.raises(ValueError, match="no answers about books read before"):
        without_answers.transform([own_word("read", MINJI)])


def test_a_new_name_is_forecast_by_the_names_of_the_books_read_or_not_read_before(lexicon):
    """Names of `read` are never opened and those of `new` always: a name never met is forecast
    by its book's category, and the two categories move apart from one prior."""
    words = [spelled(lemma) for lemma in sorted(lexicon.by_lemma)[:12]]
    events = []
    for book, outcome in (("read", "no_tap"), ("new", "tap")):
        names = [own_word(book, f"이름{number}") for number in range(15)]
        for index, word in enumerate([*names, *words]):
            opened = outcome if is_own(word) else ("tap", "no_tap")[index % 2]
            at = NOW + timedelta(minutes=index)
            events.append(
                Occasion(
                    word,
                    READING,
                    at,
                    at,
                    opened == "no_tap",
                    ((READING_GROUP, opened),),
                    book=book,
                    repeat_count=0,
                    passed_meetings=0,
                    place=(0, index),
                )
            )
    learner = fit_strength_learner(WordFeatureSource(lexicon, {}, read_before), events)
    unmet = [own_word("read", "새이름"), own_word("new", "새이름")]
    # with one offset (the same book), so that the categories alone differ
    of_read, of_new = learner.reading(unmet, [0, 0], book="new")
    assert of_read > 0.5 > of_new
    with pytest.raises(NotAnswered, match="third"):
        learner.reading([own_word("third", "새이름")], [0], book="new")


@pytest.fixture
def story(tmp_path, lexicon_path) -> tuple[Reader, object]:
    """A chapter with a listed name, twice, an alias of it and an invented word, beside ordinary
    words; its reader forecasts with a made-up learner."""
    text = f"# 장\n\n{MINJI}가 학교에 갔다. {MINJI}는 {CITY}를 보았다.\n\n순이가 집에 왔다."
    reader, book = make_reader(tmp_path, lexicon_path, text)
    store = RunStore(glossary_dir(book) / "20260101-000000-test")
    store.create({"run_id": store.run_id, "settings": {"step_characters": 8000}})
    store.write_terms(
        TermList(
            [
                Term(MINJI, TERM_NAME, "a made-up girl", 1, 0),
                Term("순이", KIND_ALIAS, "another form", 1, 0, alias_of=MINJI),
                Term(CITY, KIND_INVENTED, "a made-up city", 1, 0, gloss="glow moth"),
            ]
        )
    )
    activate_for_whole_book(book, store.run_id)
    reader.load_model = lambda *evidence: MadeUpLearner()
    reader.learner()
    return reader, book


def test_a_pages_names_are_forecast_at_their_own_counts_and_are_no_counted_words(story):
    reader, book = story
    page = page_of(reader, book)
    names = [word for word in page["words"].values() if word["kind"] == "name"]
    assert [word["lemma"] for word in names] == [MINJI, MINJI, CITY, "순이"]
    # the made-up learner: 0.5 at the first use of a word, 0.75 at the next; an alias is its own
    assert [word["baseline"] for word in names] == [0.5, 0.75, 0.5, 0.5]
    assert {word["word"] for word in names} == {None}  # nothing to mark, study or look up
    content = [word for word in page["words"].values() if word["kind"] == "content"]
    difficulty = page["difficulty"]
    assert difficulty["content_tokens"] == len(content)
    assert difficulty["expected_lookups"] == pytest.approx(
        sum(1 - word["baseline"] for word in [*names, *content])
    )


class AskedAbout(MadeUpLearner):
    """Notes the own words it is asked to forecast."""

    def __init__(self):
        super().__init__()
        self.own = set()

    def reading_outcomes(self, words, *counts, **named):
        self.own |= {word for word in words if is_own(word)}
        return super().reading_outcomes(words, *counts, **named)


def test_the_page_and_the_checks_of_a_retelling_ask_about_the_books_own_names(story):
    reader, book = story
    learner = AskedAbout()
    reader.load_model = lambda *evidence: learner
    reader.reading_log.append(whole_section_read(reader, book))  # evidence for another model
    reader.learner()
    names = {own_word("book", term) for term in (MINJI, CITY, "순이")}
    learner.own.clear()
    page_of(reader, book)
    assert learner.own == names

    library = Library(reader.settings)
    library.reader.load_model = lambda *evidence: learner
    text = [f"{MINJI}는 {CITY}를 보았다.", "순이가 집에 왔다."]
    scorer = library.scorer(book, [Section(0, "장", 1, 1, tuple(text))])
    for scores in (scorer, scorer.for_chapter(0), scorer.for_counting(0)):
        learner.own.clear()
        scores.difficulty(text, [])
        assert learner.own == names


def test_a_page_read_is_evidence_about_its_names_and_about_no_word_a_quiz_asks(story):
    reader, book = story
    events = whole_section_read(reader, book)
    own = [
        row.word for row in reading_evidence(events, reader.units_of_shown_page) if is_own(row.word)
    ]
    assert sorted(own) == sorted(own_word("book", term) for term in (MINJI, MINJI, CITY, "순이"))
    reader.reading_log.append(events)
    assert len(reader.measurements()) > len(own) == 4
    asked = {row.word for row in reader.measurements_by_spelling()}
    assert "학교" in asked and not asked & {MINJI, CITY, "순이"}


def test_the_words_studied_from_the_text_ahead_hold_no_names(story, tmp_path):
    reader, book = story
    words = FutureText(reader).chapter_words(book, 0).words
    assert spelled("학교") in words
    assert not [word for word in words if is_own(word) or not word]
    assert len(words) == page_of(reader, book)["difficulty"]["content_tokens"]


def test_a_retold_books_names_are_those_of_its_source(tmp_path, lexicon_path):
    """The evidence of a page of the retelling is about the source book's own words."""
    from test_word_record import reader_with_dictionary, retold_book

    reader = reader_with_dictionary(tmp_path, lexicon_path)
    retold = retold_book(reader, [f"{MINJI}가 눈을 보았다."])
    source = reader.books_dir / "story" / "book.md"
    for path in (source, retold):
        events = whole_section_read(reader, path)
        evidence = reading_evidence(events, reader.units_of_shown_page)
        assert [row.word for row in evidence if is_own(row.word)] == ["own:story:민지"]
