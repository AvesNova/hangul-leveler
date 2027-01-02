"""What starts at a check (preparation/decide.py), on invented statuses: every piece whose
prerequisites are done, within its part's depth, by its route."""

from leveler.preparation.books import AS_WRITTEN, RETOLD
from leveler.preparation.decide import WITHOUT_MODEL, Work, decide
from leveler.preparation.parts import (
    AMBIGUITY,
    BREAKS,
    CHAPTER_PARTS,
    CHAPTER_QUIZ,
    PARTS,
    QUESTIONS,
    RECORD,
    RETELLING,
    TERM_LIST,
)
from leveler.preparation.settings import BATCH, DIRECT, PreparationSettings
from leveler.preparation.states import (
    AT_ONCE,
    DONE,
    FAILED_STATE,
    NOT_STARTED,
    ON_PAGE_VIEW,
    RUNNING,
    STOPPED,
    WAITING,
    BookStatus,
    PartState,
    SectionStatus,
)

SETTINGS = PreparationSettings()


def book(published: int, planned: int, chapters: int = 20, per_chapter: int = 2) -> BookStatus:
    """`published` sections with every part done, then `planned` ones whose questions may start
    (their chapter parts done, the quizzes too), `per_chapter` sections to a source chapter."""
    chapters_cut = (published + planned + per_chapter - 1) // per_chapter
    states = [PartState(DONE)] * chapters_cut + [PartState(NOT_STARTED)] * (chapters - chapters_cut)
    chapter_states = {part: list(states) for part in CHAPTER_PARTS}
    status = BookStatus("story", "story-rewrite", RETOLD, chapter_states)
    for number in range(published + planned):
        done = number < published
        parts = {part: PartState(DONE if done else WAITING) for part in PARTS}
        if not done:
            parts[QUESTIONS] = PartState(NOT_STARTED)
            if number == published:
                parts[RETELLING] = PartState(WAITING)  # until its questions are done
        status.sections.append(
            SectionStatus(number, f"s{number}", number // per_chapter, parts, published=done)
        )
    return status


def due(status, reader, page_view=False) -> dict[str, Work]:
    chapter_sections = [2.0] * len(status.chapter_states[TERM_LIST])
    return {w.part: w for w in decide(status, reader, SETTINGS, page_view, chapter_sections)}


def test_the_retelling_starts_while_fewer_than_the_old_buffer_follow_the_reader():
    for reader in range(0, 12):
        status = book(published=10, planned=6)
        status.sections[10].parts[RETELLING] = PartState(NOT_STARTED)
        work = due(status, reader)
        ahead_of_reader = 10 - 1 - reader  # written sections after the one shown
        assert (RETELLING in work) == (ahead_of_reader < 7), reader
        if RETELLING in work:
            assert work[RETELLING].pieces == ("s10",)  # one rewriter: the next section only
            assert work[RETELLING].routes == ((DIRECT if ahead_of_reader < 2 else BATCH),)


def test_the_questions_go_one_section_deeper_and_together():
    status = book(published=10, planned=6)
    work = due(status, reader=4)  # depth of the questions: 4 + 8 = 12
    assert work[QUESTIONS].pieces == ("s10", "s11", "s12")
    assert work[QUESTIONS].routes == (BATCH, BATCH, BATCH)
    assert RETELLING not in work  # waits for its questions
    work = due(status, reader=7)
    # each by its own distance: within 3 sections direct, the ones after batched
    assert work[QUESTIONS].pieces == ("s10", "s11", "s12", "s13", "s14", "s15")
    assert work[QUESTIONS].routes == (DIRECT, BATCH, BATCH, BATCH, BATCH, BATCH)
    assert work[QUESTIONS].describe() == (
        "questions of s10 by direct; s11, s12, s13, s14, s15 by batch"
    )


def test_money_goes_to_the_pieces_nearest_the_reader_and_the_rest_waits():
    status = book(published=10, planned=6)
    status.money_left = 0.35  # the questions' ceiling is $0.15: two of them fit
    held: list[str] = []
    sizes = [2.0] * len(status.chapter_states[TERM_LIST])
    work = {w.part: w for w in decide(status, 4, SETTINGS, False, sizes, held)}
    assert work[QUESTIONS].pieces == ("s10", "s11")
    assert held == [
        "questions of s12 waits for money: its ceiling is $0.15, $0.050 is left under the "
        "reader's and the book's ceilings"
    ]


def test_work_in_progress_is_not_started_twice():
    status = book(published=10, planned=6)
    status.at_work = {QUESTIONS: ["s10"]}
    assert QUESTIONS not in due(status, reader=4)


def test_a_failure_is_due_by_its_kind():
    status = book(published=10, planned=0)
    status.sections[9].parts[RECORD] = PartState(FAILED_STATE, "lost", retry=ON_PAGE_VIEW)
    assert RECORD not in due(status, reader=8)
    assert due(status, reader=8, page_view=True)[RECORD].retried
    status.sections[9].parts[RECORD] = PartState(FAILED_STATE, "network back", retry=AT_ONCE)
    assert due(status, reader=8)[RECORD].pieces == ("s9",)


def test_a_record_that_stopped_is_made_without_a_model_and_other_stops_wait():
    status = book(published=10, planned=1)
    status.sections[8].parts[RECORD] = PartState(STOPPED, "ceiling")
    status.sections[9].parts[RECORD] = PartState(STOPPED, "ceiling")
    status.sections[9].parts[AMBIGUITY] = PartState(STOPPED, "ceiling")
    status.sections[10].parts[QUESTIONS] = PartState(STOPPED, "permanent")
    work = due(status, reader=5)
    assert work[RECORD] == Work(RECORD, ("s8", "s9"), (WITHOUT_MODEL, WITHOUT_MODEL))
    assert AMBIGUITY not in work and QUESTIONS not in work


def test_the_records_of_every_section_whose_text_exists_go_in_one_work():
    status = book(published=10, planned=0)
    for number in (7, 8, 9):
        status.sections[number].parts[RECORD] = PartState(NOT_STARTED)
    work = due(status, reader=6)
    assert work[RECORD].pieces == ("s7", "s8", "s9")
    assert work[RECORD].routes == (DIRECT, DIRECT, BATCH)  # each by its own distance


def test_a_chapter_not_yet_cut_is_rated_when_its_first_section_comes_within_depth():
    status = book(published=10, planned=0)  # chapters 0 to 4 cut, two sections each
    work = due(status, reader=1)  # depth of the breaks: 1 + 8 = 9; chapter 5 starts at 10
    assert BREAKS not in work
    work = due(status, reader=2)
    assert work[BREAKS].pieces == (5,) and work[TERM_LIST].pieces == (5,)
    work = due(status, reader=5)  # chapters 5 and 6 (sections 10 to 13 expected)
    assert work[BREAKS].pieces == (5, 6)
    assert work[TERM_LIST].pieces == (6,)  # the list is extended through the last one due


def test_a_chapter_part_at_work_or_waiting_starts_nothing():
    status = book(published=10, planned=0)
    status.chapter_states[TERM_LIST][5] = PartState(RUNNING)
    status.at_work = {TERM_LIST: [5]}
    assert TERM_LIST not in due(status, reader=3)


def test_a_book_read_as_written_is_decided_like_a_retold_one():
    retold, as_written = book(published=3, planned=6), book(published=3, planned=6)
    as_written.reading = AS_WRITTEN
    assert due(as_written, reader=1) == due(retold, reader=1)
    assert due(as_written, reader=1)  # something to start


def test_a_chapter_before_the_one_the_reading_began_at_is_never_due():
    status = book(published=4, planned=0)
    for section in status.sections:
        section.source_chapter += 1  # the reading began at chapter 1 (chapter 0: front matter)
    status.chapter_states[BREAKS][0] = PartState(NOT_STARTED)
    assert 0 not in due(status, reader=None).get(BREAKS, Work(BREAKS, (), ())).pieces


def test_a_chapters_quiz_goes_by_the_place_of_the_chapters_last_section():
    status = book(published=10, planned=6)  # two sections to a chapter: chapter 2 ends with 5
    status.chapter_states[CHAPTER_QUIZ] = [PartState(NOT_STARTED)] * 20
    work = due(status, reader=5)  # depth of the quizzes: 5 + 8 = 13
    # the chapters of published sections too, not those behind the reader, nor one with no section
    assert work[CHAPTER_QUIZ].pieces == (2, 3, 4, 5, 6)
    assert work[CHAPTER_QUIZ].routes == (DIRECT, DIRECT, BATCH, BATCH, BATCH)
    assert due(status, reader=6)[CHAPTER_QUIZ].pieces == (3, 4, 5, 6)


def test_a_chapters_quiz_reserves_its_own_ceiling():
    status = book(published=10, planned=0)
    status.chapter_states[CHAPTER_QUIZ] = [PartState(NOT_STARTED)] * 20
    status.money_left = 2.5 * SETTINGS.ceilings(RETOLD)[CHAPTER_QUIZ]
    assert due(status, reader=0)[CHAPTER_QUIZ].pieces == (0, 1)
