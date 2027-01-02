"""The parts of a section's preparation, in the order their prerequisites put them
(docs/preparation.md).

A part is a named piece of work with prerequisites. Three parts belong to a chapter of the
source book, four to a section of the text the reader reads:

    term_list   the term list reaches the section's source chapter (terms pass, recall check,
                acceptance)
    breaks      the break ratings of the source chapter, from which its sections are cut
    chapter_quiz  the held-out quiz of the source chapter, written from its source text and asked
                at the chapter's end (rewrite/chapter_quiz.py)
    questions   the section's fact checks, written from the source text
    retelling   the section retold to the reader's level and published; of a book read as
                written, its source text published as it is (no rewriter)
    ambiguity   the ambiguity answers of the text that is read (names or words)
    record      the per-word record of the text that is read (books/word_record.py)

`experiment` books a paid call that belongs to no part: a typed experiment over a book.
"""

from __future__ import annotations

TERM_LIST = "term_list"
BREAKS = "breaks"
CHAPTER_QUIZ = "chapter_quiz"
QUESTIONS = "questions"
RETELLING = "retelling"
AMBIGUITY = "ambiguity"
RECORD = "record"
EXPERIMENT = "experiment"

PARTS = (TERM_LIST, BREAKS, CHAPTER_QUIZ, QUESTIONS, RETELLING, AMBIGUITY, RECORD)
CHAPTER_PARTS = (TERM_LIST, BREAKS, CHAPTER_QUIZ)

# part -> the parts it needs done first (of the same section, or of its chapter).
PREREQUISITES: dict[str, tuple[str, ...]] = {
    TERM_LIST: (),
    BREAKS: (),
    # the list's names are masked in the quiz; the breaks say which section ends the chapter
    CHAPTER_QUIZ: (TERM_LIST, BREAKS),
    QUESTIONS: (TERM_LIST, BREAKS),
    # and the section before: its context. The chapter's quiz is needed by its last section only,
    # so that the reader never comes to the end of a chapter before its quiz is made.
    RETELLING: (TERM_LIST, BREAKS, QUESTIONS, CHAPTER_QUIZ),
    AMBIGUITY: (TERM_LIST, RETELLING),
    RECORD: (RETELLING, AMBIGUITY),
}

# What the reader needs of a section before it is offered (and offers card words): its text,
# retold or as written, and its per-word record.
READER_NEEDS = (RETELLING, RECORD)

# Parts a later part goes on without when they stopped (a ceiling, a permanent failure): a
# record is made without the ambiguity answers that could not be had. The tolerance of the
# ambiguity pass is this: none of its answers are needed, so the reader is never kept waiting
# for them. (A chapter's last section is retold without a quiz that stopped, but not without its
# other prerequisites: states.py.)
TOLERATED = (AMBIGUITY,)
