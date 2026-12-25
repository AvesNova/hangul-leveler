"""The parts of a section's preparation, in the order their prerequisites put them
(docs/preparation.md).

A part is a named piece of work with prerequisites. Two parts belong to a chapter of the source
book, four to a section of the text the reader reads:

    term_list   the term list reaches the section's source chapter (terms pass, recall check,
                acceptance)
    breaks      the break ratings of the source chapter, from which its sections are cut
    questions   the section's fact checks and held-out quiz, written from the source text
    retelling   the section retold to the reader's level and published; of a book read as
                written, its source text published as it is (no rewriter)
    ambiguity   the ambiguity answers of the text that is read (names or words)
    record      the per-word record of the text that is read (books/word_record.py)

`experiment` books a paid call that belongs to no part: a typed experiment over a book.
"""

from __future__ import annotations

TERM_LIST = "term_list"
BREAKS = "breaks"
QUESTIONS = "questions"
RETELLING = "retelling"
AMBIGUITY = "ambiguity"
RECORD = "record"
EXPERIMENT = "experiment"

PARTS = (TERM_LIST, BREAKS, QUESTIONS, RETELLING, AMBIGUITY, RECORD)
CHAPTER_PARTS = (TERM_LIST, BREAKS)

# part -> the parts it needs done first (of the same section, or of its chapter).
PREREQUISITES: dict[str, tuple[str, ...]] = {
    TERM_LIST: (),
    BREAKS: (),
    QUESTIONS: (TERM_LIST, BREAKS),
    RETELLING: (TERM_LIST, BREAKS, QUESTIONS),  # and the section before: its context
    AMBIGUITY: (TERM_LIST, RETELLING),
    RECORD: (RETELLING, AMBIGUITY),
}

# What the reader needs of a section before it is offered (and offers card words): its text,
# retold or as written, and its per-word record. The quiz comes with the retelling.
READER_NEEDS = (RETELLING, RECORD)

# Parts a later part goes on without when they stopped (a ceiling, a permanent failure): a
# record is made without the ambiguity answers that could not be had. The tolerance of the
# ambiguity pass is this: none of its answers are needed, so the reader is never kept waiting
# for them.
TOLERATED = (AMBIGUITY,)
