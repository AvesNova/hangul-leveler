"""The sets of words whose phrases can be translated (`leveler study translate-phrases`). A word
the dictionary does not have can be among them: it has no phrases."""

from __future__ import annotations

from datetime import datetime

from leveler.app.future_text import FutureText
from leveler.app.reader import Reader, revision
from leveler.app.study_logs import StudyLogs
from leveler.errors import Refusal
from leveler.study.state import StudyState


def words_with_a_card(reader: Reader) -> set[str]:
    return set(StudyState.from_log(reader.study_log).cards)


def words_with_a_seen_answer(reader: Reader, now: datetime) -> set[str]:
    """The words that have a memory: the reader saw their answer in some log."""
    return set(StudyLogs(reader).memories(now).memories)


def most_frequent_words(reader: Reader, count: int) -> set[str]:
    """The first `count` distinct words by the lexicon's frequency rank. Words of one spelling share
    its rank: the most basic comes first."""
    lexicon = reader.lexicon(revision(reader.settings.lexicon))
    index = lexicon.words
    ranked = []
    for spelling, words in index.by_headword.items():
        ranks = [e.rank for e in lexicon.by_lemma.get(spelling, ()) if e.rank is not None]
        if ranks:
            basic = index.default(spelling, "")
            ranked += [(min(ranks), spelling, w.identity != basic, w.identity) for w in words]
    return {identity for *_, identity in sorted(ranked)[:count]}


def words_of_book(reader: Reader, book: str) -> set[str]:
    """The words of a whole book as it is read: of a retold one, its written sections and then the
    source from where they end."""
    books = reader.books()
    if book not in books:
        raise Refusal(f"no book {book!r}; books: {', '.join(books)}")
    texts = FutureText(reader)
    return set(texts.words_ahead(books[book], (0, 0), texts.stamp(books[book])).words)
