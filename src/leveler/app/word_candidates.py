"""The words the five-lane experiment may track for a section, from the reader's own analysis
and forecasts: content words of the section's published text, and quiz-bank words that occur
nowhere in the book (its source or its retelling).

A candidate is a distinct word (`text/lexicon/words.py`): `Candidate.word` is its identity, so
two words that share a spelling are two candidates and can both be tracked. In a section's text
the word of a position is what the section's per-word record says it is, so a section offers
its words only once its text has its record (`has_record`): before that the code's analysis
could name another word of the spelling, and a card of it would never meet its word in the
text. A quiz-bank word, known by its spelling only, is the most basic word the spelling can be.

A candidate needs a frequency rank (for its bucket, and because the learner model can only use
quiz evidence about ranked words) and a dictionary meaning (its gloss: what its card's back
shows when the written text gives no meaning in context, `app/card_back.py`). No model is called
for meanings: a word without a dictionary meaning is left out and counted.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Collection
from pathlib import Path
from threading import Lock

from leveler.app.reader import Reader, revision
from leveler.books.blocks import split_blocks
from leveler.books.rewritten import REWRITE_FILE, glossed_word_spans, rewrite_source
from leveler.lanes.assignment import Candidate
from leveler.learner.quiz_session import QuizBank
from leveler.rewrite.plan import KEEP_GROUPS
from leveler.rewrite.run import SECTIONS_FILE
from leveler.text import tags

EXCLUDED_MET_BEFORE_ITS_SECTION = "occurs_in_a_section_read_before"
MEANINGS_SHOWN = 3  # dictionary meanings joined into a candidate's gloss


class WordCandidates:
    """Builds candidate lists through the reader (`bank`: the quiz's item bank, loaded once)."""

    def __init__(self, reader: Reader, bank: Callable[[], QuizBank]) -> None:
        self.reader = reader
        self.bank = bank
        self.lemma_cache = reader.settings.cache_dir / "word-block" / "chapter-lemmas.json"
        self.chapter_lemmas: dict[str, list[str]] | None = None  # text digest -> lemmas
        self.lock = Lock()
        # (book, its chapters, learner model) and the candidates outside that book
        self.out_of_book: tuple[tuple, list[Candidate]] | None = None

    def frequency_rank(self, lemma: str) -> int | None:
        """The smallest rank over the lexicon's entries of the lemma (as the learner model)."""
        lexicon = self.reader.lexicon(revision(self.reader.settings.lexicon))
        ranks = [entry.rank for entry in lexicon.by_lemma.get(lemma, ()) if entry.rank is not None]
        return min(ranks) if ranks else None

    def has_record(self, book_path: Path, chapter: int) -> bool:
        """Whether the present text of written section `chapter` has its per-word record: only
        then does the section offer words (`in_text`)."""
        return self.reader.has_record(book_path, chapter)

    def in_text(
        self,
        book_path: Path,
        chapter: int,
        tracked: Collection[str],
        sections_before: int = 0,
    ) -> tuple[list[Candidate], dict[str, int]] | None:
        """The section's candidates in reading order, and how many distinct words were left out
        for each reason. None when there is no learner model or no such section. Words that
        also occur in one of the `sections_before` sections read before this one are left out,
        so that a word's next meeting in the text is in its own section. Raises for a section
        whose text has no per-word record (`has_record`)."""
        reader = self.reader
        book = book_path.parent.name
        learner = reader.learner_at_hand()
        rendered = reader.rendered_chapter(book, chapter)
        if learner is None or rendered is None:
            return None
        if not self.has_record(book_path, chapter):
            raise ValueError(f"{book} section {chapter} has no per-word record: no card words")
        layout = rendered["layout"]
        content = [
            (key, unit) for key, unit in rendered["units"].items() if unit.kind == tags.KIND_CONTENT
        ]
        # the reader page's own forecasts: the same number for the same word
        forecasts = reader.chapter_forecasts(book_path, chapter, learner) or {}
        no_tap = [forecasts[key] for key, _ in content]
        glossed_in_paragraph = [glossed_word_spans(text) for text in layout.paragraph_texts]
        glossed = set()
        for key, unit in content:
            place = layout.word_places[key]
            spans = glossed_in_paragraph[place.paragraph]
            if any(start <= place.start < end for start, end in spans):
                glossed.add(unit.resolved.word)
        plan_groups = section_plan_groups(book_path, chapter)
        met_before = self.words_of_sections(book_path, chapter - sections_before, chapter)
        candidates = []
        excluded: Counter = Counter()
        seen = set()
        for (_, unit), probability in zip(content, no_tap, strict=True):
            resolved = unit.resolved
            lemma, word = resolved.lemma, resolved.word
            if word in seen:
                continue
            seen.add(word)  # a word's forecast is that of its first use in the section
            rank = self.frequency_rank(lemma)
            meanings = self.dictionary_meanings(word, resolved.pos)
            if word in tracked:
                excluded["already_tracked"] += 1
            elif word in met_before:
                excluded[EXCLUDED_MET_BEFORE_ITS_SECTION] += 1
            elif word in glossed:
                excluded["shown_with_english_gloss"] += 1
            elif resolved.parts or resolved.entry is None or rank is None:
                excluded["no_frequency_rank_or_compound"] += 1
            elif not meanings:
                excluded["no_dictionary_meaning"] += 1
            else:
                candidates.append(
                    Candidate(
                        word,
                        resolved.pos,
                        rank,
                        1.0 - probability,
                        "; ".join(meanings[:MEANINGS_SHOWN]),
                        plan_groups.get(lemma),
                    )
                )
        return candidates, dict(excluded)

    def dictionary_meanings(self, word: str, word_class: str) -> tuple[str, ...]:
        """The dictionary meanings of a distinct word: its own equivalents when its spelling
        has several distinct words, else the meanings the reader's popup lists for the
        spelling."""
        index = self.reader.lexicon(revision(self.reader.settings.lexicon)).words
        spelling = index.headword(word)
        found = index.word(word)
        if found is not None and len(index.words(spelling)) > 1:
            return found.equivalents
        return self.reader.meanings(spelling, word_class)

    def words_of_sections(self, book_path: Path, first: int, stop: int) -> set[str]:
        """Every distinct word (a compound's parts included) of the published text of sections
        `first` up to (not including) `stop`, as the reader shows them."""
        words: set[str] = set()
        for chapter in range(max(first, 0), stop):
            rendered = self.reader.rendered_chapter(book_path.parent.name, chapter)
            for unit in rendered["units"].values() if rendered else ():
                if unit.kind == tags.KIND_CONTENT:
                    words.add(unit.resolved.word)
                    words.update(unit.resolved.part_words)
        return words

    def first_occurrences(
        self, book_path: Path, chapter: int, words: Collection[str], start: int = 0
    ) -> dict[str, int]:
        """distinct word -> the eojeol position of its first occurrence at or after eojeol
        `start` in the section's published text (0 for the section's first eojeol; eojeol as
        the reader pages them, the unit of `page_group_count`), for those of `words` that occur
        there as a content word outside an English gloss: the occurrences that the reading
        reviews count. Empty when there is no such section."""
        rendered = self.reader.rendered_chapter(book_path.parent.name, chapter)
        if rendered is None:
            return {}
        layout = rendered["layout"]
        groups_of_paragraph: dict[int, list[tuple[int, int, int]]] = {}
        for index, group in enumerate(layout.groups):
            groups_of_paragraph.setdefault(group.paragraph, []).append(
                (group.start, group.end, index)
            )
        glossed_in_paragraph = [glossed_word_spans(text) for text in layout.paragraph_texts]
        wanted = set(words)
        positions: dict[str, int] = {}
        for key, unit in rendered["units"].items():
            word = unit.resolved.word
            if unit.kind != tags.KIND_CONTENT or word not in wanted:
                continue
            place = layout.word_places[key]
            if any(
                gloss_start <= place.start < gloss_end
                for gloss_start, gloss_end in glossed_in_paragraph[place.paragraph]
            ):
                continue
            for group_start, group_end, index in groups_of_paragraph.get(place.paragraph, ()):
                if group_start <= place.start < group_end and index >= start:
                    positions[word] = min(index, positions.get(word, index))
        return positions

    def out_of_text(self, book_path: Path, tracked: Collection[str]) -> list[Candidate] | None:
        """Quiz-bank words with a meaning that occur nowhere in the book or its source, with
        their first-meeting tap chance in the book. None without a learner model."""
        learner = self.reader.learner_at_hand()
        if learner is None:
            return None
        # A block asks for this list at every extra item: the list for a book as it stands
        # under a learner model is made once and kept.
        key = (str(book_path), len(self.reader.chapters(book_path)), learner.fingerprint)
        if self.out_of_book is None or self.out_of_book[0] != key:
            in_book = self.book_lemmas(book_path)
            items = [item for item in self.bank().items if item.gloss and item.word not in in_book]
            words = learner.words_of_spellings([(item.word, item.pos) for item in items])
            no_tap = learner.reading(words, None, book_path.parent.name)
            candidates = [
                Candidate(word, item.pos, item.rank, 1.0 - float(probability), item.gloss)
                for item, word, probability in zip(items, words, no_tap, strict=True)
            ]
            self.out_of_book = (key, candidates)
        return [candidate for candidate in self.out_of_book[1] if candidate.word not in tracked]

    def book_lemmas(self, book_path: Path) -> set[str]:
        """Every lemma (of any kind, compounds' parts included) the reader's analysis finds in
        the book and in the source book it retells. Analysed once per chapter text and kept in
        the cache folder: a whole source book takes a while the first time."""
        lemmas: set[str] = set()
        source = rewrite_source(book_path)
        for path in [book_path] + ([source] if source and source != book_path else []):
            for title, body in self.reader.chapters(path):
                lemmas.update(self.lemmas_of_chapter(path, title, body))
        return lemmas

    def lemmas_of_chapter(self, book_path: Path, title: str, body: str) -> list[str]:
        reader = self.reader
        glossary_book = rewrite_source(book_path) or book_path
        lexicon_revision = revision(reader.settings.lexicon)
        identity = json.dumps([str(glossary_book), title, body, lexicon_revision])
        digest = hashlib.sha256(identity.encode()).hexdigest()
        with self.lock:
            if self.chapter_lemmas is None:
                try:
                    self.chapter_lemmas = json.loads(self.lemma_cache.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    self.chapter_lemmas = {}
            if digest in self.chapter_lemmas:
                return self.chapter_lemmas[digest]
        blocks = [block for block in split_blocks(body, title) if not block.image]
        glossary = reader.glossary(book_path)
        with reader.preparation_lock:  # one analysis at a time, as everywhere in the reader
            analysed = reader.analyse_blocks(
                blocks, glossary, [None] * len(blocks), lexicon_revision
            )
        found = set()
        for units in analysed:
            for unit in units:
                found.add(unit.resolved.lemma)
                found.update(entry.lemma for entry in unit.resolved.parts)
        with self.lock:
            self.chapter_lemmas[digest] = sorted(found)
            self.lemma_cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.lemma_cache.with_suffix(".writing")
            temporary.write_text(
                json.dumps(self.chapter_lemmas, ensure_ascii=False), encoding="utf-8"
            )
            temporary.replace(self.lemma_cache)
        return self.chapter_lemmas[digest]


def section_plan_groups(book_path: Path, chapter: int) -> dict[str, str]:
    """lemma -> its group ("kept", "introduced" or "book") for the words the vocabulary plan
    of the rewritten book's section `chapter` keeps; empty when the run's record is not there."""
    try:
        info = json.loads((book_path.parent / REWRITE_FILE).read_text(encoding="utf-8"))
        section = info["sections"][chapter]["id"]
        with (Path(info["run"]) / SECTIONS_FILE).open(encoding="utf-8") as file:
            records = [json.loads(line) for line in file if line.strip()]
        record = next(record for record in records if record["id"] == section)
        words = record["plan"]["words"]
    except (OSError, ValueError, KeyError, IndexError, TypeError, StopIteration):
        return {}
    return {word["lemma"]: word["group"] for word in words if word["group"] in KEEP_GROUPS}
