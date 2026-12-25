"""The rewrite loop's view of the private library: books, their glossary and the learner model,
through the reader, so sections are analysed and scored exactly as the reader shows them."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from leveler.app.reader import Reader, revision
from leveler.app.settings import AppSettings
from leveler.books.blocks import Block
from leveler.books.rewritten import rewritten_slug

from .difficulty import SectionScorer
from .level import DEFAULT_PARTS, TapChances, reader_level


class Library:
    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.reader = Reader(settings)

    def book_path(self, slug: str) -> Path:
        path = self.reader.books().get(slug)
        if path is None:
            raise SystemExit(f"no book {slug!r} under {self.reader.books_dir}")
        return path

    def scorer(self, glossary_book: Path) -> SectionScorer:
        """Scores text with `glossary_book`'s names list and the learner model fitted on all
        current evidence, forecasting reading in the book's rewrite (its own tap-rate offset
        once it has been read). Text of a chapter (`SectionScorer.for_chapter`) reads the
        terms listed by the end of that chapter, as the reader shows the rewrite, and fails for
        a chapter the list is not accepted through; otherwise every term. Counting the whole
        book's words (`SectionScorer.for_counting`) reads a chapter beyond the list with every
        term listed so far."""
        reader = self.reader
        glossary = reader.glossary(glossary_book)
        lexicon_revision = revision(self.settings.lexicon)
        learner = reader.learner()
        if learner is None:
            raise SystemExit("the learner model has no observations to fit")

        def analysis(step: int | None):
            def analyse(paragraphs: list[str]):
                blocks = [Block(paragraph, scored=True) for paragraph in paragraphs]
                steps = [step] * len(blocks)
                return reader.analyse_blocks(blocks, glossary, steps, lexicon_revision)

            return analyse

        def chapter_analysis(chapter: int):
            return analysis(glossary.last_step_through_chapter(chapter) if glossary else None)

        def counting_analysis(chapter: int):
            through = glossary.accepted_through_chapter if glossary else None
            if through is not None and chapter > through:
                return analysis(None)  # beyond the list: every term listed so far
            return chapter_analysis(chapter)

        reading_book = rewritten_slug(glossary_book.parent.name)

        def forecast_reading(before, units):
            return learner.forecast_reading(before, units, reading_book)

        return SectionScorer(analysis(None), forecast_reading, chapter_analysis, counting_analysis)

    def reader_level(
        self,
        glossary_book: Path,
        parts: Sequence[str] = DEFAULT_PARTS,
    ) -> str:
        """The reader's description with the named parts of their level (level.py), from the
        learner model's first-meeting tap chances in `glossary_book`'s rewrite."""
        return reader_level(
            self.reader.lexicon(revision(self.settings.lexicon)),
            self.tap_chances(glossary_book),
            parts=parts,
        )

    def tap_chances(self, glossary_book: Path) -> TapChances:
        """A function giving the learner model's first-meeting tap chance of each lemma (in
        dictionary form) in `glossary_book`'s rewrite."""
        learner = self.reader.learner()
        if learner is None:
            raise SystemExit("the learner model has no observations to fit")
        reading_book = rewritten_slug(glossary_book.parent.name)

        def chances(lemmas):
            words = learner.words_of_spellings([(lemma, "") for lemma in lemmas])
            return (1 - learner.reading(words, None, reading_book)).tolist()

        return chances

    def names(self, glossary_book: Path):
        """A function giving the names and invented terms of `glossary_book` (the terms the
        reader treats as names) first listed in a chapter up to the given one (0-based): one
        list for every section of a chapter, so the rewriter's prompts share it, and nothing
        from later chapters. A chapter the list is not accepted through fails
        (`ChapterBeyondList`)."""
        glossary = self.reader.glossary(glossary_book)
        terms = glossary.terms if glossary else None
        named = [t for t in terms if not terms.is_title(t)] if terms else []

        def up_to(chapter: int) -> tuple[str, ...]:
            if glossary:
                glossary.check_chapter(chapter)
            return tuple(sorted(t.term for t in named if t.chapter <= chapter))

        return up_to

    def learner_fingerprint(self) -> str:
        learner = self.reader.learner()
        return learner.fingerprint if learner else ""
