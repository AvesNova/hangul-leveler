"""The rewrite loop's view of the private library: books, their glossary and the learner model,
through the reader, so sections are analysed and scored exactly as the reader shows them."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

from leveler.app.reader import Reader, revision
from leveler.app.settings import AppSettings
from leveler.books.blocks import Block
from leveler.books.glossary.reader import names_up_to
from leveler.books.rewritten import rewritten_slug
from leveler.errors import Refusal
from leveler.learner.current_strength import StrengthLearner

from .difficulty import SectionScorer
from .level import DEFAULT_PARTS, TapChances, reader_level


class Library:
    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.reader = Reader(settings)

    @cached_property
    def learner(self) -> StrengthLearner:
        """The learner model fitted on all current evidence, once: a command scores with one fit
        however much is read meanwhile, and that is the fit a section's record names."""
        learner = self.reader.learner()
        if learner is None:
            raise Refusal("the learner model has no observations to fit")
        return learner

    def book_path(self, slug: str) -> Path:
        path = self.reader.books().get(slug)
        if path is None:
            raise Refusal(f"no book {slug!r} under {self.reader.books_dir}")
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
        learner = self.learner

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
        learner = self.learner
        reading_book = rewritten_slug(glossary_book.parent.name)

        def chances(lemmas):
            words = learner.words_of_spellings([(lemma, "") for lemma in lemmas])
            return (1 - learner.reading(words, None, reading_book)).tolist()

        return chances

    def names(self, glossary_book: Path):
        """A function giving the names and invented terms of `glossary_book` that the reader
        reads a given chapter (0-based) with (`glossary.reader.names_up_to`): one list for every
        section of a chapter, so the rewriter's prompts share it."""
        reader = self.reader
        return names_up_to(
            reader.glossary(glossary_book),
            lambda: reader.resolver(revision(self.settings.lexicon)),
        )

    def learner_fingerprint(self) -> str:
        return self.learner.fingerprint
