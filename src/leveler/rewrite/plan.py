"""The vocabulary plan of a section: which of its hard words code decides to keep, before any
model writes.

The rewriter cannot see the learner model, so the decision that needs it is made here. Every
dictionary word (lemma) of a section falls into one group:

  free        the reader very likely knows it (first-meeting tap chance below `free_tap`);
              never mentioned to the rewriter
  kept        introduced by the plan of an earlier section and still recurring enough to
              be introduced (`kept_must_recur`); it stays in the text
  book        a word the whole book uses very often (`book_word_rate`): mostly the
              vocabulary of its world, which no telling can do without. It stays in the text
              wherever the source uses it, whatever it costs and however soon it recurs
  introduced  new in this section and worth meeting: it recurs soon or often in the book.
              Chosen greedily by keep value per expected tap (the usual rule for a knapsack:
              most value per unit of budget first) until the introduction budget is spent
              (or, with `most_new_words`, that many are chosen)
  replace     everything else: the rewriter is told the reader does not know it and tells the
              story without it, but for a few it has no other way to say

Numbers per lemma:

  tap chance  the learner model's chance that the word's gloss is opened at its first
              appearance here: 1 - P(no tap), a lookup or a check (difficulty.py)
  keep cost   expected taps over all its appearances in the section if it is kept
  keep value  the discounted count of the word's appearances from the section's start on:
              the sum over them of exp(-distance / `keep_scale_eojeol`), distance in eojeol
              from the section's start; ties go to the more common word in general (lower
              frequency rank)

Budget of a section: its target tap rate times its length. The free words' own expected taps
and the kept and book words' cost come off first; `introduction_share` of what is left pays for new
words, the rest is slack for replace words the rewriter has to keep.

Text before: a section is scored after one section's length of the planned sections before
it (`SectionScorer.units_before`), as the rewrite loop and the reader score it. Of those, one
already written counts as written; one not written yet counts as planned (assumption, plans
are made ahead of writing): the kept words' appearances in its source, so a kept word's tap
chance falls along the model's repeat curve. All thresholds are starting values, to be tuned
on the owner's reading.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import exp

from leveler.learner.repeat_curve import PlacedUnit, TextUnits, units_before

from .difficulty import Budget, SectionScorer
from .sections import Chapter, Section, eojeol

FREE = "free"
KEPT = "kept"
INTRODUCED = "introduced"
BOOK = "book"
REPLACE = "replace"
KEEP_GROUPS = (KEPT, INTRODUCED, BOOK)  # their words are the rewriter's words to keep


@dataclass(frozen=True)
class PlanSettings:
    free_tap: float = 0.30  # below this first-meeting tap chance a word is free
    introduction_share: float = 0.6  # of the budget left after free and kept words
    # The keep value is a discounted count (the return of reinforcement learning): an
    # appearance counts exp(-distance / keep_scale_eojeol), about 1 in the section, 0.37 one
    # scale ahead, 0.04 at 10,000 eojeol. One value over all time scales replaces the hard
    # window of 2026-12-20 (a word counted only within the next 1,500 eojeol), which itself
    # replaced a 20,000-eojeol count with kept words kept for good: with that the kept words
    # alone cost more than the budget in 3 of 15 planned sections, and on the section where
    # they cost most the retelling came out at 4.32 expected taps per 100 eojeol against 5.44
    # (three runs each). The scale was chosen on the argument, not on evidence. On plans of
    # Mistborn chapters 1-4 (21 sections) the scale 3,000 used the same budget as the window
    # (planned 3.20 against 3.15 expected taps per 100 eojeol), kept a word 3.1 sections on
    # average against 2.2, and asked 54 times against 65 for an introduced word to go again;
    # written (two sections, three runs each) the text came out 0.29 per 100 harder (about 1.8
    # standard errors), facts and cost the same (private repo, notes/recipe-redesign-2026-12-20).
    keep_scale_eojeol: float = 3000.0
    least_keep_value: float = 3.0  # a word must recur at least this much to be introduced
    most_new_words: int | None = None  # at most this many introduced per section; None: no cap
    # True: the words that recur most are introduced first, whatever they cost; False: the
    # most recurrence per expected tap first, which favours words the reader nearly knows
    most_recurring_first: bool = True
    # Experiment switches of 2026-12-20 (each goes, with the losing option, once decided):
    # False: no word is kept or introduced; every word that is not free is to be replaced
    keep_words: bool = True
    # True: a word introduced earlier is kept in a section only while it still passes the
    # test a new word must pass (`least_keep_value`); otherwise it is to be replaced there
    kept_must_recur: bool = True
    # A hard word the whole book uses at least this often, in uses per 10,000 eojeol, is a
    # book word. At 10 a novel has 7 to 16 of them (three books) and the plan of a section
    # costs 0.1 to 0.3 expected taps per 100 eojeol more; at 5 it has 16 to 57, and one section
    # was planned over the accepted rate. Without book words the retelling put empty words
    # where the story's own things were named: on the section that names them most, two model
    # editors scored every text with book words 3 or 4 of 5 (22 scores) and every text
    # without 2 (10 scores), for 0.5 more expected taps per 100 eojeol (three runs each,
    # private repo, notes/recipe-redesign-2026-12-20).
    book_word_rate: float = 10.0


@dataclass(frozen=True)
class PlannedWord:
    lemma: str
    surface: str  # as first written in the section
    group: str
    tap_chance: float  # at its first appearance in the section
    keep_cost: float  # expected taps over its appearances in the section
    keep_value: float
    in_section: int  # appearances
    in_book: int  # appearances from this section to the end of the book
    rank: int | None  # general frequency rank


@dataclass
class SectionPlan:
    section: Section
    # the target tap rate times the section's length: the expected gloss openings (lookups
    # plus checks) the section may cost
    budget_taps: float
    source_taps: float  # expected taps of the source as it is, after the text before it
    # what the plan scored the section after: the text before it within one section's length,
    # as written or as planned (see the module docstring)
    units_before: tuple[PlacedUnit, ...]
    words: list[PlannedWord] = field(default_factory=list)

    def group(self, name: str) -> list[PlannedWord]:
        return [word for word in self.words if word.group == name]

    def taps(self, name: str) -> float:
        return sum(word.keep_cost for word in self.group(name))

    @property
    def planned_taps(self) -> float:
        """Expected taps if every replace word is replaced by free words at no cost."""
        return self.taps(FREE) + sum(self.taps(name) for name in KEEP_GROUPS)


class BookWords:
    """Where every lemma appears in a book, in eojeol from the book's start (each appearance
    placed at the start of its paragraph, which is exact enough for counting ahead). Chapters
    beyond the book's term list are counted with the list so far (`SectionScorer.for_counting`),
    so the counts there are approximate until the list reaches them."""

    def __init__(self, scorer: SectionScorer, chapters: Sequence[Chapter]):
        self.positions: dict[str, list[int]] = {}
        self.chapter_starts: list[int] = []
        position = 0
        for index, chapter in enumerate(chapters):
            self.chapter_starts.append(position)
            units_of = scorer.for_counting(index).content_units(chapter.paragraphs)
            for paragraph, units in zip(chapter.paragraphs, units_of, strict=True):
                for resolved in units:
                    self.positions.setdefault(resolved.lemma, []).append(position)
                position += eojeol(paragraph)
        self.eojeol = position

    def count(self, lemma: str, start: int) -> int:
        """Appearances of `lemma` in paragraphs starting at eojeol `start` of the book or later."""
        positions = self.positions.get(lemma, [])
        return len(positions) - bisect_left(positions, start)

    def discounted(self, lemma: str, start: int, scale: float) -> float:
        """Appearances of `lemma` from eojeol `start` on, each counted exp(-distance / scale)
        for its distance in eojeol from `start`."""
        positions = self.positions.get(lemma, [])
        return sum(
            exp((start - position) / scale)
            for position in positions[bisect_left(positions, start) :]
        )

    def rate(self, lemma: str) -> float:
        """Appearances of `lemma` per 10,000 eojeol, over the whole book."""
        return 10000 * len(self.positions.get(lemma, [])) / self.eojeol


def plan_sections(
    scorer: SectionScorer,
    book: BookWords,
    sections: Sequence[Section],
    written: Mapping[str, Sequence[str]],
    budget: Budget | None = None,
    settings: PlanSettings | None = None,
) -> list[SectionPlan]:
    """The plan of each section, in reading order: a word introduced in one section is kept in
    the following ones. `sections` are consecutive sections of whole chapters. `written`:
    section id -> the paragraphs of each section already written. A section is scored after
    the sections before it in `sections` (see the module docstring)."""
    budget = budget or Budget()
    settings = settings or PlanSettings()
    target_rate = (budget.target.low + budget.target.high) / 2
    kept: set[str] = set()
    book_words: set[str] = set()  # those met so far
    # per section: its content units as written, or its kept words' as planned
    as_scored: list[TextUnits] = []
    within_chapter: dict[int, int] = {}
    plans = []
    for section in sections:
        start = book.chapter_starts[section.chapter] + within_chapter.get(section.chapter, 0)
        within_chapter[section.chapter] = within_chapter.get(section.chapter, 0) + section.eojeol
        section_scorer = scorer.for_chapter(section.chapter)
        source = section_scorer.text_units(section.paragraphs)
        ranks = {placed.unit.lemma: placed.unit.rank for placed in source.units}
        before = units_before(as_scored)
        difficulty = section_scorer.difficulty(section.paragraphs, before)
        plan = SectionPlan(
            section, target_rate * section.eojeol / 100, difficulty.expected_taps, before
        )
        by_lemma: dict[str, list] = {}
        for word in difficulty.words:
            by_lemma.setdefault(word.lemma, []).append(word)
        candidates = []
        for lemma, uses in by_lemma.items():
            in_book = book.count(lemma, start)
            word = PlannedWord(
                lemma,
                uses[0].surface,
                REPLACE,
                uses[0].tap,
                sum(use.tap for use in uses),
                book.discounted(lemma, start, settings.keep_scale_eojeol),
                len(uses),
                in_book,
                ranks.get(lemma),
            )
            still_worth_it = (
                not settings.kept_must_recur or word.keep_value >= settings.least_keep_value
            )
            if lemma in kept and still_worth_it:
                plan.words.append(_grouped(word, KEPT))
            elif word.tap_chance < settings.free_tap:
                plan.words.append(_grouped(word, FREE))
            elif book.rate(lemma) >= settings.book_word_rate:
                book_words.add(lemma)
                plan.words.append(_grouped(word, BOOK))
            elif lemma in kept or not settings.keep_words:
                plan.words.append(word)
            else:
                candidates.append(word)
        left = plan.budget_taps - plan.taps(FREE) - plan.taps(KEPT) - plan.taps(BOOK)
        to_spend = settings.introduction_share * max(left, 0.0)
        # most keep value per expected tap first; the more common word wins a tie
        candidates.sort(
            key=lambda w: (
                -(w.keep_value if settings.most_recurring_first else w.keep_value / w.keep_cost),
                w.rank is None,
                w.rank or 0,
                w.lemma,
            )
        )
        new_words_left = settings.most_new_words
        for word in candidates:
            worth_it = word.keep_value >= settings.least_keep_value
            room = new_words_left is None or new_words_left > 0
            if worth_it and room and word.keep_cost <= to_spend:
                to_spend -= word.keep_cost
                new_words_left = None if new_words_left is None else new_words_left - 1
                kept.add(word.lemma)
                plan.words.append(_grouped(word, INTRODUCED))
            else:
                plan.words.append(word)
        if section.id in written:
            as_scored.append(section_scorer.text_units(written[section.id]))
        else:
            as_scored.append(source.only(kept | book_words))
        plans.append(plan)
    return plans


def _grouped(word: PlannedWord, group: str) -> PlannedWord:
    return PlannedWord(group=group, **{k: v for k, v in vars(word).items() if k != "group"})


def _word_line(word: PlannedWord) -> str:
    rank = f"rank {word.rank}" if word.rank else "no rank"
    return (
        f"    {word.lemma} ({word.surface}): tap {word.tap_chance:.0%}, cost {word.keep_cost:.2f}, "
        f"here {word.in_section}, keep value {word.keep_value:.1f}, book {word.in_book}, {rank}"
    )


def plan_report(plans: Sequence[SectionPlan], shown: int = 40) -> str:
    """The plans as text: per section its budget, each group's expected taps and words (at
    most `shown` per group, the costliest first)."""
    lines = ["An expected tap is an expected gloss opening: a lookup or a check."]
    for plan in plans:
        section = plan.section
        lines.append(
            f"\n{section.id}  {section.title}: {section.eojeol} eojeol; source "
            f"{plan.source_taps:.1f} expected taps ({100 * plan.source_taps / section.eojeol:.1f}"
            f"/100); budget {plan.budget_taps:.1f}"
        )
        lines.append(
            f"  if every replace word goes: {plan.planned_taps:.1f} expected taps "
            f"({100 * plan.planned_taps / section.eojeol:.1f}/100) = free "
            f"{plan.taps(FREE):.1f} + kept {plan.taps(KEPT):.1f} + book {plan.taps(BOOK):.1f} + "
            f"introduced {plan.taps(INTRODUCED):.1f}; slack for replace words that stay "
            f"{plan.budget_taps - plan.planned_taps:.1f}"
        )
        for name in (INTRODUCED, KEPT, BOOK, REPLACE):
            words = sorted(plan.group(name), key=lambda w: -w.keep_cost)
            total = sum(w.keep_cost for w in words)
            uses = sum(w.in_section for w in words)
            lines.append(f"  {name}: {len(words)} words, {uses} uses, {total:.1f} expected taps")
            lines += [_word_line(word) for word in words[:shown]]
            if len(words) > shown:
                lines.append(f"    ... and {len(words) - shown} more")
    return "\n".join(lines)
