"""The numbers the preparation decides with (docs/preparation.md): what the reader needs, how
long and how much each part takes, the ceilings, and the pace of the free retries.

The part times and costs are medians of the pilot book's ledger (2026-12-26, one part of one
section, or of one chapter for the chapter parts, from its first call's start to its last call's
end): breaks 2.3 minutes in a batch and 0.5 direct; questions 5.7 and 1.8; retelling 25 and 9;
ambiguity 1.6 and 0.1; record 0.6 direct (a batch is assumed to take as long as the ambiguity
answers'). A record's cost is of one section of the 2026-12-26 rehearsal, its words and its
grammar calls ($0.028 in a batch, twice that direct): the ledger's earlier records had no grammar
call. The term list was never timed per chapter: 5 minutes is a guess. The questions were timed
and priced when each section's questions held a quiz too, so theirs are upper bounds. A chapter
quiz's cost is the test of 2027-01-02 (40 questions on each of two chapters, $0.017 in batches,
twice that direct); its minutes are a guess from the 48,000 tokens its writer writes. The reading
pace is
the fast end of the owner's page views (the gaps between opening one section and the next are
24 to 40 minutes when read in one sitting); a faster pace prepares further ahead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from leveler.preparation.books import AS_WRITTEN, RETOLD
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

BATCH = "batch"
DIRECT = "direct"

# How a part is batched
AUTO = "auto"
ALWAYS = "always"
NEVER = "never"


@dataclass(frozen=True)
class PartCost:
    """One piece of a part (a section, or a chapter of a chapter part): its minutes and US
    dollars by route."""

    batch_minutes: float
    direct_minutes: float
    batch_usd: float
    direct_usd: float

    def minutes(self, route: str) -> float:
        return self.batch_minutes if route == BATCH else self.direct_minutes

    def usd(self, route: str) -> float:
        return self.batch_usd if route == BATCH else self.direct_usd


def _parts() -> dict[str, PartCost]:
    return {
        TERM_LIST: PartCost(5.0, 5.0, 0.033, 0.033),  # direct only so far
        BREAKS: PartCost(2.3, 0.5, 0.070, 0.078),
        CHAPTER_QUIZ: PartCost(8.0, 6.0, 0.017, 0.034),
        QUESTIONS: PartCost(5.7, 1.8, 0.0084, 0.0159),
        RETELLING: PartCost(25.1, 9.1, 0.0369, 0.0802),
        AMBIGUITY: PartCost(1.6, 0.1, 0.0008, 0.0013),
        RECORD: PartCost(1.6, 0.6, 0.028, 0.056),
    }


def _ceilings() -> dict[str, float]:
    # US dollars one piece may cost in all, every try counted: about five times the median
    # direct cost and above the most any piece has cost so far (the retelling: the owner's
    # $0.40 a section, 2026-12-25, five times its median; one Opus-era section cost $0.70)
    return {
        TERM_LIST: 0.25,
        BREAKS: 0.50,
        # six times its direct cost: room for a writer's reply and an option repair that both
        # reach the output limit ($0.05 each, direct), with the filters after them
        CHAPTER_QUIZ: 0.20,
        QUESTIONS: 0.15,
        RETELLING: 0.40,
        AMBIGUITY: 0.05,
        RECORD: 0.25,
    }


@dataclass(frozen=True)
class PreparationSettings:
    # How far ahead a book is written: the furthest section after the one being read whose
    # retelling may be started. The parts before the retelling are started as much earlier as
    # they take (preparation/depth.py).
    sections_written_ahead: int = 7
    # Sections the reader must never wait for: the next one
    reader_sections: int = 1
    reading_minutes_per_section: float = 30.0
    parts: dict[str, PartCost] = field(default_factory=_parts)
    # part -> "auto", "always" or "never" in batches (depth.route): as the owner set them
    # (rewrite/step_settings.py), read with the settings of a check (work.Inputs.settings)
    batching: dict[str, str] = field(default_factory=lambda: dict.fromkeys(PARTS, AUTO))
    ceilings_usd: dict[str, float] = field(default_factory=_ceilings)
    # The retelling of a book read as written (no rewriter call: one fact check of the source
    # text, often a stored reply; under a cent so far)
    as_written_retelling_usd: float = 0.05
    # Every part of every book of the reader (one reader: all the books) in the last
    # `reader_window_hours`, the work under way counted at its pieces' ceilings
    reader_usd_per_window: float = 3.0
    reader_window_hours: float = 24.0
    # Every part of one book in all (experiments not counted): a base and so much per prepared
    # section (`book_ceiling`), so a runaway on a young book is caught early
    book_base_usd: float = 1.0
    book_usd_per_section: float = 0.20
    # The home page warns from this share of any ceiling
    ceiling_warning_share: float = 0.8
    books_at_once: int = 1  # wanted books prepared at the same time
    # Free failures (nothing paid): the probe of the provider is tried again after these many
    # seconds, then every last one, each spread by up to `free_retry_spread` either way; a
    # retry-after the server asked for is waited out first
    free_retry_seconds: tuple[float, ...] = (1.0, 5.0, 15.0, 60.0, 300.0, 1200.0, 3600.0)
    free_retry_spread: float = 0.2
    # A provider that fails again this soon after a probe was answered goes on from the probes
    # it took, so a fault the probe does not see (an overloaded model) is not tried every second
    free_retry_memory_seconds: float = 3600.0
    # A page view probes a provider waited for at most this often
    page_view_probe_seconds: float = 30.0
    # More wall time than this between two looks of the server's probe loop: the computer slept,
    # and the schedule of every provider waited for starts again from its fast end
    slept_seconds: float = 60.0

    def ceilings(self, reading: str) -> dict[str, float]:
        """part -> US dollars one piece of it may cost, for a book of this `reading`."""
        if reading == AS_WRITTEN:
            return {**self.ceilings_usd, RETELLING: self.as_written_retelling_usd}
        return dict(self.ceilings_usd)


def book_ceiling(settings: PreparationSettings, prepared_sections: int) -> float:
    """The book's ceiling in US dollars after `prepared_sections`: the sections whose retelling
    is done (published), or, of a book read as written, whose record is done (its retelling
    costs almost nothing)."""
    return settings.book_base_usd + settings.book_usd_per_section * prepared_sections


def section_cost_usd(settings: PreparationSettings, with_chapter: bool) -> float:
    """What one section of a retold book costs at the parts' median direct costs (`parts`),
    with its chapter's parts (term list, breaks) or not. A book read as written costs less."""
    parts = [part for part in PARTS if with_chapter or part not in CHAPTER_PARTS]
    return sum(settings.parts[part].direct_usd for part in parts)


def check_settings(settings: PreparationSettings) -> PreparationSettings:
    """`settings`, or ValueError naming the numbers that clash: settings under which a new book
    could not get through its sections at the parts' median costs, so that work would wait for
    ever (docs/preparation.md, "Ceilings and failures"). The rule, for either reading:

    - every piece's ceiling fits in the reader's window (else it never starts);
    - the book's base holds a first section with its chapter at median costs plus the largest
      piece ceiling (so every piece of the first section fits after what came before it);
    - the book's ceiling grows per prepared section by at least what a section costs at median
      costs without its chapter's parts (so the room does not shrink section by section)."""
    clashes = []
    largest = max(
        (value, part, reading)
        for reading in (RETOLD, AS_WRITTEN)
        for part, value in settings.ceilings(reading).items()
    )
    if largest[0] > settings.reader_usd_per_window:
        clashes.append(
            f"the {largest[1]} ceiling of ${largest[0]:.2f} ({largest[2]}) is more than the "
            f"reader's ${settings.reader_usd_per_window:.2f} per {settings.reader_window_hours:g} "
            "hours"
        )
    first = section_cost_usd(settings, with_chapter=True)
    if settings.book_base_usd < first + largest[0]:
        clashes.append(
            f"book_base_usd ${settings.book_base_usd:.2f} is less than a first section with its "
            f"chapter at median costs (${first:.3f}) plus the largest piece ceiling "
            f"(${largest[0]:.2f}, the {largest[1]} of a book {largest[2]})"
        )
    each = section_cost_usd(settings, with_chapter=False)
    if settings.book_usd_per_section < each:
        clashes.append(
            f"book_usd_per_section ${settings.book_usd_per_section:.2f} is less than a section "
            f"costs at median costs without its chapter's parts (${each:.3f})"
        )
    if clashes:
        raise ValueError(
            "the preparation settings would keep a new book waiting for ever: " + "; ".join(clashes)
        )
    return settings


def preparation_settings() -> PreparationSettings:
    """The settings the preparation runs with, checked (`check_settings`)."""
    return check_settings(PreparationSettings())
