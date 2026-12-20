"""Names and settings of the five-lane experiment, in one place.

Lanes (6 tracked words each per reading section):
  A  flashcards, word not in the book's text
  B  flashcards, word in the text; the scheduler is not told about reading
  C  flashcards, word in the text; every reading of the word is a review in the scheduler
  D  word in the text, no flashcards
  E  word not in the text, no flashcards

A word of lane B or C has a first card that comes a random number of sections before the
word's section (its lead: the block before section T - L is read, T the word's section; lead 0
is the block right before the section) or in the block after the section (`after`). The
chance the word's gloss is opened when it is met then depends on the state of its card.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

LANE_A, LANE_B, LANE_C, LANE_D, LANE_E = "A", "B", "C", "D", "E"
IN_TEXT_LANES = (LANE_B, LANE_C, LANE_D)
OUT_OF_TEXT_LANES = (LANE_A, LANE_E)
CARD_LANES = (LANE_A, LANE_B, LANE_C)
TIMED_LANES = (LANE_B, LANE_C)  # lanes whose first card is timed
READING_REVIEW_LANE = LANE_C

POOL_IN_TEXT = "in_text"
POOL_OUT_OF_TEXT = "out_of_text"

# When the first card of a lane B or C word may be shown: with a lead of some sections before
# the word's section, or in the block after that section.
FIRST_CARD_LEAD = "lead"
FIRST_CARD_AFTER = "after"

# Half an hour: the expected time from a block to the next one when the reading time of the
# section just read is not known.
FALLBACK_EXPECTED_RETURN_SECONDS = 1800.0


@dataclass(frozen=True)
class LaneSettings:
    """Every number of the experiment. The whole record is written into each assignment and
    block start, and `desired_retention` into every scheduling decision."""

    words_per_lane: int = 6
    # Forecast tap chance (at assignment; the chance its gloss is opened, by a lookup or a
    # check) a tracked word must lie in; the later bands are tried
    # in turn, and logged, when a band holds too few in-text candidates.
    tap_chance_bands: tuple[tuple[float, float], ...] = (
        (0.10, 0.70),
        (0.05, 0.85),
        (0.02, 0.95),
        (0.0, 1.0),
    )
    desired_retention: float = 0.80  # the same in every lane
    # The leads (sections before the word's section) a first card may have, drawn uniformly
    # among those that are still possible when the word is assigned.
    lead_sections: tuple[int, ...] = (0, 2, 4, 6)
    first_card_after_probability: float = 0.2  # else the first card has a lead
    probe_delay_days: tuple[float, float] = (1.0, 7.0)  # drawn log-uniformly between these
    extra_reveal_share: float = 0.30  # extra items that have a reveal (the meaning, second tap)
    # Other items that must be shown in a block between two showings of one word.
    items_between_showings: int = 2
    # A card due within this many seconds is waited for: due probes are shown as spacers.
    seconds_worth_waiting: float = 60.0
    # A card failed (graded Again, after corrections) this many times in one block is set aside
    # for the rest of that block: a leech. 8 is Anki's default leech threshold; there it counts
    # a card's lapses over its whole life, here the failures within one block.
    leech_failures_per_block: int = 8
    # The expected time until the next block when no page time was logged for the section.
    fallback_expected_return_seconds: float = FALLBACK_EXPECTED_RETURN_SECONDS
    # A page left open counts at most this long towards a section's reading time.
    longest_counted_page_seconds: float = 600.0

    def to_dict(self) -> dict:
        return asdict(self)
