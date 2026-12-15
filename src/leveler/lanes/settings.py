"""Names and settings of the five-lane experiment, in one place.

Lanes (4 tracked words each per reading section):
  A  flashcards, word not in the book's text
  B  flashcards, word in the text; the scheduler is not told about reading
  C  flashcards, word in the text; every reading of the word is a review in the scheduler
  D  word in the text, no flashcards
  E  word not in the text, no flashcards
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

LANE_A, LANE_B, LANE_C, LANE_D, LANE_E = "A", "B", "C", "D", "E"
IN_TEXT_LANES = (LANE_B, LANE_C, LANE_D)
OUT_OF_TEXT_LANES = (LANE_A, LANE_E)
CARD_LANES = (LANE_A, LANE_B, LANE_C)
TIMED_LANES = (LANE_B, LANE_C)  # lanes with a timing arm
READING_REVIEW_LANE = LANE_C

POOL_IN_TEXT = "in_text"
POOL_OUT_OF_TEXT = "out_of_text"

# Timing arm of a lane B or C word: its first card comes in the block before the section that
# contains it is read, or in the block right after that section.
TIMING_PRE_TEACH = "pre_teach"
TIMING_AFTER = "after"


@dataclass(frozen=True)
class LaneSettings:
    """Every number of the experiment. The whole record is written into each assignment and
    block start, and `desired_retention` into every scheduling decision."""

    words_per_lane: int = 4
    # Forecast tap chance (at assignment) a tracked word must lie in; the later bands are tried
    # in turn, and logged, when a band holds too few in-text candidates.
    tap_chance_bands: tuple[tuple[float, float], ...] = (
        (0.10, 0.70),
        (0.05, 0.85),
        (0.02, 0.95),
        (0.0, 1.0),
    )
    desired_retention: float = 0.80  # the same in every lane
    pre_teach_probability: float = 0.5
    probe_delay_days: tuple[float, float] = (1.0, 7.0)  # drawn log-uniformly between these
    probe_verified_share: float = 0.30  # probes that reveal the answer and ask right or wrong
    showings_per_card_per_block: int = 3
    block_share_of_reading_time: float = 0.20
    fallback_block_seconds: float = 300.0  # the block's budget when no page time was logged
    # A page left open counts at most this long towards a section's reading time.
    longest_counted_page_seconds: float = 600.0

    def to_dict(self) -> dict:
        return asdict(self)
