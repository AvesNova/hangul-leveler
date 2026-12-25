"""Random assignment of a section's tracked words to lanes, with every probability recorded.

Steps for one section (all draws come from one generator, seeded with a logged seed, in the
order written here, so an assignment can be reproduced from its log line):

1. In-text pool: the section's candidates whose forecast tap chance lies in the first band of
   `LaneSettings.tap_chance_bands` that holds enough of them (the last band if none does).
2. Buckets: the pool's median frequency rank splits "common" (rank at or below it) from
   "rare"; its median tap chance splits "easy" (at or below it) from "hard". Four buckets.
3. In-text words: `bucket_quotas` spreads the number wanted evenly over the buckets as far as
   their sizes allow; each bucket's words are drawn uniformly without replacement.
4. Lanes: the drawn words, bucket after bucket (each bucket in drawn order, which is random),
   are dealt round-robin to a random permutation of the pool's lanes. Every word therefore has
   the same chance of each lane, and each lane gets as equal a share of every bucket as the
   counts allow.
5. Out-of-text words: the out-of-text candidates in the same band, put in the buckets made by
   the in-text medians, drawn and dealt the same way.
6. Per word, in dealt order (in-text first): for lanes B and C one uniform number, below
   `first_card_after_probability` meaning the first card comes after the section (always drawn,
   even when the section is already opened or read); then, when it comes with a lead, one
   integer index into the leads that are still possible (those `<= sections_before`); then the
   probe delay (log-uniform).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from leveler.lanes.settings import (
    FIRST_CARD_AFTER,
    FIRST_CARD_LEAD,
    IN_TEXT_LANES,
    OUT_OF_TEXT_LANES,
    POOL_IN_TEXT,
    POOL_OUT_OF_TEXT,
    TIMED_LANES,
    LaneSettings,
)

BUCKETS = ("common/easy", "common/hard", "rare/easy", "rare/hard")


@dataclass(frozen=True)
class Candidate:
    """A word that may be tracked: its forecast and frequency at assignment time."""

    word: str
    part_of_speech: str | None
    frequency_rank: int
    # the learner model's chance that the gloss is opened at a first meeting: 1 - P(no tap),
    # a lookup or a check
    tap_chance: float
    # The word's dictionary meaning: what an extra item reveals, and a card when no use of
    # the word in the written text has a stored meaning in context (`app/card_back.py`).
    gloss: str
    plan_group: str | None = None  # the keep group the section's vocabulary plan put it in


@dataclass(frozen=True)
class Thresholds:
    """The bucket boundaries: the in-text pool's medians."""

    frequency_rank: float
    tap_chance: float

    def bucket(self, candidate: Candidate) -> str:
        frequency = "common" if candidate.frequency_rank <= self.frequency_rank else "rare"
        easiness = "easy" if candidate.tap_chance <= self.tap_chance else "hard"
        return f"{frequency}/{easiness}"


@dataclass(frozen=True)
class DrawnWord:
    """One tracked word and the chances its draws had."""

    candidate: Candidate
    pool: str
    bucket: str
    bucket_size: int  # candidates of the pool in this bucket
    bucket_quota: int  # words drawn from the bucket
    lane: str
    lane_probabilities: dict[str, float]
    first_card: str | None  # FIRST_CARD_LEAD or FIRST_CARD_AFTER; lanes B and C only
    lead_sections: int | None  # sections before the word's section its first card starts
    first_card_probability: float | None  # of exactly what was drawn
    probe_delay_days: float

    @property
    def selection_probability(self) -> float:
        """The chance this candidate had of being tracked, given the pool and its buckets."""
        return self.bucket_quota / self.bucket_size


@dataclass(frozen=True)
class SectionDraw:
    """Everything one section's assignment drew, ready for the log."""

    seed: str
    band: tuple[float, float]
    bands_tried: list[dict]  # band and in-text candidates in it, in the order tried
    thresholds: Thresholds | None
    in_text_pool: list[Candidate]
    out_of_text_pool_size: int
    out_of_text_bucket_sizes: dict[str, int]
    words: list[DrawnWord]


def bucket_quotas(sizes: dict[str, int], wanted: int) -> dict[str, int]:
    """How many words to draw from each bucket: `wanted` in total (fewer if the buckets hold
    fewer), one at a time to the bucket with the smallest quota that still has spare
    candidates (ties: the one with the most spare, then the order of `sizes`)."""
    quotas = dict.fromkeys(sizes, 0)
    for _ in range(wanted):
        open_buckets = [bucket for bucket in sizes if quotas[bucket] < sizes[bucket]]
        if not open_buckets:
            break
        chosen = min(
            open_buckets, key=lambda bucket: (quotas[bucket], -(sizes[bucket] - quotas[bucket]))
        )
        quotas[chosen] += 1
    return quotas


def candidates_in_band(
    candidates: Sequence[Candidate], band: tuple[float, float]
) -> list[Candidate]:
    low, high = band
    return [candidate for candidate in candidates if low <= candidate.tap_chance <= high]


def _draw_pool(
    by_bucket: dict[str, list[Candidate]],
    lanes: tuple[str, ...],
    wanted: int,
    generator: np.random.Generator,
) -> list[tuple[Candidate, str, int, int, str]]:
    """(candidate, bucket, bucket size, bucket quota, lane) for the words drawn from a pool
    given by bucket."""
    quotas = bucket_quotas({bucket: len(by_bucket[bucket]) for bucket in BUCKETS}, wanted)
    drawn = []
    for bucket in BUCKETS:
        members = by_bucket[bucket]
        for index in generator.choice(len(members), quotas[bucket], replace=False):
            drawn.append((members[int(index)], bucket, len(members), quotas[bucket]))
    lane_order = [lanes[int(index)] for index in generator.permutation(len(lanes))]
    return [(*word, lane_order[position % len(lanes)]) for position, word in enumerate(drawn)]


def draw_section(
    in_text: Sequence[Candidate],
    out_of_text: Sequence[Candidate],
    settings: LaneSettings,
    seed: int,
    sections_before: int | None = 0,
) -> SectionDraw:
    """Draw one section's tracked words (see the module docstring). `sections_before`:
    the sections the reader still reads before this one (0: it is the next section); None: it
    was already opened or read, so no lead is possible and every lane B and C word gets the
    "after" first card with probability 1."""
    generator = np.random.default_rng(seed)
    wanted_in_text = settings.words_per_lane * len(IN_TEXT_LANES)
    bands_tried = []
    for band in settings.tap_chance_bands:
        pool = candidates_in_band(in_text, band)
        bands_tried.append({"band": list(band), "in_text_candidates": len(pool)})
        if len(pool) >= wanted_in_text:
            break
    outside = candidates_in_band(out_of_text, band)
    if not pool:
        return SectionDraw(str(seed), band, bands_tried, None, [], len(outside), {}, [])
    thresholds = Thresholds(
        float(np.median([candidate.frequency_rank for candidate in pool])),
        float(np.median([candidate.tap_chance for candidate in pool])),
    )

    def bucketed(candidates: Sequence[Candidate]) -> dict[str, list[Candidate]]:
        by_bucket: dict[str, list[Candidate]] = {bucket: [] for bucket in BUCKETS}
        for candidate in candidates:
            by_bucket[thresholds.bucket(candidate)].append(candidate)
        return by_bucket

    in_text_drawn = _draw_pool(bucketed(pool), IN_TEXT_LANES, wanted_in_text, generator)
    # The out-of-text lanes follow the in-text lanes in size, so lanes stay comparable.
    per_lane = round(len(in_text_drawn) / len(IN_TEXT_LANES))
    outside_buckets = bucketed(outside)
    out_of_text_drawn = _draw_pool(
        outside_buckets,
        OUT_OF_TEXT_LANES,
        per_lane * len(OUT_OF_TEXT_LANES),
        generator,
    )
    low_days, high_days = settings.probe_delay_days
    words = []
    for pool_name, lanes, drawn in (
        (POOL_IN_TEXT, IN_TEXT_LANES, in_text_drawn),
        (POOL_OUT_OF_TEXT, OUT_OF_TEXT_LANES, out_of_text_drawn),
    ):
        for candidate, bucket, bucket_size, bucket_quota, lane in drawn:
            first_card = lead_sections = first_card_probability = None
            if lane in TIMED_LANES:
                after = float(generator.random()) < settings.first_card_after_probability
                if sections_before is None:
                    first_card, first_card_probability = FIRST_CARD_AFTER, 1.0
                elif after:
                    first_card = FIRST_CARD_AFTER
                    first_card_probability = settings.first_card_after_probability
                else:
                    possible = [lead for lead in settings.lead_sections if lead <= sections_before]
                    lead_sections = possible[int(generator.integers(len(possible)))]
                    first_card = FIRST_CARD_LEAD
                    first_card_probability = (1 - settings.first_card_after_probability) / len(
                        possible
                    )
            delay = math.exp(float(generator.uniform(math.log(low_days), math.log(high_days))))
            words.append(
                DrawnWord(
                    candidate,
                    pool_name,
                    bucket,
                    bucket_size,
                    bucket_quota,
                    lane,
                    dict.fromkeys(lanes, 1 / len(lanes)),
                    first_card,
                    lead_sections,
                    first_card_probability,
                    delay,
                )
            )
    return SectionDraw(
        str(seed),
        band,
        bands_tried,
        thresholds,
        pool,
        len(outside),
        {bucket: len(members) for bucket, members in outside_buckets.items()},
        words,
    )
