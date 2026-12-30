"""The depth function (preparation/depth.py) against the constants it replaced."""

import pytest

from leveler.preparation.depth import ahead, chain_minutes, route
from leveler.preparation.parts import AMBIGUITY, BREAKS, QUESTIONS, RECORD, RETELLING
from leveler.preparation.settings import BATCH, DIRECT, PartCost, PreparationSettings

# What the write-ahead decided before (app/write_ahead.py, rewrite/ahead.py): a writer started
# while fewer than SECTIONS_AHEAD written sections followed the reader, and made its calls
# directly while fewer than DIRECT_WITHIN_SECTIONS did; it prepared the questions of the section
# after the one it retold.
SECTIONS_AHEAD = 7
DIRECT_WITHIN_SECTIONS = 2


def test_the_depths_and_routes_are_the_constants_decisions():
    settings = PreparationSettings()
    assert ahead(RETELLING, settings) == SECTIONS_AHEAD
    assert ahead(QUESTIONS, settings) == SECTIONS_AHEAD + 1
    for reader in range(0, 12):
        for published in range(reader, reader + 12):
            ahead_of_reader = published - 1 - reader  # the old count
            distance = published - reader  # of the next section to retell
            started_before = ahead_of_reader < SECTIONS_AHEAD
            assert (distance <= ahead(RETELLING, settings)) == started_before
            direct_before = ahead_of_reader < DIRECT_WITHIN_SECTIONS
            assert (route(RETELLING, distance, settings) == DIRECT) == direct_before
            # the questions of the section after it, made by the same writer
            assert (route(QUESTIONS, distance + 1, settings) == DIRECT) == direct_before


def test_the_parts_after_the_retelling_follow_it_and_the_parts_before_it_lead():
    settings = PreparationSettings()
    assert ahead(AMBIGUITY, settings) == ahead(RECORD, settings) == ahead(RETELLING, settings)
    assert ahead(BREAKS, settings) == ahead(QUESTIONS, settings)
    assert chain_minutes(QUESTIONS, BATCH, settings) == pytest.approx(5.7 + 25.1 + 1.6 + 1.6)


def test_a_slower_part_or_a_faster_reader_prepares_further_ahead():
    slow = PreparationSettings(reading_minutes_per_section=10.0)
    # the retelling is the setting's 7; the questions take 34 minutes to the end, 3 of 10 more
    # than the retelling's 28.3 would, rounded up apart
    assert ahead(RETELLING, slow) == 7
    assert ahead(QUESTIONS, slow) == 7 + 4 - 3
    parts = dict(PreparationSettings().parts)
    parts[QUESTIONS] = PartCost(65.0, 2.0, 0.01, 0.02)
    assert ahead(QUESTIONS, PreparationSettings(parts=parts)) == 7 + 4 - 1
    # a section far enough ahead goes in a batch, the cheaper route in time
    assert route(QUESTIONS, 9, PreparationSettings(parts=parts)) == BATCH
    assert route(QUESTIONS, 5, PreparationSettings(parts=parts)) == DIRECT
