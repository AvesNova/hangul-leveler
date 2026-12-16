"""Which item a word block shows next. The server decides every item; the page only shows it.

Items that can be shown at a moment of a block:
  - a probe whose time has come (each tracked word is probed once);
  - a card (lanes A, B, C) that is due, or that was answered Again at its last showing in this
    block (FSRS-7's interval after Again is well under a minute, and the card comes back in
    the same block whatever is left of it);
  - a new card whose first block this is or was: lane A and pre-taught words from the block
    in which they were assigned, the others from the block after their section.
A card is shown at most `showings_per_card_per_block` times in a block, and never while the
same word's probe is waiting (the probe must not see the answer first). The next item is
drawn uniformly at random among those, leaving out the word shown last when anything else is
available, so nothing comes back-to-back unless it is all that is left.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from leveler.lanes.settings import CARD_LANES, LANE_A, TIMING_PRE_TEACH, LaneSettings
from leveler.lanes.state import ITEM_CARD, ITEM_PROBE, Block, LaneState, TrackedWord
from leveler.scheduling.fsrs7 import Grade


def probe_waits(word: TrackedWord, now: datetime) -> bool:
    return not word.probe_done and word.probe_due <= now


def new_card_has_started(word: TrackedWord, block: Block) -> bool:
    """Whether a card never answered may be shown in `block`."""
    if word.lane == LANE_A or word.timing == TIMING_PRE_TEACH:
        return True
    return word.book == block.book and word.chapter <= block.chapter


def card_waits(word: TrackedWord, block: Block, now: datetime, settings: LaneSettings) -> bool:
    if word.lane not in CARD_LANES or probe_waits(word, now):
        return False
    finished = block.finished_cards(word.word)
    if len(finished) >= settings.showings_per_card_per_block:
        return False
    if word.memory is None:
        return new_card_has_started(word, block)
    answered_again = bool(finished) and finished[-1].grade == Grade.AGAIN
    return answered_again or word.memory.due <= now


def waiting_items(
    state: LaneState, block: Block, now: datetime, settings: LaneSettings
) -> list[tuple[str, str]]:
    """(word, item kind) of everything that can be shown now, in the order words were tracked."""
    items = []
    for word in state.words.values():
        if probe_waits(word, now):
            items.append((word.word, ITEM_PROBE))
        if card_waits(word, block, now, settings):
            items.append((word.word, ITEM_CARD))
    return items


def left_over(state: LaneState, block: Block, now: datetime) -> dict[str, int]:
    """What a block that ends now leaves for later blocks, whatever its showing limit."""
    words = list(state.words.values())
    cards = [word for word in words if word.lane in CARD_LANES]
    return {
        "probes": sum(probe_waits(word, now) for word in words),
        "due_cards": sum(w.memory is not None and w.memory.due <= now for w in cards),
        "new_cards": sum(w.memory is None and new_card_has_started(w, block) for w in cards),
    }


def draw_next_item(
    state: LaneState, block: Block, now: datetime, settings: LaneSettings
) -> tuple[tuple[str, str] | None, int]:
    """The next item of the block (None: nothing waits) and how many were waiting. The draw is
    seeded by the block's logged seed and the number of showings so far, so the order of a
    block can be reproduced from the log."""
    waiting = waiting_items(state, block, now, settings)
    last_word = block.showings[-1].word if block.showings else None
    others = [item for item in waiting if item[0] != last_word]
    choices = others or waiting
    if not choices:
        return None, 0
    generator = np.random.default_rng([block.seed, len(block.showings)])
    return choices[int(generator.integers(len(choices)))], len(waiting)


def budget_is_spent(block: Block) -> bool:
    """Whether the block's finished items have used its time budget. Only time with an item
    on screen counts, so a block left with Later and resumed keeps what is left of it."""
    return block.seconds_spent() >= block.budget_seconds
