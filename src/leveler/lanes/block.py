"""Which item a word block shows next, and when the block ends. The server decides every item;
the page only shows it.

A block has no time limit: it ends when no card should be shown before the next reading.
`now` is the time of a decision (at the block's start and after each answer) and T the
block's expected seconds until the next block (`Block.expected_return_seconds`, the expected
reading time of the next section, fixed when the block starts).

A card's next opportunity for a review, if it is not shown now, is the next block, at
now + T. The one exception is the lane whose readings are reviews: a word of that lane that
occurs in the next section is met again at its first occurrence there, at now + the seconds
`Block.reading_review_returns` holds for it (fixed and logged when the block starts). This is
the only place where a lane changes a decision, and it is that lane's treatment.

A card that has a memory state (it was answered at least once, in this block or before) is
  - due           when its due time is at or before `now`;
  - better early  when it is not due yet and a review now is closer to the desired retention
                  than one at its next opportunity:
                  |R(now) - desired| < |R(next opportunity) - desired|, with R the model's
                  recall chance (`fsrs7.retrievability`, which knows no fuzz; due times keep
                  their fuzz);
  - otherwise left for after the reading: "due_after_return" when its due time is at or after
    its next opportunity, "closer_after_reading" when it falls due before that and the
    comparison still preferred the next opportunity.

Two limits hold such a card back whatever its schedule says: it is shown at most
`showings_per_card_per_block` times in a block (the cap), and only after at least
`items_between_showings` other items were shown in the block since the word's last showing
(spacing). Spacing is by word, whatever the kind of item: a new card whose word's probe was
just shown, and a probe whose word's card was just shown, are held back the same way, so a
word never appears twice within `items_between_showings` other items.

At a decision
  - a card is showable when it is not held back by spacing and is a new card whose first
    block this is or was (lane A and pre-taught words from the block in which they were
    assigned, the others from the block after their section), or is due and under the cap;
  - a card is waiting when it is a new card held back by spacing, or it has a memory state, is
    under the cap, is due now or within `seconds_worth_waiting`, and is not showable: spacing
    holds it back, or it is not due yet;
  - a probe is due when its time has come (each tracked word is probed once); one held back by
    spacing waits like a card.

The next item:
  1. one of the showable cards, uniformly;
  2. else, if a card is waiting, a gap filler (time passes and an other item is shown, so the
     waiting card can come back in this block): one of the due probes, uniformly ("spacer");
     if no probe is due, an extra item ("extra": a word that is not tracked, shown like a
     probe; the service draws it), at most `extra_items_per_block` in a block;
  3. else one of the cards that are better early, under the cap and not held back by spacing,
     uniformly;
  4. else one of the due probes: every due probe is shown before a block ends;
  5. else the block ends. Only when no filler could be had is a waiting card left for after
     the reading ("spacing", or "no_spacer_before_due" for one that was not due yet).
Every decision starts again at step 1. A card is never shown while the same word's probe is
due (the probe must not see the answer first).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from leveler.lanes.memory import SECONDS_PER_DAY, CardMemory
from leveler.lanes.settings import CARD_LANES, LANE_A, TIMING_PRE_TEACH, LaneSettings
from leveler.lanes.state import (
    ITEM_CARD,
    ITEM_EXTRA,
    ITEM_PROBE,
    Block,
    LaneState,
    TrackedWord,
)
from leveler.scheduling.fsrs7 import retrievability

# Why an item is shown.
SHOWN_NEW = "new"
SHOWN_DUE = "due"
SHOWN_BETTER_EARLY = "better_early"
SHOWN_PROBE = "probe"
SHOWN_SPACER = "spacer"  # a due probe shown to fill the wait for a card
SHOWN_EXTRA = "extra"  # an extra item shown to fill the wait for a card when no probe is due

# Why a card is not shown (again) in the block.
LEFT_DUE_AFTER_RETURN = "due_after_return"
LEFT_CLOSER_AFTER_READING = "closer_after_reading"
LEFT_CAP = "cap"
LEFT_SPACING = "spacing"
# Not due yet, due within the waiting window, and no probe was left to fill the wait.
LEFT_NO_SPACER = "no_spacer_before_due"
LEFT_ON_SHOW = "on_show_unanswered"  # the block was ended with this card on screen
# The reasons that hold back a card the block could have shown before the reading. A card
# that is simply not due until after the return is no decision.
LEFT_BY_DECISION = (LEFT_CLOSER_AFTER_READING, LEFT_CAP, LEFT_SPACING, LEFT_NO_SPACER)


@dataclass(frozen=True)
class CardTiming:
    """Where a card with a memory state stands at a moment of a block."""

    standing: str  # SHOWN_DUE, SHOWN_BETTER_EARLY, LEFT_DUE_AFTER_RETURN or LEFT_CLOSER_...
    due: datetime
    recall_now: float
    recall_at_return: float  # at the card's next opportunity
    return_seconds: float  # from now to that next opportunity


@dataclass(frozen=True)
class BlockItem:
    """An item a block knows of at a moment: a due probe, or a card. `standing` is "probe",
    "new", or where the schedule leaves a card with a memory state. A card is `showable`
    (step 1), `waiting` (it makes probes spacers) or `early` (step 3: better early and let
    through by the limits); `left_because` is why it is not shown if the block ends now (None
    for a card that is showable or early, which a block never ends on)."""

    word: str
    item: str  # ITEM_CARD or ITEM_PROBE
    standing: str
    showable: bool = False
    waiting: bool = False
    early: bool = False
    left_because: str | None = None
    timing: CardTiming | None = None  # of a card with a memory state


@dataclass(frozen=True)
class Draw:
    """The next item of a block, why it is shown (None: the block ends), the step of the rule
    that chose it and how many items of each kind the decision saw. For an extra item `item`
    is None: the service draws its word."""

    item: BlockItem | None
    reason: str | None
    step: int
    candidates: dict[str, int]


def timing_fields(timing: CardTiming | None) -> dict:
    """The schedule fields of a log line about an item (all None without a memory state)."""
    if timing is None:
        return dict.fromkeys(("due", "recall_now", "recall_at_return", "return_seconds"))
    return {
        "due": timing.due.isoformat(),
        "recall_now": timing.recall_now,
        "recall_at_return": timing.recall_at_return,
        "return_seconds": timing.return_seconds,
    }


def recall_at(memory: CardMemory, at: datetime) -> float:
    """The model's recall chance of a card at `at`, from its memory state and last review."""
    elapsed_days = (at - memory.last_review).total_seconds() / SECONDS_PER_DAY
    return retrievability(memory.state, elapsed_days)


def card_timing(
    memory: CardMemory, now: datetime, return_seconds: float, desired_retention: float
) -> CardTiming:
    """Whether a card is due, better reviewed now than at its next opportunity
    (`return_seconds` from now), or left for later."""
    back = now + timedelta(seconds=return_seconds)
    recall_now, recall_at_return = recall_at(memory, now), recall_at(memory, back)
    if memory.due <= now:
        standing = SHOWN_DUE
    elif abs(recall_now - desired_retention) < abs(recall_at_return - desired_retention):
        standing = SHOWN_BETTER_EARLY
    elif memory.due >= back:
        standing = LEFT_DUE_AFTER_RETURN
    else:
        standing = LEFT_CLOSER_AFTER_READING
    return CardTiming(standing, memory.due, recall_now, recall_at_return, return_seconds)


def probe_waits(word: TrackedWord, now: datetime) -> bool:
    return not word.probe_done and word.probe_due <= now


def new_card_has_started(word: TrackedWord, block: Block) -> bool:
    """Whether a card never answered may be shown in `block`."""
    if word.lane == LANE_A or word.timing == TIMING_PRE_TEACH:
        return True
    return word.book == block.book and word.chapter <= block.chapter


def spacing_holds_back(word: str, block: Block, settings: LaneSettings) -> bool:
    """Whether fewer than `items_between_showings` other items were shown in the block since
    the word's last showing in it."""
    for others_since, showing in enumerate(reversed(block.showings)):
        if showing.word == word:
            return others_since < settings.items_between_showings
    return False


def card_item(
    word: TrackedWord, block: Block, now: datetime, settings: LaneSettings
) -> BlockItem | None:
    """The card of a word as the block sees it now; None when the word has no card, its probe
    is due, or its first card has not started.

    A card with a memory state that the schedule does not want before the reading (neither
    due, nor better early, nor due within the waiting window) is left for the schedule's
    reason, whatever the limits say. One that the schedule wants is held back by the cap, or
    else by spacing; "spacing" is so the reason of a card just failed, whose recall is all
    but 1 at that moment (the comparison of now and the return says nothing then)."""
    if word.lane not in CARD_LANES or probe_waits(word, now):
        return None
    if word.memory is None:
        if not new_card_has_started(word, block):
            return None
        if spacing_holds_back(word.word, block, settings):  # its probe was just shown
            return BlockItem(
                word.word, ITEM_CARD, SHOWN_NEW, waiting=True, left_because=LEFT_SPACING
            )
        return BlockItem(word.word, ITEM_CARD, SHOWN_NEW, showable=True)
    timing = card_timing(
        word.memory, now, block.return_seconds(word.word), settings.desired_retention
    )
    standing = timing.standing
    is_due, better_early = standing == SHOWN_DUE, standing == SHOWN_BETTER_EARLY
    due_soon = word.memory.due <= now + timedelta(seconds=settings.seconds_worth_waiting)
    capped = len(block.finished_cards(word.word)) >= settings.showings_per_card_per_block
    spaced_out = spacing_holds_back(word.word, block, settings)
    showable = waiting = early = False
    if not (is_due or better_early or due_soon):
        left_because = standing
    elif capped:
        left_because = LEFT_CAP
    elif spaced_out:
        left_because, waiting = LEFT_SPACING, due_soon
    elif is_due:
        left_because, showable = None, True
    else:
        waiting, early = due_soon, better_early
        left_because = None if early else LEFT_NO_SPACER
    return BlockItem(word.word, ITEM_CARD, standing, showable, waiting, early, left_because, timing)


def block_items(
    state: LaneState, block: Block, now: datetime, settings: LaneSettings
) -> list[BlockItem]:
    """Every due probe and every card the block knows of, shown now or held back, in the
    order words were tracked."""
    items = []
    for word in state.words.values():
        if probe_waits(word, now):
            spaced_out = spacing_holds_back(word.word, block, settings)  # its card was just shown
            items.append(BlockItem(word.word, ITEM_PROBE, SHOWN_PROBE, waiting=spaced_out))
        card = card_item(word, block, now, settings)
        if card is not None:
            items.append(card)
    return items


def block_generator(block: Block) -> np.random.Generator:
    """The generator of the block's next draw, seeded by the block's logged seed and the
    number of showings so far, so that the order of a block can be reproduced from the log."""
    return np.random.default_rng([block.seed, len(block.showings)])


def draw_next_item(
    state: LaneState,
    block: Block,
    now: datetime,
    settings: LaneSettings,
    extra_item_can_be_drawn: bool = True,
) -> Draw:
    """The next item of the block by the five steps of the module's rule, drawn with
    `block_generator`. `extra_item_can_be_drawn` is False when the service found no word for
    an extra item: a waiting card then gets no filler unless a probe is due."""
    items = block_items(state, block, now, settings)
    probes = [item for item in items if item.item == ITEM_PROBE and not item.waiting]
    showable = [item for item in items if item.showable]
    waiting = [item for item in items if item.waiting]
    early = [item for item in items if item.early]
    extra_items_shown = sum(showing.item == ITEM_EXTRA for showing in block.showings)
    candidates = {
        "probes_due": len(probes),
        "showable": len(showable),
        "waiting": len(waiting),
        "better_early": len(early),
        "extra_items_shown": extra_items_shown,
    }
    extra_allowed = extra_item_can_be_drawn and extra_items_shown < settings.extra_items_per_block
    if showable:
        step, choices = 1, showable
    elif waiting and probes:
        step, choices = 2, probes
    elif waiting and extra_allowed:
        return Draw(None, SHOWN_EXTRA, 2, candidates)
    elif early:
        step, choices = 3, early
    elif probes:
        step, choices = 4, probes
    else:
        return Draw(None, None, 5, candidates)
    item = choices[int(block_generator(block).integers(len(choices)))]
    reason = {2: SHOWN_SPACER, 3: SHOWN_BETTER_EARLY}.get(step, item.standing)
    return Draw(item, reason, step, candidates)


def left_over(state: LaneState, block: Block, now: datetime) -> dict[str, int]:
    """Counts of what a block that ends now leaves for later blocks, whatever its limits."""
    words = list(state.words.values())
    cards = [word for word in words if word.lane in CARD_LANES]
    return {
        "probes": sum(probe_waits(word, now) for word in words),
        "due_cards": sum(w.memory is not None and w.memory.due <= now for w in cards),
        "new_cards": sum(w.memory is None and new_card_has_started(w, block) for w in cards),
    }


def cards_left(state: LaneState, block: Block, now: datetime, settings: LaneSettings) -> list[dict]:
    """Per card a block that ends now does not show (again), why. Listed: every card that was
    shown in the block, and every other card except those that are simply not due before the
    return. A card the block could still have shown (the reader left it) is listed with the
    reason it would have been shown for, and the card left on show unanswered as
    "on_show_unanswered". A card behind its word's due probe is not listed: the probe is
    counted in `left_over`."""
    shown_in_block = {showing.word for showing in block.showings if showing.item == ITEM_CARD}
    pending = block.pending()
    left = []
    for item in block_items(state, block, now, settings):
        if item.item != ITEM_CARD:
            continue
        can_be_shown = item.showable or item.early
        reason = item.left_because or item.standing
        if pending is not None and (pending.word, pending.item) == (item.word, ITEM_CARD):
            reason, can_be_shown = LEFT_ON_SHOW, False
        if item.word not in shown_in_block and reason in (LEFT_DUE_AFTER_RETURN, SHOWN_NEW):
            continue
        entry = {"word": item.word, "reason": reason, "can_be_shown": can_be_shown}
        entry["showings_in_block"] = len(block.finished_cards(item.word))
        left.append(entry | timing_fields(item.timing))
    return left
