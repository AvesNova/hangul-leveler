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

The schedule alone decides how often a card is shown in a block: there is no cap on its
showings. A card that keeps failing stays due and comes back, and it leaves the block when it
is passed and its next review falls after the reading. One thing delays it: it is shown only
after at least `items_between_showings` other items were shown in the block since the word's
last showing (spacing), so a word never appears twice within that many other items.

Every item is the app's one item (the word and four answers; with a reveal, the meaning and a
second tap), and every finished showing of a card is a review in the scheduler, the word's
first showing included.

Probes. Each tracked word is probed once, when the time drawn at its assignment has come.
  - A word without cards (lanes D and E) has a probe item of its own: the word and the four
    answers, never a reveal, no review.
  - A word with cards (lanes A, B and C) has none. When its probe is due and its card has
    started, the probe makes the card showable now, whatever the schedule says ("probe"; a
    card that is new or due anyway keeps that reason), subject to spacing and the leech rule
    like any card. That showing is an ordinary graded review, and its answer is the word's
    probe. While the card has not started the probe waits, so a word is never shown as a
    probe first and as a new card after: its first showing is its first review.

The one stop is the leech rule (the threshold is Anki's default for a leech, which counts
lapses over a card's life; here it counts within one block): a card that was failed (graded
Again, after any corrections) `leech_failures_per_block` times in a block is set aside for
the rest of that block ("leech"). It is not shown again in the block and does not wait, so it
calls no fillers. Its memory and due time are untouched: it is due in the next block, where
the count starts afresh.

At a decision
  - a card is showable when it is a new card whose first block this is or was (lane A and
    pre-taught words from the block in which they were assigned, the others from the block
    after their section), or it has a memory state, is due or has its word's probe due, and
    is not held back by spacing;
  - a card is waiting when it has a memory state, is due now or within
    `seconds_worth_waiting` or has its word's probe due, and is not showable: spacing holds
    it back, or it is not due yet;
  - a card set aside as a leech is neither;
  - a probe item (lanes D and E) is due when its time has come.

The next item (the ordinary rule):
  1. one of the showable cards, uniformly;
  2. else, if a card is waiting, a gap filler (time passes and an other item is shown, so the
     waiting card can come back in this block): one of the due probe items, uniformly
     ("spacer"); if none is due, an extra item ("extra": a word that is not tracked; the
     service draws it), as many as the wait takes;
  3. else one of the cards that are better early and not held back by spacing, uniformly;
  4. else one of the due probe items: every due probe item is shown before a block ends;
  5. else the block ends. Only when no filler could be had (the service found no word for an
     extra item) is a waiting card left for after the reading ("spacing", or
     "no_spacer_before_due" for one that was not due yet).
Every decision starts again at step 1.

One item ahead (from 2026-12-26). The page holds the item after the one on show, so that it
appears at the tap with no wait for the server: each item is decided when the answer to the
item two before it arrives (the first two items of a block when it starts), while the item
before it is still on show, unanswered. The item on show counts as a showing for spacing,
and a probe item on show is not drawn again. What follows depends on the item on show:
  - a probe item or an extra item: its answer changes no card, so the ordinary rule decides,
    and a decision to end the block ends it after that item is answered;
  - a card: its answer can change what the ordinary rule gives. When another card is
    showable (step 1) nothing does: the card on show is held back by spacing whatever its
    grade, and the draw is that of step 1. When none is, the item ahead is drawn without the
    card's answer: one of the cards that are better early, let through by spacing and not
    waiting (a card due within `seconds_worth_waiting` is shown when it is due, as by the
    ordinary rule), uniformly ("better_early_ahead"; another card's standing does not depend
    on this card's answer); else one of the due probe items, uniformly ("spacer_ahead");
    else an extra item ("extra_ahead"). The ordinary rule decides again after it. A probe
    item that is not due yet is never drawn: probe times are measured. When no extra item can
    be had either,
    nothing is decided ahead: the item after the card is decided when its answer arrives,
    by the ordinary rule (the page waits for it).
The end of a block is never decided ahead. When the rule gives nothing after the item on show,
nothing is sent after it, and at its answer the ordinary rule decides again: the block ends
then, or goes on (a card fell due, or became better early, while the item was on screen).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from leveler.lanes.memory import SECONDS_PER_DAY, CardMemory
from leveler.lanes.settings import CARD_LANES, FIRST_CARD_LEAD, LANE_A, LaneSettings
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
# A probe item; or a card that is neither new nor due, shown because its word's probe is due.
SHOWN_PROBE = "probe"
SHOWN_SPACER = "spacer"  # a due probe item shown to fill the wait for a card
SHOWN_EXTRA = "extra"  # an extra item shown to fill the wait for a card when no probe is due
# Decided while a card is on show, unanswered, and no other card is showable: a card that is
# better early, else a due probe item, else an extra item, so that the card's answer decides
# nothing ahead of it.
SHOWN_BETTER_EARLY_AHEAD = "better_early_ahead"
SHOWN_SPACER_AHEAD = "spacer_ahead"
SHOWN_EXTRA_AHEAD = "extra_ahead"
SHOWN_EXTRA_REASONS = (SHOWN_EXTRA, SHOWN_EXTRA_AHEAD)  # the service draws the word of these

# Why a card is not shown (again) in the block.
LEFT_DUE_AFTER_RETURN = "due_after_return"
LEFT_CLOSER_AFTER_READING = "closer_after_reading"
# Failed `leech_failures_per_block` times in the block: set aside for the rest of it.
LEFT_LEECH = "leech"
LEFT_SPACING = "spacing"
# Not due yet, due within the waiting window, and no probe was left to fill the wait.
LEFT_NO_SPACER = "no_spacer_before_due"
LEFT_ON_SHOW = "on_show_unanswered"  # the block was ended with this card on screen
# The reasons that hold back a card the block could have shown before the reading. A card
# that is simply not due until after the return is no decision.
LEFT_BY_DECISION = (LEFT_CLOSER_AFTER_READING, LEFT_LEECH, LEFT_SPACING, LEFT_NO_SPACER)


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
    """An item a block knows of at a moment: a due probe item, or a card. `standing` is
    "probe" (a probe item, or a card that only its word's due probe calls for), "new", or
    where the schedule leaves a card with a memory state. A card is `showable` (step 1),
    `waiting` (it calls gap fillers) or `early` (step 3: better early and let through by
    spacing); `left_because` is why it is not shown if the block ends now (None for a card
    that is showable or early, which a block never ends on)."""

    word: str
    item: str  # ITEM_CARD or ITEM_PROBE
    standing: str
    showable: bool = False
    waiting: bool = False
    early: bool = False
    left_because: str | None = None
    timing: CardTiming | None = None  # of a card with a memory state
    probe: bool = False  # a card whose word's probe is due: its showing is also the probe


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
    """Whether a card never answered may be shown in `block`: a lane A card from the block
    before its assigned section on, a card with a lead from the block before section
    `chapter - lead`, any other from the block after its section."""
    if word.lane == LANE_A:
        return word.book == block.book and block.last_section_read >= word.chapter - 1
    if word.first_card == FIRST_CARD_LEAD:
        return word.book == block.book and (
            block.last_section_read >= word.chapter - word.lead_sections - 1
        )
    return word.book == block.book and word.chapter <= block.last_section_read


def spacing_holds_back(word: str, block: Block, settings: LaneSettings) -> bool:
    """Whether fewer than `items_between_showings` other items were shown in the block since
    the word's last showing in it."""
    for others_since, showing in enumerate(reversed(block.showings)):
        if showing.word == word:
            return others_since < settings.items_between_showings
    return False


def is_leech(word: str, block: Block, settings: LaneSettings) -> bool:
    """Whether the word's card was failed often enough in the block to be set aside in it."""
    return block.card_failures(word) >= settings.leech_failures_per_block


def card_item(
    word: TrackedWord, block: Block, now: datetime, settings: LaneSettings
) -> BlockItem | None:
    """The card of a word as the block sees it now; None when the word has no card, its card
    was closed by a repair, or its first card has not started (its probe, if due, waits with
    it).

    A card set aside as a leech is left for that, whatever its schedule says. Any other card
    with a memory state that neither the schedule nor a due probe wants before the reading
    (not due, not better early, not due within the waiting window) is left for the
    schedule's reason. One that is wanted can be held back by spacing; "spacing" is so the
    reason of a card just failed, whose recall is all but 1 at that moment (the comparison of
    now and the return says nothing then)."""
    if word.lane not in CARD_LANES or word.card_closed:
        return None
    probe_due = probe_waits(word, now)
    if word.memory is None:
        if not new_card_has_started(word, block):
            return None
        if spacing_holds_back(word.word, block, settings):  # on show, not answered yet
            return BlockItem(
                word.word, ITEM_CARD, SHOWN_NEW, left_because=LEFT_SPACING, probe=probe_due
            )
        return BlockItem(word.word, ITEM_CARD, SHOWN_NEW, showable=True, probe=probe_due)
    timing = card_timing(
        word.memory, now, block.return_seconds(word.word), settings.desired_retention
    )
    is_due, better_early = timing.standing == SHOWN_DUE, timing.standing == SHOWN_BETTER_EARLY
    standing = SHOWN_PROBE if probe_due and not is_due else timing.standing
    wanted_now = is_due or probe_due
    due_soon = word.memory.due <= now + timedelta(seconds=settings.seconds_worth_waiting)
    spaced_out = spacing_holds_back(word.word, block, settings)
    showable = waiting = early = False
    if is_leech(word.word, block, settings):
        left_because = LEFT_LEECH
    elif not (wanted_now or better_early or due_soon):
        left_because = standing
    elif spaced_out:
        left_because, waiting = LEFT_SPACING, due_soon or probe_due
    elif wanted_now:
        left_because, showable = None, True
    else:
        waiting, early = due_soon, better_early
        left_because = None if early else LEFT_NO_SPACER
    return BlockItem(
        word.word, ITEM_CARD, standing, showable, waiting, early, left_because, timing, probe_due
    )


def block_items(
    state: LaneState, block: Block, now: datetime, settings: LaneSettings
) -> list[BlockItem]:
    """Every due probe item and every card the block knows of, shown now or held back, in
    the order words were tracked. A probe item on show (unanswered) is not due again."""
    on_show = {showing.word for showing in block.showings if not showing.done}
    items = []
    for word in state.words.values():
        if word.lane in CARD_LANES:
            card = card_item(word, block, now, settings)
            if card is not None:
                items.append(card)
        elif probe_waits(word, now) and word.word not in on_show:
            items.append(BlockItem(word.word, ITEM_PROBE, SHOWN_PROBE))
    return items


def block_generator(block: Block) -> np.random.Generator:
    """The generator of the block's next draw, seeded by the block's logged seed and the
    number of showings so far, so that the order of a block can be reproduced from the log."""
    return np.random.default_rng([block.seed, len(block.showings)])


def candidate_counts(items: list[BlockItem], block: Block) -> dict[str, int]:
    """How many items of each kind a decision saw (logged with it)."""
    return {
        "probes_due": sum(item.item == ITEM_PROBE for item in items),
        "cards_with_probe_due": sum(item.probe for item in items),
        "showable": sum(item.showable for item in items),
        "waiting": sum(item.waiting for item in items),
        "better_early": sum(item.early for item in items),
        "extra_items_shown": sum(showing.item == ITEM_EXTRA for showing in block.showings),
        "set_aside": sum(item.left_because == LEFT_LEECH for item in items),
    }


def draw_item_after(
    state: LaneState,
    block: Block,
    now: datetime,
    settings: LaneSettings,
    extra_item_can_be_drawn: bool = True,
) -> Draw | None:
    """The item to follow the block's last one (module docstring, "One item ahead"): by the
    ordinary rule, unless a card is on show unanswered (`draw_after_card_on_show`). None only
    when a card is on show and nothing can be decided before its answer."""
    on_show = block.on_show()
    if on_show is not None and on_show.item == ITEM_CARD:
        return draw_after_card_on_show(state, block, now, settings, extra_item_can_be_drawn)
    return draw_next_item(state, block, now, settings, extra_item_can_be_drawn)


def draw_after_card_on_show(
    state: LaneState,
    block: Block,
    now: datetime,
    settings: LaneSettings,
    extra_item_can_be_drawn: bool = True,
) -> Draw | None:
    """The item after the card on show, decided before its answer and the same for every
    answer: the draw of step 1 when another card is showable (spacing holds the card on show
    back whatever its grade), else a card that is better early, let through by spacing and
    not due within the waiting window, else a filler (a due probe item, else an extra item);
    None when there is none (`extra_item_can_be_drawn` False, no card better early and no
    probe item due)."""
    if settings.items_between_showings < 1:
        raise ValueError("deciding ahead of a card's answer needs spacing of at least one item")
    items = block_items(state, block, now, settings)
    candidates = candidate_counts(items, block)
    showable = [item for item in items if item.showable]
    # a card due within the waiting window is shown when due, as by the ordinary rule
    early = [item for item in items if item.early and not item.waiting]
    probes = [item for item in items if item.item == ITEM_PROBE]
    if showable:
        item = showable[int(block_generator(block).integers(len(showable)))]
        return Draw(item, item.standing, 1, candidates)
    if early:
        item = early[int(block_generator(block).integers(len(early)))]
        return Draw(item, SHOWN_BETTER_EARLY_AHEAD, 3, candidates)
    if probes:
        item = probes[int(block_generator(block).integers(len(probes)))]
        return Draw(item, SHOWN_SPACER_AHEAD, 2, candidates)
    if extra_item_can_be_drawn:
        return Draw(None, SHOWN_EXTRA_AHEAD, 2, candidates)
    return None


def draw_next_item(
    state: LaneState,
    block: Block,
    now: datetime,
    settings: LaneSettings,
    extra_item_can_be_drawn: bool = True,
) -> Draw:
    """The next item of the block by the five steps of the module's ordinary rule, drawn
    with `block_generator`. `extra_item_can_be_drawn` is False when the service found no word
    for an extra item: a waiting card then gets no filler unless a probe item is due."""
    items = block_items(state, block, now, settings)
    probes = [item for item in items if item.item == ITEM_PROBE]
    showable = [item for item in items if item.showable]
    waiting = [item for item in items if item.waiting]
    early = [item for item in items if item.early]
    candidates = candidate_counts(items, block)
    if showable:
        step, choices = 1, showable
    elif waiting and probes:
        step, choices = 2, probes
    elif waiting and extra_item_can_be_drawn:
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
    """Counts of what a block that ends now leaves for later blocks, whatever held it back."""
    words = list(state.words.values())
    cards = [word for word in words if word.lane in CARD_LANES and not word.card_closed]
    return {
        "probes": sum(probe_waits(word, now) for word in words if not word.card_closed),
        "due_cards": sum(w.memory is not None and w.memory.due <= now for w in cards),
        "new_cards": sum(w.memory is None and new_card_has_started(w, block) for w in cards),
    }


def cards_left(state: LaneState, block: Block, now: datetime, settings: LaneSettings) -> list[dict]:
    """Per card a block that ends now does not show (again), why. Listed: every card that was
    shown in the block, and every other card except those that are simply not due before the
    return. A card the block could still have shown (the reader left it) is listed with the
    reason it would have been shown for, and the card left on show unanswered as
    "on_show_unanswered"."""
    shown_in_block = {showing.word for showing in block.showings if showing.item == ITEM_CARD}
    pending = block.on_show()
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
        entry["failures_in_block"] = block.card_failures(item.word)
        left.append(entry | timing_fields(item.timing))
    return left
