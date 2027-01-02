"""What a block shows next, and when it ends: a pure function of the state, the numbers, the clock
and the block's seed (`next_item`).

Time. A block has a chosen length L. Its time runs in counted seconds, those its answers took on
screen (at most 60 each), so time away from it costs nothing. With s seconds spent, left = L - s. An
item starts only if it brings the end closer to L than stopping would, left >= t / 2 with t its
expected seconds, and is not expected to run over L by more than `LONGEST_OVERRUN_SECONDS`.

A started card is shown when FSRS asks for it (`card_timing.py`), in a block as between days. What
FSRS cannot be given exactly: a card comes back only after `items_between_showings` other items; a
moment after the end of the block becomes the end of this block or the next opportunity, whichever
is closer to the desired retention; and a day without a block is made up for on the next.

What the time is for, in this order:

    repeats   cards answered today whose next moment lies in the block, and cards for its end.
              R = the expected seconds they still take in it.
    reviews   the other cards FSRS wants today (due before the end of the study day, fuzz
              included). D = their expected seconds, repeats included.
    new work  tests and teaching, in the rest:  room = left - (1 + z) (R + D)

The extra z (`EXTRA_FOR_REVIEWS`) keeps new work from taking the time of a review that turns out
longer; what it leaves over goes to new work at the end. When room < 0 more is due than fits: the
reviews come in order of value per second and there is no new work. Else every review due is done in
this block, in random order, and room goes to new work. Value per second plays no other part for a
card that was started.

A teaching starts only if all of this holds:
  - the seconds it is expected to take today fit into the room;
  - enough of the block is left for two repeats with other items in between
    (`repeats_take_seconds`);
  - its reviews fit on every coming day (`review_load.py`).
The day's own commitment: a reader who asks for a block that goes past it gets that block, so
today's limit is the larger of the commitment and what was done before the block plus the block's
length.

Two kinds of words wait to be taught: the pool of words that failed a test, and the words that have
a memory without being chosen, mostly from a lookup while reading (`word_memory.py`). The answer of
the second kind was seen, so they are taught without a test: their first showing here is the next
review of that memory. How well they are known, which their value goes by, the memory says only once
it holds a pass that counts (`chance_known.py`); of a word only looked up, the learner model does.

A test for teaching is worth its seconds only if the word can be taught soon when it fails. The
coming days have room for C words (`pool_capacity`), and the waiting words are taught in order of
value per second. So a word is tested only if, once failed, it would be among the first C of them:
always while fewer than C wait, else when its teaching is worth more than that of the C-th. Words
drawn at random are tested all the same, for the check of the forecasts, as their share of the new
work; they never fill time on their own. A word with a memory is never tested: a front-only test is
evidence for the learner model, which is asked about words without one.

Order. A repeat whose moment has come is shown next with chance `CHANCE_OF_REPEAT`: at once but for
a little chance, so that it does not come at a fixed distance. Otherwise it is new work with chance
room / (left - the time a last teaching's repeats need), at most `MOST_CHANCE_OF_NEW`, and a review
with the rest, so that both are spread over the block and the last new word still has time for its
repeats; the reviews fill the gaps while a new word waits for its moment. Once it is too late for a
teaching, new work comes with chance room / (room + D). Cards for the end of the block come mixed
with the last of the others, over a stretch twice as long as the time they need, but not while more
is due today than fits.

When neither a review nor new work is left, a card that waits for its moment is shown early if
its recall is closer to the desired retention now than it will be tomorrow. A card that is wanted
now but was shown a moment ago needs other items in between, and only for that a test fills in.
Otherwise the block ends before its time, and the log says why:

    coming_days_full       the words that wait to be taught do not fit on the coming days
    too_late_for_new_work  they do, but not into what is left of this block
    nothing_to_show        no word waits, and none can be tested
    time_up                the block has its length

New work is picked by the rule in `new_work.py`. A word whose time of being held back is over comes
before the rule: it is tested. The candidates of the rule are tests of the words that can be tested
and teachings of the words that wait. Never a candidate: a word with a card, a word on show, a
word that cannot be asked, and a word whose last answer the numbers have not seen.

A test that would send the word to the pool carries a coin flip, drawn before the answer: heads (1
in 10), and if the test is failed, the word is held back.

One item ahead. The page holds the item after the one on show, which is decided before the answer to
that one is known, up to the end of the block: left is then counted from the expected end of the
item on show. When no item can start by that count (`END` with an item on show), nothing is held and
the answer decides: a quick one can leave time for another item. Nor is anything held when there is
no review and no new work to show (`WAIT`): the answer can bring some, as when a card is failed.

How far a block runs over. An item held is shown however long the answer before it took. With a the
seconds of that answer, u those expected of it and t those expected of the item held, the block had
at least u + t / 2 seconds left when the item was decided. When answers take what is expected, a
block runs over by at most t / 2. When the answer before is slow (a > u), the time can run out
during it and the item held still follows: the block then runs over by the rest of one item and one
whole item more. Nothing is decided ahead once the time is up, so at most one item starts after
that. An answer counts for at most 60 seconds, so in counted seconds the block runs over by at most
60 + 60 - u - t / 2.

Every draw comes from generators seeded with the block's seed and the number of the item.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

import numpy as np

from leveler.scheduling.card_memory import SECONDS_PER_DAY
from leveler.study.card_timing import (
    NEXT_OPPORTUNITY,
    CourseStart,
    closer_to_target,
    moment_in_block,
    showings_ahead,
)
from leveler.study.new_work import Candidates, pick_new_work
from leveler.study.review_load import review_seconds_ahead, with_overflow
from leveler.study.settings import StudySettings
from leveler.study.state import (
    ACTION_REVIEW,
    ACTION_TEACH,
    ACTION_TEST,
    STANDING_HELD_BACK,
    STANDING_NEW,
    STANDING_POOL,
    STANDING_REMEMBERED,
    STANDING_RESTING,
    STANDING_TEST_AGAIN,
    Block,
    Card,
    StudyState,
)
from leveler.study.study_day import end_of_study_day, study_day
from leveler.study.word_numbers import WordNumbers

LONGEST_OVERRUN_SECONDS = 30.0
EXTRA_FOR_REVIEWS = 0.1  # of the seconds expected of cards already started
MOST_CHANCE_OF_NEW = 0.9  # while cards are due: a review can stand anywhere
CHANCE_OF_REPEAT = 0.75  # when one can be shown and there is something else to show
# Most words need no more on their first day; one that does goes on in the next block.
REPEATS_IN_BLOCK = 2
# A block opened so soon after another goes on with its distance between two showings of a word.
SAME_SITTING = timedelta(minutes=10)

ITEM, WAIT, END = "item", "wait", "end"

REASON_REPEAT = "repeat"  # answered today, and FSRS wants it again
REASON_CLOSING = "end_of_block"  # its moment is after the block, tomorrow further from it than now
REASON_EARLY = "early"  # nothing else is left to show while it waits for its moment
REASON_DUE = "due"
REASON_DUE_BY_VALUE = "due_by_value"  # more is due than fits
REASON_HELD_BACK_OVER = "held_back_over"
REASON_BEST = "best_first"
REASON_RANDOM = "random_test"
REASON_FILLER = "between_repeats"  # a card is wanted and must not follow itself so soon

END_TIME_UP = "time_up"
END_COMING_DAYS_FULL = "coming_days_full"
END_TOO_LATE = "too_late_for_new_work"
END_NOTHING = "nothing_to_show"
ENDS_BY_RULE = frozenset({END_TIME_UP, END_COMING_DAYS_FULL, END_TOO_LATE, END_NOTHING})

# the streams of random numbers of an item; the last draws its front (`fronts.py`)
_CHOICE, _COIN, _NEW_WORK, FRONT_STREAM = range(4)


@dataclass(frozen=True)
class Decision:
    """`kind`: an item to show, `WAIT` (decide again after the answer to the item on show) or
    `END` (`reason`: why); with an item on show, `END` says that by the time it is expected to
    take none follows it."""

    kind: str
    reason: str | None = None
    word: str | None = None
    action: str | None = None
    # The chance the item had of coming next, over all draws of the decision; and, for new work,
    # the chance the rule had of picking it, given that new work came next.
    chance: float | None = None
    rule_chance: float | None = None
    by_random_part: bool = False
    # of a test: {"chance", "draw", "held", "days"}; None when its failure sends no word to the pool
    hold_back: dict | None = None
    seen: dict = field(default_factory=dict)  # what the decision saw, for the log


@dataclass(frozen=True)
class CardToday:
    """A card that is to be shown today (again)."""

    word: str
    seconds: float  # it is still expected to take today
    at: datetime  # not to be shown before
    closing: bool  # to be shown as late in the block as can be
    held_apart: bool  # too few other items came since its last showing
    per_second: float
    now_rather_than_tomorrow: bool  # its recall is closer to the desired retention


@dataclass(frozen=True)
class Today:
    repeats: list[CardToday]  # and the closing cards
    due: list[CardToday]

    @property
    def repeat_seconds(self) -> float:
        return sum(card.seconds for card in self.repeats)

    @property
    def due_seconds(self) -> float:
        return sum(card.seconds for card in self.due)


def starts_in_time(seconds: float, left: float) -> bool:
    """Whether an item expected to take `seconds` may start with `left` seconds of the block."""
    return left >= seconds / 2 and seconds - left <= LONGEST_OVERRUN_SECONDS


def repeats_take_seconds(numbers: WordNumbers, settings: StudySettings) -> float:
    """The least time a block must still have for a word taught now: its first showing and
    `REPEATS_IN_BLOCK` more, each after the other items that must come between."""
    showings = 1 + REPEATS_IN_BLOCK * (settings.items_between_showings + 1)
    return showings * numbers.seconds.learning_showing


def held_apart(state: StudyState, block: Block | None, word: str, settings: StudySettings) -> bool:
    """Whether too few other items came since the word's last showing in this sitting."""
    others = state.others_since(word, block, SAME_SITTING) if block else None
    return others is not None and others < settings.items_between_showings


def cards_today(
    state: StudyState,
    numbers: WordNumbers,
    now: datetime,
    time_zone: str,
    settings: StudySettings,
    block: Block | None = None,
    left: float = 0.0,
) -> Today:
    """The cards still to be shown today, by FSRS's moment for each (`card_timing.py`). `left`: the
    seconds left in `block`."""
    today, day_end = study_day(now, time_zone), end_of_study_day(now, time_zone)
    block_end = now + timedelta(seconds=max(left, 0.0))
    closed = {
        item.word
        for item in (block.items if block else ())
        if item.shown["reason"] == REASON_CLOSING
    }
    retention = settings.desired_retention
    repeats, due = [], []
    for word, card in state.cards.items():
        memory = numbers.schedule[word]
        moment = moment_in_block(memory, now, block_end, day_end, retention, word in closed)
        if moment is None:
            continue
        elapsed = max((moment.at - memory.last_review).total_seconds(), 0.0) / SECONDS_PER_DAY
        # to a tenth of a day for a card not answered today, so that its course is worked out once
        answered_today = card.answers[-1].study_day == today
        course = CourseStart(
            memory.state,
            round(elapsed, 4 if answered_today else 1),
            closed=moment.closing or word in closed,
            first_day=card.answers[0].study_day == today,
            repeat=answered_today,
        )
        showings = showings_ahead([course], 0, retention, numbers.correction)[0, 0]
        (repeats if answered_today or moment.closing else due).append(
            CardToday(
                word,
                float(showings) * numbers.seconds.card_showing,
                moment.at,
                moment.closing,
                held_apart(state, block, word, settings),
                float(numbers.review.per_second[numbers.rows[word]]),
                closer_to_target(memory, now, now + NEXT_OPPORTUNITY, retention),
            )
        )
    return Today(repeats, due)


def generator(block: Block, stream: int) -> np.random.Generator:
    return np.random.default_rng([block.seed, len(block.items), stream])


def next_item(
    state: StudyState,
    block: Block,
    numbers: WordNumbers,
    can_be_asked: np.ndarray,
    now: datetime,
    settings: StudySettings,
) -> Decision:
    """The item to follow the block's last one (module docstring). `can_be_asked`, (words,): the
    words of `numbers` that have a front and a meaning to show."""
    seconds = numbers.seconds
    left = block.chosen_seconds - block.seconds_spent()
    on_show = block.on_show()
    if on_show is not None:
        if block.ahead() is not None:
            raise ValueError("an item is decided ahead already")
        on_show_takes = seconds.test if on_show.action == ACTION_TEST else seconds.card_showing
        left -= on_show_takes
        now += timedelta(seconds=on_show_takes)  # when the item decided here comes on screen
    card_can_start = starts_in_time(seconds.card_showing, left)
    test_can_start = starts_in_time(seconds.test, left)
    if not card_can_start and not test_can_start:
        return Decision(END, END_TIME_UP)

    today = cards_today(state, numbers, now, block.time_zone, settings, block, left)
    room = left - (1 + EXTRA_FOR_REVIEWS) * (today.repeat_seconds + today.due_seconds)
    if on_show is not None and on_show.action == ACTION_TEACH:  # its repeats are still to come
        today_seconds = numbers.new_card_seconds[numbers.rows[on_show.word], 0]
        room -= max(float(today_seconds) - on_show_takes, 0.0)
    elif on_show is not None and on_show.action == ACTION_REVIEW:  # this showing is in both sums
        room += on_show_takes
    seen = {
        "left_seconds": left,
        "repeat_seconds": today.repeat_seconds,
        "due_seconds": today.due_seconds,
        "room_seconds": room,
        "repeats": len(today.repeats),
        "due": len(today.due),
    }
    waiting = [card for card in today.repeats if not card.held_apart and card_can_start]
    repeats = [card for card in waiting if not card.closing and card.at <= now]
    due = [card for card in today.due if not card.held_apart and card_can_start]
    closing_seconds = sum(card.seconds for card in today.repeats if card.closing)
    closing = []
    if left <= 2 * (closing_seconds + seconds.card_showing) and (room >= 0 or not due):
        closing = [card for card in waiting if card.closing]
    # a test may end the block a little late, but not in the place of a card
    new_has_room = test_can_start and room >= seconds.test / (2 if not today.due else 1)
    new = None
    if new_has_room:
        new = _new_work(state, block, numbers, can_be_asked, now, settings, left, room, seen)
    draws = generator(block, _CHOICE)
    chance = 1.0

    if repeats:
        of_repeat = CHANCE_OF_REPEAT if due or closing or new else 1.0
        if draws.random() < of_repeat:
            card = repeats[int(draws.integers(len(repeats)))]
            chance = of_repeat / len(repeats)
            return Decision(ITEM, REASON_REPEAT, card.word, ACTION_REVIEW, chance, seen=seen)
        chance -= of_repeat

    if closing:
        # in proportion, so that the last of both come at the end
        others = (today.due_seconds if due else 0.0) + (room if new else 0.0)
        of_closing = closing_seconds / (closing_seconds + others)
        if draws.random() < of_closing:
            card = closing[int(draws.integers(len(closing)))]
            chance *= of_closing / len(closing)
            return Decision(ITEM, REASON_CLOSING, card.word, ACTION_REVIEW, chance, seen=seen)
        chance *= 1 - of_closing

    if due:
        of_new = 0.0
        if new:
            window = left - repeats_take_seconds(numbers, settings)
            if window <= 0:
                window = room + today.due_seconds
            of_new = min(room / window, MOST_CHANCE_OF_NEW)
        if not draws.random() < of_new:
            chance *= 1 - of_new
            if room < 0:
                card = max(due, key=lambda card: card.per_second)
                reason = REASON_DUE_BY_VALUE
            else:
                card = due[int(draws.integers(len(due)))]
                chance /= len(due)
                reason = REASON_DUE
            return Decision(ITEM, reason, card.word, ACTION_REVIEW, chance, seen=seen)
        chance *= of_new

    if new is not None:
        return replace(new, chance=chance * new.chance)
    early = [card for card in waiting if card.now_rather_than_tomorrow]
    if early:
        card = min(early, key=lambda card: card.at)
        reason = REASON_CLOSING if card.closing else REASON_EARLY
        return Decision(ITEM, reason, card.word, ACTION_REVIEW, chance, seen=seen)
    wanted_soon = any(card.held_apart and card.at <= now for card in today.repeats + today.due)
    if wanted_soon and card_can_start and test_can_start:
        filler = _new_work(
            state, block, numbers, can_be_asked, now, settings, left, room, seen, filler=True
        )
        if filler is not None:
            return replace(filler, chance=chance * filler.chance)
    if on_show is not None:
        return Decision(WAIT)
    if not new_has_room:  # not looked for above, and the reason of the end depends on it
        _new_work(state, block, numbers, can_be_asked, now, settings, left, room, seen)
    reason = END_NOTHING
    waits = seen["pool"] + seen["remembered"]
    if not seen["pool_that_fits_coming_days"] and (waits or seen["pool_capacity"] < 1):
        reason = END_COMING_DAYS_FULL
    elif waits or seen["tests_ranked"]:
        reason = END_TOO_LATE
    return Decision(END, reason, seen=seen)


def _new_work(
    state: StudyState,
    block: Block,
    numbers: WordNumbers,
    can_be_asked: np.ndarray,
    now: datetime,
    settings: StudySettings,
    left: float,
    room: float,
    seen: dict,
    filler: bool = False,
) -> Decision | None:
    """The test or the teaching that comes if new work comes next, or None. Its `chance` is that
    of coming then. `filler`: a test to stand between two showings of a card, of a random word when
    none is wanted for teaching."""
    draws = generator(block, _NEW_WORK)
    can_test = can_be_asked & ~numbers.has_memory
    ranked = can_test.copy()
    # the words that wait to be taught, and those of them that can come now
    waiting = can_be_asked & numbers.has_memory & ~numbers.chosen
    can_teach = waiting.copy()
    test_again = []
    standings = {}
    for word in state.words_with_a_past():
        row = numbers.rows.get(word)
        if row is None or not can_be_asked[row]:
            continue
        standing = state.standing(word, now, settings, numbers.memories).kind
        standings[word] = standing
        ranked[row] &= standing == STANDING_NEW
        waiting[row] = can_teach[row] = standing in (STANDING_POOL, STANDING_REMEMBERED)
        # a word of the pool can be tested again by the random part only
        can_test[row] &= standing in (
            STANDING_NEW,
            STANDING_RESTING,
            STANDING_HELD_BACK,
            STANDING_POOL,
            STANDING_TEST_AGAIN,
        )
        answered_at = state.last_answer_at(word)
        if (answered_at is not None and answered_at > numbers.at) or held_apart(
            state, block, word, settings
        ):
            can_test[row] = ranked[row] = can_teach[row] = False
        elif standing == STANDING_TEST_AGAIN:
            test_again.append(row)
    for item in block.items:  # shown and not answered yet, or answered a moment ago
        row = numbers.rows[item.word]
        if not item.done or held_apart(state, block, item.word, settings):
            can_test[row] = ranked[row] = can_teach[row] = False

    pool = np.flatnonzero(can_teach)
    ahead = _coming_days_with_overflow(state, block, numbers, now, settings, seen)
    daily = settings.daily_commitment_seconds
    new_card = numbers.new_card_seconds[pool]
    fits_coming_days = (ahead + new_card[:, 1:] <= daily).all(axis=1)
    capacity = pool_capacity(ahead, numbers.typical_new_card_seconds, settings)
    fits_block = (new_card[:, 0] <= room) & (left >= repeats_take_seconds(numbers, settings))
    teach = pool[fits_coming_days & fits_block & (not filler)]
    ranked &= taught_soon(numbers, waiting, capacity)
    seen |= {
        "pool": int((waiting & ~numbers.has_memory).sum()),
        "remembered": int((waiting & numbers.has_memory).sum()),
        "pool_capacity": capacity,
        "pool_that_fits_coming_days": int(fits_coming_days.sum()),
        "pool_that_fits": len(teach),
        "tests_ranked": int(ranked.sum()),
        "fullest_coming_day_seconds": float(ahead.max()),
    }
    if test_again:
        row = test_again[int(draws.integers(len(test_again)))]
        word, chance = numbers.words[row], 1 / len(test_again)
        return Decision(ITEM, REASON_HELD_BACK_OVER, word, ACTION_TEST, chance, 1.0, seen=seen)

    tests = np.flatnonzero(can_test)
    rows = np.concatenate([teach, tests])
    is_teaching = np.arange(len(rows)) < len(teach)
    pick = pick_new_work(
        Candidates(
            is_teaching,
            numbers.chance_known[rows],
            np.where(is_teaching, numbers.teaching.gain[rows], numbers.test.gain[rows]),
            np.where(is_teaching, numbers.teaching.seconds[rows], numbers.test.seconds[rows]),
            is_teaching | ranked[rows],
            np.where(is_teaching, 0.0, numbers.general_rate[rows]),
        ),
        1.0 if filler and not ranked.any() else settings.random_test_share,
        draws,
    )
    if pick is None:
        return None
    word = numbers.words[rows[pick.index]]
    if is_teaching[pick.index]:
        return Decision(ITEM, REASON_BEST, word, ACTION_TEACH, pick.chance, pick.chance, seen=seen)
    hold_back = None
    if standings.get(word, STANDING_NEW) in (STANDING_NEW, STANDING_RESTING):
        coin = float(generator(block, _COIN).random())
        hold_back = {
            "chance": settings.held_back_share,
            "draw": coin,
            "held": coin < settings.held_back_share,
            "days": settings.held_back_days,
        }
    reason = REASON_RANDOM if pick.by_random_part else REASON_BEST
    return Decision(
        ITEM,
        REASON_FILLER if filler else reason,
        word,
        ACTION_TEST,
        pick.chance,
        pick.chance,
        pick.by_random_part,
        hold_back,
        seen,
    )


def taught_soon(numbers: WordNumbers, waiting: np.ndarray, capacity: float) -> np.ndarray:
    """(words,): whether a word that fails a test now would be among the first `capacity` words that
    wait to be taught, which are taught in order of value per second."""
    places = int(capacity)
    if places < 1:
        return np.zeros(len(waiting), dtype=bool)
    values = numbers.teaching.per_second[waiting]
    if len(values) < places:
        return np.ones(len(waiting), dtype=bool)
    return numbers.value_once_failed > np.partition(values, -places)[-places]


def pool_capacity(
    ahead: np.ndarray, new_card_seconds: np.ndarray, settings: StudySettings
) -> float:
    """How many words can be taught over the next `days_until_taught` days beside the reviews of
    the coming days, `ahead`: that many days times the largest number x of new cards a day for which

        ahead(d) + x * (new(0) + ... + new(d - 1)) <= daily commitment    on every coming day d

    counting on day d the cards started on days 1 to d, but on none after the last teaching day.
    `new_card_seconds`: new(0), new(1), ... of a typical word (`review_load.py`)."""
    teaching_days = settings.days_until_taught
    upto = np.concatenate([[0.0], np.cumsum(new_card_seconds)])
    day = np.arange(1, len(ahead) + 1)
    of_one_a_day = upto[day] - upto[np.maximum(day - teaching_days, 0)]
    most = ((settings.daily_commitment_seconds - ahead) / of_one_a_day).min()
    return teaching_days * max(float(most), 0.0)


def coming_days(
    cards: Iterable[Card],
    numbers: WordNumbers,
    now: datetime,
    time_zone: str,
    settings: StudySettings,
) -> np.ndarray:
    """(days,): the review seconds of each coming day from these cards."""
    return review_seconds_ahead(
        cards,
        numbers.schedule,
        now,
        time_zone,
        numbers.seconds.card_showing,
        settings.days_ahead,
        settings.desired_retention,
        numbers.correction,
    )


def _coming_days_with_overflow(
    state: StudyState,
    block: Block,
    numbers: WordNumbers,
    now: datetime,
    settings: StudySettings,
    seen: dict,
) -> np.ndarray:
    """`coming_days` with what is due today and goes past today's limit moved on."""
    done_today = state.seconds_on(study_day(now, block.time_zone))
    daily = settings.daily_commitment_seconds
    today_limit = max(daily, done_today - block.seconds_spent() + block.chosen_seconds)
    not_today = seen["repeat_seconds"] + seen["due_seconds"] - (today_limit - done_today)
    ahead = coming_days(state.cards.values(), numbers, now, block.time_zone, settings)
    return with_overflow(ahead, not_today, daily)
