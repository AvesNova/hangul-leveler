"""The log of the study blocks and the state folded from it.

The log is append-only JSONL, one event per line: `{"id", "kind", "time", ...}`, the time in UTC.
`StudyState.apply` is the only way state changes, live and after a restart alike, so the state is
always exactly what the log says. Lines are never rewritten. A kind this module does not know
raises. The kinds:

    block_start         a block was opened: its length, seed, book, settings and forecasts; with
                        `earlier_front_settings`, the settings of the earlier rule for fronts, in
                        blocks from before data format 19 (`fronts.py`)
    item_shown          an item was decided: the word, what is done with it, front and back, and
                        everything the choice was made from (`app/study_blocks.py`)
    answer              the item was answered: the taps, the seconds of each screen and, for a
                        card, the grade
    answer_correction   a change of mind about an answered item, with the taps and the grade as
                        they are after it
    first_sight         the first time the reader saw a word's answer, in any log, was taken in:
                        the forecast of just before it, which the word's memory starts from
    card_repair         a card put right after the fact: another word, another meaning, without
                        some of its answers, or closed (never shown again)
    item_flag           a note for the developers; changes nothing
    block_end           the block is over, and how many of its items were on screen
    carried_over        the lines before it were translated from an earlier log

An item is one of three actions: a *test* (the front alone, one tap), *teaching* (a word's first
card: front, tap, meaning, second tap) and a *review* (any later showing of the card). An item is
decided one ahead of the screen, so a block's last items may never have been on it: `block_end`
says how many were (`items`), and the state forgets the rest.

A card says that the blocks chose a word for scheduled reviews, and holds its answers. How well the
word is remembered is not in this state: it follows from the events of every log
(`word_memory.py`), and a word can have a memory without a card.

What a word is to the block follows from its tests and its card, and from whether it has a memory
(`StudyState.standing`):

    new        never tested, or its rest is over: it can be tested
    resting    passed its last test, or its card was dropped, a short while ago
    held_back  failed a test, and the coin flip of that test held it back from teaching
    test_again was held back for long enough: it is tested once more
    pool       failed a test and waits to be taught
    remembered has a memory and no card: it can be taught without a test
    card       has a card
    closed     its card was closed by a repair: never shown again

Nothing of this is stored, so a corrected answer needs no other line to be put right.
"""

from __future__ import annotations

import copy
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path

from leveler.learner.observations import FOUR_BUTTON_SCALE, THREE_BUTTON_SCALE
from leveler.learner.screen_times import visible_ms
from leveler.scheduling.card_memory import card_grade
from leveler.scheduling.fsrs7 import Grade
from leveler.stored import read_jsonl
from leveler.study.settings import StudySettings
from leveler.study.study_day import study_day
from leveler.study.word_memory import FROM_CARD, WordEvent

LOG_FILE = "study_blocks.jsonl"  # in the folder of the reading log it goes with

KIND_BLOCK_START = "block_start"
KIND_ITEM_SHOWN = "item_shown"
KIND_ANSWER = "answer"
KIND_ANSWER_CORRECTION = "answer_correction"
KIND_FIRST_SIGHT = "first_sight"
KIND_CARD_REPAIR = "card_repair"
KIND_ITEM_FLAG = "item_flag"
KIND_BLOCK_END = "block_end"
KIND_CARRIED_OVER = "carried_over"

ACTION_TEST, ACTION_TEACH, ACTION_REVIEW = "test", "teach", "review"

STANDING_NEW = "new"
STANDING_RESTING = "resting"
STANDING_HELD_BACK = "held_back"
STANDING_TEST_AGAIN = "test_again"
STANDING_POOL = "pool"
STANDING_REMEMBERED = "remembered"
STANDING_CARD = "card"
STANDING_CLOSED = "closed"
# the blocks have plans for the word, or never touch it: nothing else should show it
STANDINGS_IN_HAND = frozenset(
    {STANDING_HELD_BACK, STANDING_TEST_AGAIN, STANDING_POOL, STANDING_CARD, STANDING_CLOSED}
)

# Where the learner model reads an answer from (`evidence_in` of an answer line): this log, or, for
# lines carried over from the earlier log, the quiz log that already held it. None: no evidence.
EVIDENCE_HERE, EVIDENCE_IN_QUIZ_LOG = "study_log", "quiz_log"

# A screen left open with the phone awake looks like a long answer: no answer counts for more.
LONGEST_ANSWER_SECONDS = 60.0

# The tap that passes a test, by the buttons it was on.
_PASS = {FOUR_BUTTON_SCALE: "known", THREE_BUTTON_SCALE: "know"}


def seconds_on_screen(answer_line: dict) -> float:
    """The time an answered item's screens were on show with the page visible."""
    return (
        sum(
            visible_ms(screen["duration_ms"], screen.get("hidden_ms"))
            for screen in answer_line["screens"]
        )
        / 1000.0
    )


@dataclass
class Item:
    """One item of a block, decided at `shown_at`."""

    id: str
    block: str
    word: str
    action: str
    with_reveal: bool  # the meaning and a second tap follow the first
    shown_at: datetime
    shown: dict  # its `item_shown` line
    answer_line: dict | None = None  # its `answer` line
    answered_at: datetime | None = None
    study_day: date | None = None
    # the taps, and for a card the grade, as last corrected
    answer: str | None = None
    self_grade: str | None = None
    grade: Grade | None = None
    left_out: bool = False  # by a repair: what was shown was not the word
    corrections: set[str] = field(default_factory=set)

    @property
    def done(self) -> bool:
        return self.answer_line is not None

    @property
    def passed(self) -> bool:
        """Whether an answered item was passed: a test by the top button, a card by any grade
        but Again."""
        if self.action != ACTION_TEST:
            return self.grade != Grade.AGAIN
        return self.answer == _PASS[self.answer_line["answer_scale"]]

    @property
    def event_id(self) -> str:
        """The id of the answer as an event of its word: that of the quiz log when both logs have
        the answer, so that it counts once."""
        return self.answer_line.get("observation") or self.answer_line["id"]

    @property
    def counted_seconds(self) -> float:
        return min(seconds_on_screen(self.answer_line), LONGEST_ANSWER_SECONDS)


@dataclass
class Card:
    word: str
    part_of_speech: str | None
    gloss: str
    answers: list[Item]  # by time, the first one its teaching

    @property
    def results(self) -> list[tuple[date, Grade]]:
        """The study day and the grade of each answer."""
        return [(answer.study_day, answer.grade) for answer in self.answers]


def count_lapses(results: Iterable[tuple[date, Grade]]) -> int:
    """The failed reviews among a card's `Card.results`. As in Anki a review is one a day, and its
    repeats until it is passed are not reviews of their own: a lapse is a study day after the
    first one whose first answer was Again."""
    first_of_day: dict[date, Grade] = {}
    for day, grade in results:
        first_of_day.setdefault(day, grade)
    return sum(grade == Grade.AGAIN for grade in list(first_of_day.values())[1:])


@dataclass
class Block:
    id: str
    book: str
    started: datetime
    start: dict  # its `block_start` line
    items: list[Item] = field(default_factory=list)
    ended_at: datetime | None = None
    end_reason: str | None = None

    @property
    def ended(self) -> bool:
        return self.ended_at is not None

    @property
    def seed(self) -> int:
        return int(self.start["seed"])

    @property
    def chosen_seconds(self) -> float:
        return self.start["chosen_seconds"]

    @property
    def time_zone(self) -> str:
        return self.start["time_zone"]

    @property
    def settings(self) -> StudySettings:
        return StudySettings.from_dict(self.start["settings"])

    def seconds_spent(self) -> float:
        """The counted seconds of the block's answers: time away from it is not in them."""
        return sum(item.counted_seconds for item in self.items if item.done)

    def on_show(self) -> Item | None:
        """The item on screen: the first one not answered."""
        return next((item for item in self.items if not item.done), None)

    def ahead(self) -> Item | None:
        """The item decided after the one on show and held by the page."""
        unanswered = [item for item in self.items if not item.done]
        return unanswered[1] if len(unanswered) > 1 else None


@dataclass(frozen=True)
class Standing:
    """What a word is to the block (module docstring), and until when, for the kinds that end."""

    kind: str
    until: datetime | None = None


class StudyState:
    def __init__(self) -> None:
        self.cards: dict[str, Card] = {}
        self.dropped: dict[str, tuple[Card, datetime]] = {}  # the word's card dropped last
        self.closed: set[str] = set()
        self.tests: dict[str, list[Item]] = {}  # each word's answered tests, by time
        self.items: dict[str, Item] = {}
        self.blocks: dict[str, Block] = {}
        # (word, event id) -> the forecast from just before a first sight (`word_memory.py`)
        self.first_sights: dict[tuple[str, str], float] = {}
        self.flag_keys: set[str] = set()

    @classmethod
    def from_log(cls, path: Path) -> StudyState:
        return cls.from_lines(read_jsonl(path))

    @classmethod
    def from_lines(cls, lines: Iterable[dict]) -> StudyState:
        state = cls()
        for line in lines:
            state.apply(line)
        return state

    def snapshot(self) -> StudyState:
        """The state as it is now, untouched by the lines that this one takes in later. The lines
        that the items and blocks hold are shared: nothing changes a line."""
        items = {}
        for id_, item in self.items.items():
            items[id_] = copied = copy.copy(item)
            copied.corrections = set(item.corrections)

        def copied_card(card: Card) -> Card:
            return replace(card, answers=[items[answer.id] for answer in card.answers])

        found = StudyState()
        found.cards = {word: copied_card(card) for word, card in self.cards.items()}
        found.dropped = {word: (copied_card(card), at) for word, (card, at) in self.dropped.items()}
        found.closed = set(self.closed)
        found.tests = {word: [items[t.id] for t in tests] for word, tests in self.tests.items()}
        found.items = items
        found.blocks = {
            id_: replace(block, items=[items[item.id] for item in block.items])
            for id_, block in self.blocks.items()
        }
        found.first_sights = dict(self.first_sights)
        found.flag_keys = set(self.flag_keys)
        return found

    # ---- what the block asks --------------------------------------------------------------------

    def open_block(self) -> Block | None:
        return next((block for block in self.blocks.values() if not block.ended), None)

    def answered(self) -> list[Item]:
        """Every answered item, by the time of its answer."""
        return sorted(
            (item for item in self.items.values() if item.done), key=lambda item: item.answered_at
        )

    def seconds_on(self, day: date) -> float:
        """The counted seconds of the answers given on a study day."""
        return sum(
            item.counted_seconds
            for item in self.items.values()
            if item.done and item.study_day == day
        )

    def last_answer_at(self, word: str) -> datetime | None:
        """When the word was last answered in a block, as a test or as a card."""
        times = [item.answered_at for item in self.tests.get(word, ())]
        for card in (self.cards.get(word), self.dropped.get(word, (None,))[0]):
            if card is not None:
                times.append(card.answers[-1].answered_at)
        return max(times, default=None)

    def answers_seen(self) -> list[WordEvent]:
        """The sights of a word's answer in the blocks: every card answer, and the tests of an
        earlier form that ended in a reveal."""
        return [
            WordEvent(
                item.word,
                item.event_id,
                item.answered_at,
                item.grade or card_grade(item.answer, item.self_grade),
                FROM_CARD,
            )
            for item in self.items.values()
            if item.done and item.with_reveal and not item.left_out
        ]

    def answer_ids(self) -> set[str]:
        """The event ids of all answers in the blocks, those left out included."""
        return {item.event_id for item in self.items.values() if item.done}

    def words_with_a_past(self) -> set[str]:
        """The words whose standing is anything but new."""
        return {*self.cards, *self.dropped, *self.closed, *self.tests}

    def standing(
        self,
        word: str,
        now: datetime,
        settings: StudySettings,
        remembered: Collection[str] = frozenset(),
    ) -> Standing:
        """`remembered`: the words that have a memory; without them, the standing by the tests and
        the cards alone."""
        if word in self.closed:
            return Standing(STANDING_CLOSED)
        if word in self.cards:
            return Standing(STANDING_CARD)
        rest = timedelta(days=settings.rest_after_pass_days)
        tests = self.tests.get(word, [])
        if word in self.dropped:
            dropped_at = self.dropped[word][1]
            tests = [test for test in tests if test.answered_at > dropped_at]
            if now < dropped_at + rest:
                return Standing(STANDING_RESTING, dropped_at + rest)
        held = [test for test in tests if not test.passed and self._coin_held(test)]
        if held:
            # whatever a random test said in between, the word is tested when its time is over
            until = held[-1].answered_at + timedelta(days=held[-1].shown["hold_back"]["days"])
            if now < until:
                return Standing(STANDING_HELD_BACK, until)
            tests = [test for test in tests if test.answered_at >= until]
        if word in remembered:
            return Standing(STANDING_REMEMBERED)
        if not tests:
            return Standing(STANDING_TEST_AGAIN, until) if held else Standing(STANDING_NEW)
        if tests[-1].passed:
            until = tests[-1].answered_at + rest
            return Standing(STANDING_RESTING, until) if now < until else Standing(STANDING_NEW)
        return Standing(STANDING_POOL)

    @staticmethod
    def _coin_held(test: Item) -> bool:
        coin = test.shown["hold_back"]
        return coin is not None and coin["held"]

    def others_since(self, word: str, block: Block, within: timedelta) -> int | None:
        """How many other items were decided since the word's last one in `block`, or in the block
        before it when that ended no longer than `within` before the start; None: it had none."""
        earlier = [other for other in self.blocks.values() if other.started < block.started]
        previous = max(earlier, key=lambda other: other.started, default=None)
        items = list(block.items)
        if (
            previous is not None
            and previous.ended_at is not None
            and block.started - previous.ended_at <= within
        ):
            items = [*previous.items, *items]
        for others, item in enumerate(reversed(items)):
            if item.word == word:
                return others
        return None

    # ---- the fold -------------------------------------------------------------------------------

    def apply(self, line: dict) -> None:
        handler = getattr(self, f"_apply_{line['kind']}", None)
        if handler is None:
            raise ValueError(f"study log: unknown kind {line['kind']!r} (line id {line.get('id')})")
        handler(line)

    def _apply_block_start(self, line: dict) -> None:
        started = datetime.fromisoformat(line["time"])
        self.blocks[line["block"]] = Block(line["block"], line["book"], started, line)

    def _apply_block_end(self, line: dict) -> None:
        block = self.blocks[line["block"]]
        never_shown = block.items[line["items"] :]
        if line["items"] > len(block.items) or any(item.done for item in never_shown):
            raise ValueError(
                f"study log: block_end of {block.id} counts {line['items']} items on screen "
                f"(line id {line.get('id')})"
            )
        block.ended_at = datetime.fromisoformat(line["time"])
        block.end_reason = line["reason"]
        del block.items[line["items"] :]
        for item in never_shown:
            del self.items[item.id]

    def _apply_item_shown(self, line: dict) -> None:
        if line["action"] not in (ACTION_TEST, ACTION_TEACH, ACTION_REVIEW):
            raise ValueError(f"study log: unknown action {line['action']!r}")
        item = Item(
            line["item"],
            line["block"],
            line["word"],
            line["action"],
            line["with_reveal"],
            datetime.fromisoformat(line["time"]),
            line,
        )
        self.items[item.id] = item
        self.blocks[item.block].items.append(item)

    def _apply_answer(self, line: dict) -> None:
        item = self.items[line["item"]]
        if item.done:
            raise ValueError(f"study log: {item.id} is answered twice (line id {line.get('id')})")
        item.answer_line = line
        item.answered_at = datetime.fromisoformat(line["time"])
        item.study_day = study_day(item.answered_at, line["time_zone"])
        self._take_result(item, line)
        if item.action == ACTION_TEST:
            if line["answer_scale"] not in _PASS:
                raise ValueError(f"study log: a test on unknown buttons {line['answer_scale']!r}")
            self.tests.setdefault(item.word, []).append(item)
            return
        if item.action == ACTION_TEACH:
            if item.word in self.cards:
                raise ValueError(f"study log: {item.word} is taught and has a card already")
            self.cards[item.word] = Card(
                item.word,
                item.shown["part_of_speech"],
                item.shown["gloss"],
                [item],
            )
        else:
            self.cards[item.word].answers.append(item)
        if line["dropped"]:
            self._drop(item.word, item.answered_at)

    @staticmethod
    def _take_result(item: Item, line: dict) -> None:
        item.answer, item.self_grade = line["answer"], line["self_grade"]
        if item.action != ACTION_TEST:
            item.grade = Grade[line["grade"]]

    def _drop(self, word: str, at: datetime) -> None:
        self.dropped[word] = (self.cards.pop(word), at)

    def _apply_answer_correction(self, line: dict) -> None:
        item = self.items[line["item"]]
        item.corrections.add(line["correction"])
        self._take_result(item, line)
        if item.action == ACTION_TEST:
            return
        if item.word not in self.cards:  # dropped at the answer that is corrected
            self.cards[item.word] = self.dropped.pop(item.word)[0]
        if line["dropped"]:
            self._drop(item.word, item.answered_at)

    def _apply_first_sight(self, line: dict) -> None:
        key = (line["word"], line["event"])
        if key in self.first_sights:
            raise ValueError(f"study log: {key} is taken in twice (line id {line.get('id')})")
        self.first_sights[key] = line["read_without_lookup"]

    def _apply_card_repair(self, line: dict) -> None:
        """`word_after` and `gloss` hold from now on; `answers_left_out` (item ids) are no answers
        to the word, and a card without any other is none; `closed`: the word is never shown
        again."""
        old, new = line["word"], line["word_after"]
        if any(
            item.word == old and not item.done and not self.blocks[item.block].ended
            for item in self.items.values()
        ):
            raise ValueError(f"study log: card_repair of {old}, which is on show")
        if new != old:
            if new in self.words_with_a_past():
                raise ValueError(f"study log: card_repair gives {old} the used word {new}")
            for item in self.items.values():
                if item.word == old:
                    item.word = new
            if old in self.tests:
                self.tests[new] = self.tests.pop(old)
        for item_id in line["answers_left_out"]:
            item = self.items[item_id]
            if item.word != new:
                raise ValueError(
                    f"study log: card_repair of {old} leaves out {item_id}, not its own"
                )
            item.left_out = True
        card = self.cards.pop(old, None)
        if line["closed"]:
            self.closed.add(new)
        elif card is not None:
            card.word, card.gloss = new, line["gloss"]
            card.answers = [item for item in card.answers if not item.left_out]
            if card.answers:
                self.cards[new] = card

    def _apply_item_flag(self, line: dict) -> None:
        self.flag_keys.add(line["flag"])

    def _apply_carried_over(self, line: dict) -> None:
        """What it says is for the reader of the logs (`Reader.require_earlier_log_gone`)."""
