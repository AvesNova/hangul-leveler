"""The experiment's log and the server-side state folded from it.

The log is append-only JSONL, one event per line: `{"id", "kind", "time", ...}` with the time
in UTC. `LaneState.apply` is the only way state changes, live and after a restart alike, so
the state is always exactly what the log says: `LaneState.from_log(path)` rebuilds it.

Lines are never rewritten. A change of mind about an answered item is an `answer_correction`
line that carries the item's answers and, for a card, its grade and the word's memory as they
are after the change. Logs written before an item's answer and self-grade arrived in one
request also hold `first_answer` lines: they are skipped like any unknown kind, so an item
that had only its first answer is still unanswered and is asked again whole. Blocks started
while a block had a time budget have no `expected_return_seconds` in their `block_start`:
`expected_return_of` takes it from the reading time they logged. Their budget fields, and
the budget settings of that time, are read by nothing; nor are the settings of the time a
block had a cap on showings and on extra items, or the "cap" reasons its end logged. Items
shown before cards had formats have no `format` in their `item_shown`: `format_of` reads a
card of that time as first-meeting format, which they all were.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from leveler.lanes.memory import CardMemory
from leveler.lanes.settings import FALLBACK_EXPECTED_RETURN_SECONDS
from leveler.scheduling.fsrs7 import Grade

KIND_ASSIGNMENT = "assignment"
KIND_ASSIGNMENT_SKIPPED = "assignment_skipped"
KIND_BLOCK_START = "block_start"
KIND_ITEM_SHOWN = "item_shown"
KIND_CARD_ANSWER = "card_answer"
KIND_PROBE_ANSWER = "probe_answer"
KIND_EXTRA_ANSWER = "extra_answer"
KIND_ANSWER_CORRECTION = "answer_correction"
KIND_READING_REVIEW = "reading_review"
KIND_OUT_OF_TEXT_WORD_SEEN = "out_of_text_word_seen"
KIND_CARD_SET_ASIDE = "card_set_aside"
KIND_BLOCK_END = "block_end"

ITEM_CARD = "card"
ITEM_PROBE = "probe"
# A gap filler: a word that is not tracked, shown like a probe while a card waits and no probe
# is due.
ITEM_EXTRA = "extra"

# How an item is put on screen, fixed when it is shown.
# A card of a word that has no memory state yet: know / familiar / new, then the meaning and
# a self-grade.
FORMAT_FIRST_MEETING = "first_meeting"
# Every later card of the word: the word, "Show answer", then the meaning and knew it or not.
FORMAT_RECALL = "recall"
# A probe or an extra item: know / familiar / new, and for some the meaning and a self-grade.
FORMAT_QUICK_CHECK = "quick_check"

# How a block was started, logged as `trigger` in its `block_start`: by the last page turn of a
# section (the section's block), or by the reader from the menu in the middle of a section.
TRIGGER_SECTION_END = "section_end"
TRIGGER_MENU = "menu"


@dataclass
class TrackedWord:
    """A word of the experiment: what was drawn for it and where it stands now."""

    word: str
    part_of_speech: str | None
    gloss: str
    lane: str
    pool: str
    book: str
    chapter: int  # the section (the rewritten book's chapter index) it was assigned for
    timing: str | None
    assigned_at: datetime
    probe_due: datetime
    probe_verified: bool
    probe_done: bool = False
    memory: CardMemory | None = None  # None until the word's first card is answered
    seen_in_text: bool = False  # an out-of-text word that turned up in a read section


@dataclass(frozen=True)
class ExtraItem:
    """The word of an extra item, as its showing logged it."""

    word: str
    part_of_speech: str | None
    gloss: str
    verified: bool  # the meaning is shown and a self-grade asked, as for a verified probe
    verified_probability: float  # the chance the draw of `verified` had of coming out so
    pool_size: int  # the words it was drawn from, uniformly


@dataclass
class Showing:
    """One time an item was put on screen."""

    id: str
    block: str
    word: str
    item: str  # ITEM_CARD, ITEM_PROBE or ITEM_EXTRA
    shown_at: datetime
    format: str  # FORMAT_FIRST_MEETING, FORMAT_RECALL or FORMAT_QUICK_CHECK
    done: bool = False
    # After any corrections. Recall format: `recalled` (memory.RECALL_ANSWERS) and no other.
    # The other formats: `answer` (know, familiar or new) and, when the meaning was shown,
    # `self_grade`.
    answer: str | None = None
    self_grade: str | None = None
    recalled: str | None = None
    grade: Grade | None = None  # a finished card's scheduler grade, after any corrections
    # A finished card's answer event: the review's time, the memory before it and the fuzz
    # draw, from which a correction computes the review again.
    card_answer: dict | None = None
    corrections: set[str] = field(default_factory=set)  # the corrections already taken
    # A finished extra item's observation in the learner's log (None: none was written).
    observation: str | None = None
    seconds_on_screen: float = 0.0  # a finished item's screens, as the page timed them


@dataclass
class Block:
    """One word block: the items shown between two reading sections, or, started from the
    reader's menu, in the middle of one. A block from the menu is not its section's block: the
    block at the section's end still comes."""

    id: str
    book: str
    # The section just read; for a block from the menu, the section being read.
    chapter: int
    started: datetime
    # The expected time from a decision of this block to the next block: the expected reading
    # time of the next section (from the menu: of the rest of the section being read), fixed
    # when the block starts.
    expected_return_seconds: float
    seed: int
    trigger: str  # TRIGGER_SECTION_END or TRIGGER_MENU
    showings: list[Showing] = field(default_factory=list)
    ended: bool = False
    # word -> the expected seconds from a decision of this block to the reader's next meeting
    # with the word, for the words whose readings are reviews and that occur in the next
    # section; fixed when the block starts.
    reading_review_returns: dict[str, float] = field(default_factory=dict)
    # The words whose card was set aside in this block (a `card_set_aside` line was written).
    set_aside: set[str] = field(default_factory=set)

    @property
    def last_section_read(self) -> int:
        """The last section read to its end when the block started: the section just read, or
        the one before the section being read (-1 when that is the first)."""
        return self.chapter if self.trigger == TRIGGER_SECTION_END else self.chapter - 1

    def return_seconds(self, word: str) -> float:
        """The expected seconds until the word's next opportunity for a review: its first
        occurrence in the next section when its readings are reviews, else the next block."""
        return self.reading_review_returns.get(word, self.expected_return_seconds)

    def seconds_spent(self) -> float:
        """The time the block's finished items were on screen. Time away from the block (the
        reader left with Later, or the page was closed) is not counted."""
        return sum(showing.seconds_on_screen for showing in self.showings)

    def finished_cards(self, word: str) -> list[Showing]:
        return [s for s in self.showings if s.word == word and s.item == ITEM_CARD and s.done]

    def card_failures(self, word: str) -> int:
        """How many times the word's card was failed in this block: its finished showings
        whose grade, after any corrections, is Again."""
        return sum(showing.grade == Grade.AGAIN for showing in self.finished_cards(word))

    def pending(self) -> Showing | None:
        """The showing still on screen, if the last one was never finished."""
        last = self.showings[-1] if self.showings else None
        return last if last is not None and not last.done else None


class LaneState:
    """Tracked words, their scheduler memories and probes, the blocks and what was processed."""

    def __init__(self) -> None:
        self.words: dict[str, TrackedWord] = {}
        self.assigned_sections: set[tuple[str, int]] = set()
        self.blocks: dict[str, Block] = {}
        self.block_of_section: dict[tuple[str, int], str] = {}
        self.showings: dict[str, Showing] = {}
        self.extra_items: dict[str, ExtraItem] = {}  # by the id of the showing
        self.reading_reviews: set[str] = set()  # ids of the reading reviews already logged

    @property
    def extra_words(self) -> set[str]:
        """The words that were extra items: never drawn again, never assigned to a lane."""
        return {extra.word for extra in self.extra_items.values()}

    @classmethod
    def from_log(cls, path: Path) -> LaneState:
        state = cls()
        for event in read_events(path):
            state.apply(event)
        return state

    def apply(self, event: dict) -> None:
        """Take one log event into the state. Unknown kinds are ignored, so a newer log can
        still be read."""
        handler = getattr(self, f"_apply_{event['kind']}", None)
        if handler is not None:
            handler(event)

    def _apply_assignment(self, event: dict) -> None:
        self.assigned_sections.add((event["book"], event["chapter"]))
        for word in event["words"]:
            self.words[word["word"]] = TrackedWord(
                word["word"],
                word["part_of_speech"],
                word["gloss"],
                word["lane"],
                word["pool"],
                event["book"],
                event["chapter"],
                word["timing"],
                datetime.fromisoformat(event["time"]),
                datetime.fromisoformat(word["probe_due"]),
                word["probe_verified"],
            )

    def _apply_block_start(self, event: dict) -> None:
        block = Block(
            event["block"],
            event["book"],
            event["chapter"],
            datetime.fromisoformat(event["time"]),
            expected_return_of(event),
            int(event["seed"]),
            event["trigger"],
        )
        for entry in event.get("reading_review_returns", ()):
            block.reading_review_returns[entry["word"]] = entry["seconds"]
        self.blocks[block.id] = block
        if block.trigger == TRIGGER_SECTION_END:
            self.block_of_section[block.book, block.chapter] = block.id

    def _apply_block_end(self, event: dict) -> None:
        self.blocks[event["block"]].ended = True

    def _apply_item_shown(self, event: dict) -> None:
        showing = Showing(
            event["showing"],
            event["block"],
            event["word"],
            event["item"],
            datetime.fromisoformat(event["time"]),
            format_of(event),
        )
        self.showings[showing.id] = showing
        self.blocks[showing.block].showings.append(showing)
        if showing.item == ITEM_EXTRA:
            extra = event["extra"]
            self.extra_items[showing.id] = ExtraItem(
                showing.word,
                extra["part_of_speech"],
                extra["gloss"],
                extra["verified"],
                extra["verified_probability"],
                extra["pool_size"],
            )

    def _apply_card_answer(self, event: dict) -> None:
        showing = self.showings[event["showing"]]
        showing.done = True
        showing.answer, showing.self_grade = event["answer"], event["self_grade"]
        showing.recalled = event.get("recalled")
        showing.grade = Grade[event["grade"]]
        showing.card_answer = event
        showing.seconds_on_screen = seconds_on_screen(event)
        self.words[event["word"]].memory = CardMemory.from_dict(event["memory_after"])

    def _apply_probe_answer(self, event: dict) -> None:
        showing = self.showings[event["showing"]]
        showing.done = True
        showing.answer, showing.self_grade = event["answer"], event["self_grade"]
        showing.seconds_on_screen = seconds_on_screen(event)
        self.words[event["word"]].probe_done = True

    def _apply_extra_answer(self, event: dict) -> None:
        showing = self.showings[event["showing"]]
        showing.done = True
        showing.answer, showing.self_grade = event["answer"], event["self_grade"]
        showing.seconds_on_screen = seconds_on_screen(event)
        showing.observation = event["observation"]

    def _apply_answer_correction(self, event: dict) -> None:
        """A finished item's answers as corrected. A card also takes the grade and the memory
        its review gives with the corrected answers; a probe changes nothing else."""
        showing = self.showings[event["showing"]]
        showing.corrections.add(event["correction"])
        showing.answer, showing.self_grade = event["answer"], event["self_grade"]
        showing.recalled = event.get("recalled")
        if event["item"] == ITEM_CARD:
            showing.grade = Grade[event["grade"]]
            self.words[event["word"]].memory = CardMemory.from_dict(event["memory_after"])

    def _apply_card_set_aside(self, event: dict) -> None:
        self.blocks[event["block"]].set_aside.add(event["word"])

    def _apply_reading_review(self, event: dict) -> None:
        self.reading_reviews.add(event["review"])
        if event["applied"]:
            self.words[event["word"]].memory = CardMemory.from_dict(event["memory_after"])

    def _apply_out_of_text_word_seen(self, event: dict) -> None:
        self.words[event["word"]].seen_in_text = True


def expected_return_of(block_start: dict) -> float:
    """A block's expected seconds until the next block, as its start logged them. A block
    started under the time budget logged none: it takes the reading time of the section just
    read, or the fallback when no page time was logged."""
    logged = block_start.get("expected_return_seconds")
    if logged is not None:
        return logged
    return block_start.get("reading_seconds") or FALLBACK_EXPECTED_RETURN_SECONDS


def format_of(item_shown: dict) -> str:
    """The format of a showing, as its `item_shown` line logged it. Lines written before
    cards had formats name none: every card was then shown in first-meeting format."""
    logged = item_shown.get("format")
    if logged is not None:
        return logged
    return FORMAT_FIRST_MEETING if item_shown["item"] == ITEM_CARD else FORMAT_QUICK_CHECK


def seconds_on_screen(answer_event: dict) -> float:
    """The summed durations of an answered item's screens."""
    return sum(screen["duration_ms"] for screen in answer_event["screens"]) / 1000.0


def read_events(path: Path) -> list[dict]:
    """Every event of the log, in file order (none if there is no log yet)."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def append_event(path: Path, event: dict) -> None:
    """Append one event line to the log (created if missing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event, ensure_ascii=False) + "\n")
