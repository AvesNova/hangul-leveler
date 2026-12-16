"""The experiment's log and the server-side state folded from it.

The log is append-only JSONL, one event per line: `{"id", "kind", "time", ...}` with the time
in UTC. `LaneState.apply` is the only way state changes, live and after a restart alike, so
the state is always exactly what the log says: `LaneState.from_log(path)` rebuilds it.

Lines are never rewritten. A change of mind about an answered item is an `answer_correction`
line that carries the item's answers and, for a card, its grade and the word's memory as they
are after the change. Logs written before an item's answer and self-grade arrived in one
request also hold `first_answer` lines: they are skipped like any unknown kind, so an item
that had only its first answer is still unanswered and is asked again whole.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from leveler.lanes.memory import CardMemory
from leveler.scheduling.fsrs7 import Grade

KIND_ASSIGNMENT = "assignment"
KIND_ASSIGNMENT_SKIPPED = "assignment_skipped"
KIND_BLOCK_START = "block_start"
KIND_ITEM_SHOWN = "item_shown"
KIND_CARD_ANSWER = "card_answer"
KIND_PROBE_ANSWER = "probe_answer"
KIND_ANSWER_CORRECTION = "answer_correction"
KIND_READING_REVIEW = "reading_review"
KIND_OUT_OF_TEXT_WORD_SEEN = "out_of_text_word_seen"
KIND_BLOCK_END = "block_end"

ITEM_CARD = "card"
ITEM_PROBE = "probe"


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


@dataclass
class Showing:
    """One time an item was put on screen."""

    id: str
    block: str
    word: str
    item: str  # ITEM_CARD or ITEM_PROBE
    shown_at: datetime
    done: bool = False
    answer: str | None = None  # know, familiar or new, after any corrections
    self_grade: str | None = None  # after any corrections; None when no meaning was shown
    grade: Grade | None = None  # a finished card's scheduler grade, after any corrections
    # A finished card's answer event: the review's time, the memory before it and the fuzz
    # draw, from which a correction computes the review again.
    card_answer: dict | None = None
    corrections: set[str] = field(default_factory=set)  # the corrections already taken
    seconds_on_screen: float = 0.0  # a finished item's screens, as the page timed them


@dataclass
class Block:
    """One word block: the items shown between two reading sections."""

    id: str
    book: str
    chapter: int  # the section just read
    started: datetime
    budget_seconds: float
    seed: int
    showings: list[Showing] = field(default_factory=list)
    ended: bool = False

    def seconds_spent(self) -> float:
        """The time the block's finished items were on screen. Time away from the block (the
        reader left with Later, or the page was closed) is not counted."""
        return sum(showing.seconds_on_screen for showing in self.showings)

    def finished_cards(self, word: str) -> list[Showing]:
        return [s for s in self.showings if s.word == word and s.item == ITEM_CARD and s.done]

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
        self.reading_reviews: set[str] = set()  # ids of the reading reviews already logged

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
            event["budget_seconds"],
            int(event["seed"]),
        )
        self.blocks[block.id] = block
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
        )
        self.showings[showing.id] = showing
        self.blocks[showing.block].showings.append(showing)

    def _apply_card_answer(self, event: dict) -> None:
        showing = self.showings[event["showing"]]
        showing.done = True
        showing.answer, showing.self_grade = event["answer"], event["self_grade"]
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

    def _apply_answer_correction(self, event: dict) -> None:
        """A finished item's answers as corrected. A card also takes the grade and the memory
        its review gives with the corrected answers; a probe changes nothing else."""
        showing = self.showings[event["showing"]]
        showing.corrections.add(event["correction"])
        showing.answer, showing.self_grade = event["answer"], event["self_grade"]
        if event["item"] == ITEM_CARD:
            showing.grade = Grade[event["grade"]]
            self.words[event["word"]].memory = CardMemory.from_dict(event["memory_after"])

    def _apply_reading_review(self, event: dict) -> None:
        self.reading_reviews.add(event["review"])
        if event["applied"]:
            self.words[event["word"]].memory = CardMemory.from_dict(event["memory_after"])

    def _apply_out_of_text_word_seen(self, event: dict) -> None:
        self.words[event["word"]].seen_in_text = True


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
