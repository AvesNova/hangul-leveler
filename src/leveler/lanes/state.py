"""The experiment's log and the server-side state folded from it.

The log is append-only JSONL, one event per line: `{"id", "kind", "time", ...}` with the time
in UTC. `LaneState.apply` is the only way state changes, live and after a restart alike, so
the state is always exactly what the log says: `LaneState.from_log(path)` rebuilds it.

Lines are never rewritten. A change of mind about an answered item is an `answer_correction`
line that carries the item's taps and, for a card, its grade and the word's memory as they
are after the change. A card whose word, meaning or reviews turn out to be wrong is put right
by a `card_repair` line, which says everything the change does: the distinct word the card
stands for from then on (`word_after`; the word it had is `word`), its dictionary meaning
(`gloss`), its memory computed again without the reviews that were not of that word
(`memory_after`; None when none is left, and the card starts again as a new one), whether the
card is closed (`closed`: never shown again, its readings no reviews), and, as a record, the ids
of the lines whose reviews were left out, each with the reason (`reviews_left_out`). Those lines
stay in the log as they are. Lines are read in the current shape only: a log in an older shape is
converted once. A line of a kind this module does not know is an error. One kind is a
record that changes no state (`RECORD_ONLY_KINDS`): a request for the cards due now that had
nothing to show. An item flag (`item_flag`: a note for the developers) carries nothing for
scheduling, cards or evidence; the state only keeps its key so that a resent flag is taken
once. A section whose words were not assigned (`assignment_skipped`) changes one thing: a
section that was not written yet, or whose text had no per-word record yet, is awaited
(`LaneState.sections_awaited`), so that its words are assigned once it is ready.

Every line about an item (`item_shown`, the three answer kinds, `answer_correction`) names its
`answer_scale`. An item of today is on the four buttons (`observations.FOUR_BUTTON_SCALE`):
its `item_shown` says whether it has a reveal (`with_reveal`) and, for a card, whether the
showing is also the word's probe (`probe`); its answer holds the first tap (`answer`) and,
with a reveal, the second (`self_grade`), under the names the learner's observation log uses.
A line on a retired scale (`RETIRED_ANSWER_SCALES`) is of an item in a format that is no
longer shown. It keeps what was pressed then, under the keys of its time (`format`, `answer`,
`self_grade`, `recalled`), and none of that is read or mapped onto the four buttons: the state
takes from it only that the item was shown and finished, a card's grade and memory, and the
screen times. Fields that only older lines hold besides (a word's `probe_verified`, a block's
time budget, the caps on showings and extra items, "cap" reasons) are read by nothing.

Items are decided one ahead (`lanes/block.py`): an `item_shown` line is written when its item
is decided and sent to the page, at the server's time of that decision, which is the answer to
the item two before it (or the block's start, for its first two items); the page puts it on
screen at the tap that answers the item before it. So a block's last `item_shown` can be of an
item that never reached the screen: the reader left the block, or another one started, while
it was held. Its `block_end` says how many of the block's items were put on screen
(`showings`, counted in log order: the items the server knows were on screen); the state
drops the rest from the block (`Showing.withdrawn`) and nothing reads them as shown; a
withdrawn extra item's word is no extra word, so it can be drawn or assigned later. In a
block of before 2026-12-26 every item was on screen and `showings` counts them all.

The `item_shown` line of a card holds what its back showed as the word's meaning and where
that came from (`card_back`, written by `app/card_back.py`; None for an item that is no card).
The key was added on 2026-12-25 and no line was rewritten: a card's line without it is of a
card that showed the gloss of the word's assignment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from leveler.lanes.memory import CardMemory
from leveler.learner.observations import FOUR_BUTTON_SCALE, THREE_BUTTON_SCALE
from leveler.learner.screen_times import visible_ms
from leveler.scheduling.fsrs7 import Grade

KIND_ASSIGNMENT = "assignment"
KIND_ASSIGNMENT_SKIPPED = "assignment_skipped"
KIND_BLOCK_START = "block_start"
KIND_ITEM_SHOWN = "item_shown"
KIND_CARD_ANSWER = "card_answer"
KIND_PROBE_ANSWER = "probe_answer"
KIND_EXTRA_ANSWER = "extra_answer"
KIND_ANSWER_CORRECTION = "answer_correction"
KIND_CARD_REPAIR = "card_repair"
KIND_READING_REVIEW = "reading_review"
KIND_OUT_OF_TEXT_WORD_SEEN = "out_of_text_word_seen"
KIND_CARD_SET_ASIDE = "card_set_aside"
KIND_BLOCK_END = "block_end"
# The reader asked for the cards due now (from the menu) and there was nothing to show: a
# record, no block.
KIND_STUDY_NOW_NOTHING_DUE = "study_now_nothing_due"
# The reader flagged an item as odd, or took the flag back, with an optional note: a note for
# the developers that never reaches scheduling, card state or the learner's evidence. The state
# keeps only the keys of the flags taken (`LaneState.flag_keys`), to take a resent one once.
KIND_ITEM_FLAG = "item_flag"
# Kinds written as a record only: they change no state.
RECORD_ONLY_KINDS = frozenset({KIND_STUDY_NOW_NOTHING_DUE})
# Why a section's assignment was skipped: the reader reached the end of the written text
SKIPPED_NOT_WRITTEN_YET = "section_not_written_yet"
# ... or the section is written but its text has no per-word record yet (`books/word_record.py`):
# which word a position is, is not settled, so the section offers no card words
SKIPPED_NO_WORD_RECORD = "section_has_no_word_record"
SKIPPED_NOT_READY = frozenset({SKIPPED_NOT_WRITTEN_YET, SKIPPED_NO_WORD_RECORD})

ITEM_CARD = "card"
ITEM_PROBE = "probe"
# A gap filler: a word that is not tracked, shown while a card waits and no probe is due.
ITEM_EXTRA = "extra"

# The scales of the items of formats that are no longer shown: know / familiar / new (a first
# card, a probe, an extra item) and the two answers of a card in the old recall format.
RECALL_SCALE = "knew_did_not_know"
RETIRED_ANSWER_SCALES = (THREE_BUTTON_SCALE, RECALL_SCALE)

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
    first_card: str | None  # `FIRST_CARD_LEAD`, `FIRST_CARD_AFTER` or None (lanes without)
    lead_sections: int | None  # sections before `chapter` its first card may start
    assigned_at: datetime
    probe_due: datetime
    probe_done: bool = False
    # None until the word's first card is answered, and after a `card_repair` that left no review.
    memory: CardMemory | None = None
    card_answered: bool = False  # a card of the word was finished, whatever a repair did since
    seen_in_text: bool = False  # an out-of-text word that turned up in a read section
    card_closed: bool = False  # by a `card_repair`: the card is never shown again
    # The time of the word's latest `card_repair`. An answer given before it cannot be
    # corrected: the memory its line holds is one the repair replaced.
    repaired_at: datetime | None = None


@dataclass(frozen=True)
class ExtraItem:
    """The word of an extra item, as its showing logged it."""

    word: str
    part_of_speech: str | None
    gloss: str
    # The chance the draw of whether it has a reveal had of coming out as it did.
    with_reveal_probability: float
    pool_size: int  # the words it was drawn from, uniformly


@dataclass
class Showing:
    """One item decided and sent to the page (`shown_at`: when it was decided, from
    2026-12-26 one item before it is on screen). One sent ahead and never put on screen is
    `withdrawn` when its block ends, and is then no showing of its block."""

    id: str
    block: str
    word: str
    item: str  # ITEM_CARD, ITEM_PROBE or ITEM_EXTRA
    shown_at: datetime
    answer_scale: str  # FOUR_BUTTON_SCALE, or a retired scale (nothing below it is read then)
    # Whether the item has a reveal: the meaning and a second tap. Decided before the answer.
    with_reveal: bool = False
    # A card shown while its word's probe was due: its answer is also the word's probe.
    probe: bool = False
    done: bool = False
    # The two taps after any corrections: the first of unknown / familiar / guess / known,
    # the second (None without a reveal) of unknown / known.
    answer: str | None = None
    self_grade: str | None = None
    grade: Grade | None = None  # a finished card's scheduler grade, after any corrections
    # A finished card's answer event: the review's time, the memory before it and the fuzz
    # draw, from which a correction computes the review again.
    card_answer: dict | None = None
    corrections: set[str] = field(default_factory=set)  # the corrections already taken
    # A finished extra item's observation in the learner's log (None: none was written).
    observation: str | None = None
    # A card's back as its line logged it (`app/card_back.py`: the meaning shown and its
    # source); None for an item that is no card, and for a card shown before backs were logged.
    card_back: dict | None = None
    # a finished item's screens with the page visible, as the page timed them
    seconds_on_screen: float = 0.0
    # Sent to the page ahead and never put on screen: the block ended first (its `block_end`
    # counts the items that were). Not one of the block's showings.
    withdrawn: bool = False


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
    # Where the reading after the block starts in its section (`first_section_ahead`): its
    # first eojeol, or, from the menu, the first eojeol of the page that was on show.
    first_eojeol_ahead: int = 0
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

    @property
    def first_section_ahead(self) -> int:
        """The section the reader reads after the block: the next one, or, from the menu, the
        rest of the one being read (from `first_eojeol_ahead` on)."""
        return self.last_section_read + 1

    def return_seconds(self, word: str) -> float:
        """The expected seconds until the word's next opportunity for a review: its first
        occurrence in the next section when its readings are reviews, else the next block."""
        return self.reading_review_returns.get(word, self.expected_return_seconds)

    def seconds_spent(self) -> float:
        """The time the block's finished items were on screen. Time away from the block (the
        reader left with Later, the page was closed, or it was hidden with an item on show) is
        not counted."""
        return sum(showing.seconds_on_screen for showing in self.showings)

    def finished_cards(self, word: str) -> list[Showing]:
        return [s for s in self.showings if s.word == word and s.item == ITEM_CARD and s.done]

    def card_failures(self, word: str) -> int:
        """How many times the word's card was failed in this block: its finished showings
        whose grade, after any corrections, is Again."""
        return sum(showing.grade == Grade.AGAIN for showing in self.finished_cards(word))

    def on_show(self) -> Showing | None:
        """The item on screen: the first one not finished (None when every item is). The
        items after it were decided ahead and are held by the page."""
        return next((showing for showing in self.showings if not showing.done), None)

    def ahead(self) -> Showing | None:
        """The item decided after the one on show and held by the page, if there is one."""
        unfinished = [showing for showing in self.showings if not showing.done]
        return unfinished[1] if len(unfinished) > 1 else None


class LaneState:
    """Tracked words, their scheduler memories and probes, the blocks and what was processed."""

    def __init__(self) -> None:
        self.words: dict[str, TrackedWord] = {}
        self.assigned_sections: set[tuple[str, int]] = set()
        # The sections that were not written yet, or had no per-word record yet, when their
        # words were to be assigned, and for which no assignment has been tried since.
        self.sections_awaited: set[tuple[str, int]] = set()
        self.blocks: dict[str, Block] = {}
        self.block_of_section: dict[tuple[str, int], str] = {}
        self.showings: dict[str, Showing] = {}
        self.extra_items: dict[str, ExtraItem] = {}  # by the id of the showing
        # The words that were extra items: never drawn again, never assigned to a lane.
        self.extra_words: set[str] = set()
        # The meetings whose review is logged (`ReadingReview.meetings`: page view, occurrence).
        self.meetings_reviewed: set[tuple[str, str]] = set()
        self.flag_keys: set[str] = set()  # the item flags already logged (nothing else reads them)

    @classmethod
    def from_log(cls, path: Path) -> LaneState:
        state = cls()
        for event in read_events(path):
            state.apply(event)
        return state

    def apply(self, event: dict) -> None:
        """Take one log event into the state. A kind that is neither handled nor a record-only
        kind raises: the log is never read past a line this code does not understand."""
        kind = event["kind"]
        if kind in RECORD_ONLY_KINDS:
            return
        handler = getattr(self, f"_apply_{kind}", None)
        if handler is None:
            raise ValueError(f"word lanes log: unknown kind {kind!r} (line id {event.get('id')})")
        handler(event)

    def _apply_assignment_skipped(self, event: dict) -> None:
        section = (event["book"], event["chapter"])
        if event["reason"] in SKIPPED_NOT_READY:
            self.sections_awaited.add(section)
        else:
            self.sections_awaited.discard(section)

    def _apply_assignment(self, event: dict) -> None:
        self.assigned_sections.add((event["book"], event["chapter"]))
        self.sections_awaited.discard((event["book"], event["chapter"]))
        for word in event["words"]:
            self.words[word["word"]] = TrackedWord(
                word["word"],
                word["part_of_speech"],
                word["gloss"],
                word["lane"],
                word["pool"],
                event["book"],
                event["chapter"],
                word["first_card"],
                word["lead_sections"],
                datetime.fromisoformat(event["time"]),
                datetime.fromisoformat(word["probe_due"]),
            )

    def _apply_block_start(self, event: dict) -> None:
        block = Block(
            event["block"],
            event["book"],
            event["chapter"],
            datetime.fromisoformat(event["time"]),
            event["expected_return_seconds"],
            int(event["seed"]),
            event["trigger"],
            event["position_eojeol"] if event["trigger"] == TRIGGER_MENU else 0,
        )
        for entry in event["reading_review_returns"]:
            block.reading_review_returns[entry["word"]] = entry["seconds"]
        self.blocks[block.id] = block
        if block.trigger == TRIGGER_SECTION_END:
            self.block_of_section[block.book, block.chapter] = block.id

    def _apply_block_end(self, event: dict) -> None:
        """The block is over; the items after the `showings` that were put on screen were
        never on it (module docstring)."""
        block = self.blocks[event["block"]]
        block.ended = True
        on_screen = event["showings"]
        withdrawn = block.showings[on_screen:]
        if on_screen > len(block.showings) or any(showing.done for showing in withdrawn):
            raise ValueError(
                f"word lanes log: block_end of {block.id} counts {on_screen} items on screen "
                f"of {len(block.showings)} (line id {event.get('id')})"
            )
        del block.showings[on_screen:]
        for showing in withdrawn:
            showing.withdrawn = True
            if showing.item == ITEM_EXTRA:  # never shown: its word can be drawn or assigned
                self.extra_items.pop(showing.id, None)
                if not any(
                    other.item == ITEM_EXTRA and other.word == showing.word and not other.withdrawn
                    for other in self.showings.values()
                ):
                    self.extra_words.discard(showing.word)

    def _apply_item_shown(self, event: dict) -> None:
        showing = Showing(
            event["showing"],
            event["block"],
            event["word"],
            event["item"],
            datetime.fromisoformat(event["time"]),
            answer_scale(event),
        )
        self.showings[showing.id] = showing
        self.blocks[showing.block].showings.append(showing)
        if showing.item == ITEM_EXTRA:
            self.extra_words.add(showing.word)
        if showing.answer_scale != FOUR_BUTTON_SCALE:
            return
        showing.with_reveal, showing.probe = event["with_reveal"], event["probe"]
        showing.card_back = event.get("card_back")  # absent before 2026-12-25 (module docstring)
        if showing.item == ITEM_EXTRA:
            extra = event["extra"]
            self.extra_items[showing.id] = ExtraItem(
                showing.word,
                extra["part_of_speech"],
                extra["gloss"],
                extra["with_reveal_probability"],
                extra["pool_size"],
            )

    def _finish(self, event: dict) -> Showing:
        """The showing an answer line finishes, with its taps and screen times taken."""
        showing = self.showings[event["showing"]]
        showing.done = True
        showing.seconds_on_screen = seconds_on_screen(event)
        self._take_taps(showing, event)
        return showing

    def _take_taps(self, showing: Showing, event: dict) -> None:
        """The taps an answer or correction line holds, when it is on the four buttons."""
        if answer_scale(event) == FOUR_BUTTON_SCALE:
            showing.answer, showing.self_grade = event["answer"], event["self_grade"]

    def _apply_card_answer(self, event: dict) -> None:
        showing = self._finish(event)
        showing.grade = Grade[event["grade"]]
        showing.card_answer = event
        word = self.words[event["word"]]
        word.card_answered = True
        word.memory = CardMemory.from_dict(event["memory_after"])
        if showing.probe:
            word.probe_done = True

    def _apply_probe_answer(self, event: dict) -> None:
        self._finish(event)
        self.words[event["word"]].probe_done = True

    def _apply_extra_answer(self, event: dict) -> None:
        showing = self._finish(event)
        showing.observation = event["observation"]

    def _apply_answer_correction(self, event: dict) -> None:
        """A finished item's taps as corrected. A card also takes the grade and the memory
        its review gives with the corrected taps; a probe changes nothing else."""
        showing = self.showings[event["showing"]]
        showing.corrections.add(event["correction"])
        self._take_taps(showing, event)
        if event["item"] == ITEM_CARD:
            showing.grade = Grade[event["grade"]]
            self.words[event["word"]].memory = CardMemory.from_dict(event["memory_after"])

    def _apply_card_repair(self, event: dict) -> None:
        """A card put right (module docstring). Raises ValueError when an item of the word is
        waiting for its answer, whose line would undo the repair, or when the card is given a
        word that is tracked already."""
        old, new = event["word"], event["word_after"]
        line = f"(line id {event.get('id')})"
        if any(
            showing.word == old and not showing.done
            for block in self.blocks.values()
            if not block.ended
            for showing in block.showings
        ):
            raise ValueError(f"word lanes log: card_repair of {old}, which is on show {line}")
        if new != old and (new in self.words or new in self.extra_words):
            raise ValueError(f"word lanes log: card_repair gives {old} the used word {new} {line}")
        word = self.words[old]
        word.word, word.gloss, word.card_closed = new, event["gloss"], event["closed"]
        after = event["memory_after"]
        word.memory = CardMemory.from_dict(after) if after else None
        word.repaired_at = datetime.fromisoformat(event["time"])
        if new != old:  # in its place: the words keep the order they were tracked in
            self.words = {tracked.word: tracked for tracked in self.words.values()}
            for showing in self.showings.values():
                if showing.word == old:
                    showing.word = new
            for block in self.blocks.values():
                if old in block.set_aside:
                    block.set_aside = block.set_aside - {old} | {new}
                if old in block.reading_review_returns:
                    block.reading_review_returns[new] = block.reading_review_returns.pop(old)

    def _apply_item_flag(self, event: dict) -> None:
        self.flag_keys.add(event["flag"])

    def _apply_card_set_aside(self, event: dict) -> None:
        self.blocks[event["block"]].set_aside.add(event["word"])

    def _apply_reading_review(self, event: dict) -> None:
        self.meetings_reviewed.add((event["page_view"], event["occurrence"]))
        if event["applied"]:
            self.words[event["word"]].memory = CardMemory.from_dict(event["memory_after"])

    def _apply_out_of_text_word_seen(self, event: dict) -> None:
        self.words[event["word"]].seen_in_text = True


def answer_scale(event: dict) -> str:
    """The scale of a line about an item. Raises ValueError for one this module does not know."""
    scale = event["answer_scale"]
    if scale != FOUR_BUTTON_SCALE and scale not in RETIRED_ANSWER_SCALES:
        raise ValueError(
            f"word lanes log: unknown answer scale {scale!r} (line id {event.get('id')})"
        )
    return scale


def seconds_on_screen(answer_event: dict) -> float:
    """The time an answered item's screens were on show with the page visible, summed. A line
    from before the hidden time was logged counts its whole durations
    (`screen_times.visible_ms`)."""
    return (
        sum(
            visible_ms(screen["duration_ms"], screen.get("hidden_ms"))
            for screen in answer_event["screens"]
        )
        / 1000.0
    )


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
