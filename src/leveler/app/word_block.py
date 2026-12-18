"""The word block between reading sections: cards and probes of the five-lane experiment.

One `WordBlocks` per reading log (real reading, and the dev view with a log of its own). It
ties the experiment's pure parts (`leveler.lanes`) to the reader: when a section's last page
is turned and its comprehension quiz is done, `start` feeds the readings logged since the
last block to the scheduler (lane C), assigns words for the sections that have none yet, and
opens a block (which has no time limit: `leveler.lanes.block` ends it when no card should be
shown before the next reading, and fills the wait for a card with extra items: words that
are not tracked, shown like probes, whose answers are quiz evidence); `study_now` opens one
the reader asked for from the menu in the middle of a section (the same rule and items; the
next reading is the rest of the section, and the block at its end still comes); `answer`
records what the reader did on an item and returns the next one; `correct` takes a change of
mind about the item answered last. The page gets
each item in the shape of a vocabulary quiz's plan item (the word and its list of screens)
with a label, and runs it with the quiz's screen code. Every decision is made here and
written to the append-only log `word_lanes.jsonl` next to the reading log.

An item has one of three formats, different on screen on purpose (`ITEM_SCREENS`, `LABELS`):
  first meeting  a card of a word that has no memory state: know / familiar / new, then the
                 meaning and a self-grade. Good only for know and then match.
  recall         every later card of the word: the word and "Show answer", then the meaning
                 and "Didn't know" / "Knew it", graded Again and Good. One decision, and the
                 reader is asked to try to recall.
  quick check    a probe or an extra item: know / familiar / new, and for some the meaning
                 and a self-grade. A measurement: the first guess, no effort.
The page learns the format of an item and nothing else: not the lane, not the timing arm,
not the bucket, and not whether a quick check is a probe of a tracked word or an extra item.

Learner evidence (the observation log the learner model is fitted on):
  - a first-meeting card and an extra item are written as ordinary vocabulary-quiz answers;
  - a probe is never written (it is the experiment's yardstick);
  - a recall-format card is NOT written, for now. The learner model has no reading for
    "knew it after seeing the answer", and writing such an answer as know, familiar or new
    would invent a response the reader never gave. Its `card_answer` line in the lanes log
    holds everything a later conversion needs (the word, the recall answer, the grade, the
    screen times, the memory before and after), so the answers can be given to the model
    once it has an answer type for them.

Clocks: cards and blocks use the server's clock; reading reviews use the times the phone
logged for pages and taps. Both are written to the log.
"""

from __future__ import annotations

import json
import random
import secrets
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock, Thread
from uuid import uuid4

from leveler.app.reader import Reader, ReadingLog
from leveler.app.word_candidates import WordCandidates
from leveler.books.blocks import page_group_count
from leveler.books.rewritten import REWRITE_FILE, rewrite_source, section_quiz
from leveler.lanes import state as events
from leveler.lanes.assignment import SectionDraw, draw_section
from leveler.lanes.block import (
    LEFT_BY_DECISION,
    LEFT_LEECH,
    SHOWN_EXTRA,
    block_generator,
    cards_left,
    draw_next_item,
    is_leech,
    left_over,
    timing_fields,
)
from leveler.lanes.memory import (
    READING_GRADES,
    RECALL_ANSWERS,
    CardMemory,
    card_grade,
    fuzz_delta,
    recall_grade,
    review,
)
from leveler.lanes.reading_reviews import (
    ReadingReview,
    page_reading_reviews,
    section_eojeol_read,
    section_reading_seconds,
)
from leveler.lanes.settings import POOL_OUT_OF_TEXT, READING_REVIEW_LANE, LaneSettings
from leveler.lanes.state import (
    FORMAT_FIRST_MEETING,
    FORMAT_QUICK_CHECK,
    FORMAT_RECALL,
    ITEM_CARD,
    ITEM_EXTRA,
    TRIGGER_MENU,
    TRIGGER_SECTION_END,
    Block,
    ExtraItem,
    LaneState,
    Showing,
)
from leveler.learner.log_annotations import (
    CORRECTABLE_FIELDS,
    FIELD_ANSWER,
    FIELD_SELF_GRADE,
    CorrectionRecord,
)
from leveler.learner.observations import (
    KIND_VOCABULARY_ANSWER,
    PATH_SELF_TEST,
    PURPOSE_GENERAL,
    THREE_BUTTON_ANSWERS,
    THREE_BUTTON_SCALE,
    FollowUp,
    Observation,
    Record,
    Selection,
    self_grade_corrections,
    self_grades_for,
)
from leveler.learner.quiz_session import QuizBank
from leveler.learner.quiz_types import (
    SCREEN_ANSWER,
    SCREEN_RECALL_GRADE,
    SCREEN_REVEAL,
    SCREEN_SELF_GRADE,
    SCREEN_SHOW_ANSWER,
)
from leveler.learner.reading_events import read_reading_events
from leveler.learner.reading_evidence import PageView, page_views
from leveler.learner.screen_times import ScreenTimes, check_local_time
from leveler.scheduling.fsrs7 import Grade
from leveler.text.tags import KIND_CONTENT

LOG_FILE = "word_lanes.jsonl"
OBSERVATION_SOURCE = "word-block"
# The source and the selection design of an extra item's answer in the observation log.
EXTRA_OBSERVATION_SOURCE = "word-block-extra"
EXTRA_DESIGN = "word_block_extra_uniform"

# An item's screens, by the names `static/quiz_screens.js` runs them under. First meeting and
# quick check: the word alone with the three answers, then, when the meaning is shown, the
# meaning and the two self-grades. Recall: the word alone with "Show answer", then the
# meaning with the two recall answers.
SCREENS_WITH_MEANING = (SCREEN_ANSWER, SCREEN_REVEAL, SCREEN_SELF_GRADE)
SCREENS_WITHOUT_MEANING = (SCREEN_ANSWER,)
SCREENS_RECALL = (SCREEN_SHOW_ANSWER, SCREEN_RECALL_GRADE)

# The line the page shows above the word: what the item is for.
LABELS = {
    FORMAT_FIRST_MEETING: "New word",
    FORMAT_RECALL: "Card: try to recall it",
    FORMAT_QUICK_CHECK: "Quick check: your first guess",
}

# The recall answer as a field of a correction, beside the first answer and the self-grade.
FIELD_RECALLED = "recalled"

END_EMPTY = "nothing_left"
# Nothing can be shown, and at least one card that could have been shown before the reading
# was held back: by the comparison of recall now and at the return, by spacing or as a leech.
END_CARDS_HELD_BACK = "cards_left_for_after_the_reading"
END_LEFT = "left_by_reader"
END_REPLACED = "another_block_started"


class UnknownShowing(Exception):
    """No item was shown under this id."""


@dataclass(frozen=True)
class ShownItem:
    """An item as the page gets it: the opaque id of the showing, the label of its format,
    and the word and follow-up of a quiz plan item."""

    showing: str
    word: str
    label: str
    screens: tuple[str, ...]
    meaning: str | None  # what the item shows as the answer; None when it shows none

    def to_dict(self) -> dict:
        follow_up = {"screens": list(self.screens), "meaning": self.meaning}
        return {
            "showing": self.showing,
            "word": self.word,
            "label": self.label,
            "follow_up": follow_up,
        }


@dataclass(frozen=True)
class AnsweredItem:
    """The item answered just before the one on show, with its answers as they stand, for
    the page's Back button."""

    item: ShownItem
    answer: str | None
    self_grade: str | None
    recalled: str | None

    def to_dict(self) -> dict:
        responses = {
            "answer": self.answer,
            "self_grade": self.self_grade,
            "recalled": self.recalled,
        }
        return {"item": self.item.to_dict(), "responses": responses}


@dataclass(frozen=True)
class Step:
    """What the page gets after each request, and nothing else: the item to show next (None:
    the block is over and the reader goes on to the next section) and the one before it."""

    item: ShownItem | None = None
    previous: AnsweredItem | None = None

    @property
    def done(self) -> bool:
        return self.item is None

    def to_dict(self) -> dict:
        return {
            "done": self.done,
            "item": self.item.to_dict() if self.item else None,
            "previous": self.previous.to_dict() if self.previous else None,
        }


@dataclass(frozen=True)
class Correction:
    """Which change of mind this is: `key` is unique in the log (the showing and the number
    the page gave), `corrected_at` the phone's local time of the change."""

    key: str
    number: int
    corrected_at: str


class WordBlocks:
    """The word blocks of one reading log. `record_evidence` writes a card answer, or a
    correction of one, into the learner's observation log (None: the dev view, whose answers
    are no evidence)."""

    def __init__(
        self,
        reader: Reader,
        reading_log: ReadingLog,
        bank: Callable[[], QuizBank],
        record_evidence: Callable[[Record], None] | None,
        settings: LaneSettings | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        fuzz_draw: Callable[[], float] = random.random,
        new_seed: Callable[[], int] = lambda: secrets.randbits(64),
    ) -> None:
        self.reader = reader
        self.reading_log = reading_log
        self.log = reading_log.path.parent / LOG_FILE
        self.candidates = WordCandidates(reader, bank)
        self.record_evidence = record_evidence
        self.settings = settings or LaneSettings()
        self.now = now
        self.fuzz_draw = fuzz_draw
        self.new_seed = new_seed
        self.lock = RLock()
        self.loaded: LaneState | None = None

    @property
    def state(self) -> LaneState:
        """The state, rebuilt from the log the first time it is needed."""
        with self.lock:
            if self.loaded is None:
                self.loaded = LaneState.from_log(self.log)
            return self.loaded

    def write(self, kind: str, time: datetime, **fields) -> dict:
        """Append one event to the log and take it into the state."""
        event = {"id": uuid4().hex, "kind": kind, "time": time.isoformat(), **fields}
        events.append_event(self.log, event)
        self.state.apply(event)
        return event

    def warm_up(self) -> None:
        """In the background: analyse the book read last and its source, so that the first
        block does not wait for the list of words that occur in the book."""
        with self.reading_log.lock:
            last_views = list(self.reading_log.history.last_views.values())
        for view in sorted(last_views, key=lambda event: event.time)[-1:]:
            path = self.reader.books().get(view.book)
            if path is not None and rewrite_source(path) is not None:
                Thread(target=self.candidates.book_lemmas, args=(path,), daemon=True).start()

    # ---- the five things the page can do ---------------------------------------------------

    def start(self, book: str, chapter: int) -> Step:
        """The first item of the block after section `chapter` of `book` (or of what is left
        of it, after a reload); a done step when the section has no block (any more)."""
        path = self.experiment_book(book, chapter)
        if path is None:
            return Step()
        with self.lock:
            state = self.state
            now = self.now()
            existing = state.blocks.get(state.block_of_section.get((book, chapter), ""))
            if existing is not None:
                return self.current_step(existing, now)
            views = self.page_views()
            self.take_readings(views, now)
            self.assign_sections(path, chapter, now)
            seconds = section_reading_seconds(
                views, book, chapter, self.settings.longest_counted_page_seconds
            )
            expected = self.expected_return(path, chapter, seconds)
            returns = self.reading_review_returns(
                path,
                chapter + 1,
                0,
                expected["next_section_eojeol"],
                expected["expected_return_seconds"],
            )
            fields = {"reading_seconds": seconds, **expected}
            block = self.open_block(book, chapter, TRIGGER_SECTION_END, now, fields, returns)
            return self.next_step(block, now)

    def study_now(self, book: str, chapter: int, position: int) -> Step:
        """The first item of a block the reader started from the menu while reading the page
        of section `chapter` that begins at eojeol `position`: what is due now, by the same
        rule as a block at a section's end, with the rest of the section as the reading until
        the next block. It is not the section's block (the one at its end still comes), and it
        assigns no words (assignment goes with the end of a section). A done step when it
        would show nothing: no block is written then, only a `study_now_nothing_due` record.
        Raises ValueError for a position outside the section."""
        path = self.experiment_book(book, chapter)
        if path is None:
            return Step()
        with self.lock:
            now = self.now()
            views = self.page_views()
            self.take_readings(views, now)
            expected = self.expected_return_in_section(path, chapter, position, views)
            returns = self.reading_review_returns(
                path,
                chapter,
                position,
                expected["rest_of_section_eojeol"],
                expected["expected_return_seconds"],
            )
            trial = Block(
                "", book, chapter, now, expected["expected_return_seconds"], 0, TRIGGER_MENU
            )
            trial.reading_review_returns = {entry["word"]: entry["seconds"] for entry in returns}
            if draw_next_item(self.state, trial, now, self.settings).reason is None:
                self.write(
                    events.KIND_STUDY_NOW_NOTHING_DUE,
                    now,
                    book=book,
                    chapter=chapter,
                    position_eojeol=position,
                )
                return Step()
            block = self.open_block(book, chapter, TRIGGER_MENU, now, expected, returns)
            return self.next_step(block, now)

    def answer(
        self,
        showing_id: str,
        answer: str | None,
        self_grade: str | None,
        times: ScreenTimes,
        recalled: str | None = None,
    ) -> Step:
        """What the reader did on the item on show, and when each screen was shown and
        tapped. An item in recall format takes `recalled` ("knew" or "did_not_know") and
        nothing else; any other takes the first answer (know, familiar or new) and, when the
        meaning was shown, the self-grade. Returns the next item. An item is answered once: a
        second answer to it (the reply to the first was lost on the way) changes nothing and
        gets the same next item."""
        with self.lock:
            showing, block = self.showing(showing_id)
            now = self.now()
            if not showing.done and not block.ended:
                given = Answers(answer, self_grade, recalled)
                check_answer(self.shown_item(showing), given, times)
                if showing.item == ITEM_CARD:
                    self.finish_card(showing, block, given, times, now)
                elif showing.item == ITEM_EXTRA:
                    self.finish_extra(showing, block, answer, self_grade, times, now)
                else:
                    self.finish_probe(showing, answer, self_grade, times, now)
            return self.current_step(block, now)

    def correct(
        self, showing_id: str, field: str, new: str, number: int, corrected_at: str
    ) -> None:
        """The reader went back and changed one answer of a finished item to `new` (`field`:
        the recall answer of an item in recall format; the first answer or the self-grade of
        any other). `number` tells the corrections of one item apart, so one that is sent
        again is taken once; `corrected_at` is the phone's local time. A card is graded again
        and its review computed again (and it is set aside if that makes it a leech); a
        probe's logged outcome changes and nothing else. Raises ValueError for a change that
        cannot be made."""
        with self.lock:
            showing, block = self.showing(showing_id)
            correction = Correction(f"{showing.id}-correction-{number}", number, corrected_at)
            if correction.key in showing.corrections:
                return
            if not showing.done:
                raise ValueError("the item has not been answered yet")
            check_local_time(corrected_at)
            if field not in correctable_fields(showing.format):
                raise ValueError(f"cannot correct field {field!r}")
            answers = {
                FIELD_ANSWER: showing.answer,
                FIELD_SELF_GRADE: showing.self_grade,
                FIELD_RECALLED: showing.recalled,
            }
            old = answers[field]
            if new not in offered_values(field, showing.answer, showing.self_grade):
                raise ValueError(f"{field} cannot be changed from {old!r} to {new!r}")
            if new == old:
                return
            answers[field] = new
            tracked = self.state.words.get(showing.word)  # None for an extra item
            review_fields = {}
            if showing.item == ITEM_CARD:
                review_fields = self.review_again(showing, block, answers, field, old, correction)
            elif showing.item == ITEM_EXTRA:
                record = self.evidence_correction(
                    showing.observation,
                    EXTRA_OBSERVATION_SOURCE,
                    block,
                    correction,
                    field,
                    old,
                    new,
                )
                review_fields = {"observation_correction": record.id if record else None}
            self.write(
                events.KIND_ANSWER_CORRECTION,
                self.now(),
                block=block.id,
                showing=showing.id,
                word=showing.word,
                lane=tracked.lane if tracked else None,
                item=showing.item,
                correction=correction.key,
                number=number,
                corrected_at=corrected_at,
                field=field,
                old=old,
                new=new,
                format=showing.format,
                answer=answers[FIELD_ANSWER],
                self_grade=answers[FIELD_SELF_GRADE],
                recalled=answers[FIELD_RECALLED],
                **review_fields,
            )
            if showing.item == ITEM_CARD:
                self.set_aside_if_leech(showing, block, self.now())

    def leave(self, showing_id: str) -> Step:
        """The reader chose to go on reading: the block ends, what is left stays due."""
        with self.lock:
            _, block = self.showing(showing_id)
            if not block.ended:
                self.end_block(block, END_LEFT, self.now())
            return Step()

    # ---- blocks ---------------------------------------------------------------------------

    def experiment_book(self, book: str, chapter: int) -> Path | None:
        """The path of `book` when it is a rewritten book that has section `chapter`: the
        experiment runs in rewritten books only."""
        path = self.reader.books().get(book)
        if path is None or rewrite_source(path) is None:
            return None
        if not 0 <= chapter < len(self.reader.chapters(path)):
            return None
        return path

    def open_block(
        self,
        book: str,
        chapter: int,
        trigger: str,
        now: datetime,
        reading_fields: dict,
        reading_review_returns: list[dict],
    ) -> Block:
        """Log the start of a block, after ending any block still open (the reader left it
        unfinished): one block is open at a time. `reading_fields`: the reading time and the
        expected return, as `expected_return` or `expected_return_in_section` give them."""
        for other in self.state.blocks.values():
            if not other.ended:
                self.end_block(other, END_REPLACED, now)
        block_id = uuid4().hex
        self.write(
            events.KIND_BLOCK_START,
            now,
            block=block_id,
            book=book,
            chapter=chapter,
            trigger=trigger,
            **reading_fields,
            reading_review_returns=reading_review_returns,
            seed=str(self.new_seed()),
            settings=self.settings.to_dict(),
        )
        return self.state.blocks[block_id]

    # ---- items ----------------------------------------------------------------------------

    def showing(self, showing_id: str) -> tuple[Showing, Block]:
        showing = self.state.showings.get(showing_id)
        if showing is None:
            raise UnknownShowing(showing_id)
        return showing, self.state.blocks[showing.block]

    def shown_item(self, showing: Showing) -> ShownItem:
        """A showing as the page gets it, in the format it was shown in. A card shows its
        meaning, and so does a probe or an extra item drawn to be verified; any other is the
        word and the three answers alone."""
        if showing.item == ITEM_EXTRA:
            extra = self.state.extra_items[showing.id]
            word, gloss, shows_meaning = extra.word, extra.gloss, extra.verified
        else:
            tracked = self.state.words[showing.word]
            word, gloss = tracked.word, tracked.gloss
            shows_meaning = showing.item == ITEM_CARD or tracked.probe_verified
        if showing.format == FORMAT_RECALL:
            screens = SCREENS_RECALL
        else:
            screens = SCREENS_WITH_MEANING if shows_meaning else SCREENS_WITHOUT_MEANING
        meaning = gloss if shows_meaning else None
        return ShownItem(showing.id, word, LABELS[showing.format], screens, meaning)

    def step(self, block: Block, showing: Showing) -> Step:
        """The step that shows `showing`, with the item finished last before it in the block."""
        finished = [earlier for earlier in block.showings if earlier.done]
        previous = None
        if finished:
            last = finished[-1]
            previous = AnsweredItem(
                self.shown_item(last), last.answer, last.self_grade, last.recalled
            )
        return Step(self.shown_item(showing), previous)

    def current_step(self, block: Block, now: datetime) -> Step:
        """Where a block stands: the item still on show (the page was reloaded, or the reply
        that named it was lost on the way), else the next one."""
        if block.ended:
            return Step()
        pending = block.pending()
        return self.step(block, pending) if pending else self.next_step(block, now)

    def next_step(self, block: Block, now: datetime) -> Step:
        """Draw and log the block's next item, or end the block when nothing can be shown."""
        draw = draw_next_item(self.state, block, now, self.settings)
        extra = None
        if draw.reason == SHOWN_EXTRA:
            extra = self.draw_extra_item(block)
            if extra is None:  # no word to fill the wait with: the rule goes on without
                draw = draw_next_item(self.state, block, now, self.settings, False)
        if draw.reason is None:
            left = cards_left(self.state, block, now, self.settings)
            held_back = any(card["reason"] in LEFT_BY_DECISION for card in left)
            self.end_block(block, END_CARDS_HELD_BACK if held_back else END_EMPTY, now)
            return Step()
        item = draw.item
        tracked = self.state.words[item.word] if item else None
        if item is None or item.item != ITEM_CARD:
            item_format = FORMAT_QUICK_CHECK
        else:  # a card is in recall format from the word's second card on
            item_format = FORMAT_RECALL if tracked.memory else FORMAT_FIRST_MEETING
        showing_id = uuid4().hex
        self.write(
            events.KIND_ITEM_SHOWN,
            now,
            block=block.id,
            showing=showing_id,
            word=item.word if item else extra["word"],
            item=item.item if item else ITEM_EXTRA,
            format=item_format,
            lane=tracked.lane if tracked else None,
            number_in_block=len(block.showings) + 1,
            reason=draw.reason,
            step=draw.step,
            candidates=draw.candidates,
            expected_return_seconds=block.expected_return_seconds,
            **timing_fields(item.timing if item else None),
            memory=tracked.memory.to_dict() if tracked and tracked.memory else None,
            extra=extra,
        )
        return self.step(block, self.state.showings[showing_id])

    def draw_extra_item(self, block: Block) -> dict | None:
        """The `extra` field of the showing of a new extra item: a word drawn uniformly, with
        the block's generator, from the out-of-text candidates that are not tracked and were
        never an extra item, and whether its meaning is shown (as often as a probe's). None
        when there is no such word (or no learner model to list the candidates with)."""
        state = self.state
        path = self.reader.books()[block.book]
        pool = self.candidates.out_of_text(path, set(state.words) | state.extra_words)
        if not pool:
            return None
        generator = block_generator(block)
        index = int(generator.integers(len(pool)))
        share = self.settings.probe_verified_share
        verified = bool(generator.random() < share)
        chosen = pool[index]
        return {
            "word": chosen.word,
            "part_of_speech": chosen.part_of_speech,
            "gloss": chosen.gloss,
            "frequency_rank": chosen.frequency_rank,
            "pool_size": len(pool),
            "pool_index": index,
            "selection_probability": 1.0 / len(pool),
            "verified": verified,
            "verified_probability": share if verified else 1.0 - share,
        }

    def end_block(self, block: Block, reason: str, now: datetime) -> None:
        self.write(
            events.KIND_BLOCK_END,
            now,
            block=block.id,
            reason=reason,
            elapsed_seconds=(now - block.started).total_seconds(),
            seconds_on_screen=block.seconds_spent(),
            expected_return_seconds=block.expected_return_seconds,
            showings=len(block.showings),
            left=left_over(self.state, block, now),
            cards_left=cards_left(self.state, block, now, self.settings),
        )

    def expected_return(self, book_path: Path, chapter: int, reading_seconds: float) -> dict:
        """The `block_start` fields for the expected seconds until the next block: the pace
        measured on the section just read (its reading seconds per eojeol) times the length
        of the next section; the reading seconds themselves when the next section is not
        written yet; the fallback when no page time was logged."""
        chapters = self.reader.chapters(book_path)
        title, body = chapters[chapter]
        section = page_group_count(body, title)
        next_section = None  # not written yet
        if chapter + 1 < len(chapters):
            next_title, next_body = chapters[chapter + 1]
            next_section = page_group_count(next_body, next_title)
        fields = {"section_eojeol": section, "next_section_eojeol": next_section}
        if reading_seconds <= 0:
            seconds = self.settings.fallback_expected_return_seconds
            return fields | {"expected_return_seconds": seconds, "expected_return_from": "fallback"}
        if not next_section or not section:
            return fields | {
                "expected_return_seconds": reading_seconds,
                "expected_return_from": "section_just_read",
            }
        pace = reading_seconds / section
        return fields | {
            "reading_seconds_per_eojeol": pace,
            "expected_return_seconds": pace * next_section,
            "expected_return_from": "pace_and_next_section",
        }

    def expected_return_in_section(
        self, book_path: Path, chapter: int, position: int, views: list[PageView]
    ) -> dict:
        """The `block_start` fields for the expected seconds until the next block, for a block
        started from the menu on the page of section `chapter` that begins at eojeol
        `position`: the next block is the one at the section's end, after the rest of the
        section (from that page on) is read. The pace is the one measured on the section's
        pages completed so far; else the one of the section before; else the fallback, which
        is meant for a whole section, for the share of the section that is left. Raises
        ValueError for a position outside the section."""
        book = book_path.parent.name
        chapters = self.reader.chapters(book_path)
        title, body = chapters[chapter]
        section = page_group_count(body, title)
        if not 0 <= position < section:
            raise ValueError(f"eojeol {position} is not in a section of {section}")
        rest = section - position
        longest = self.settings.longest_counted_page_seconds
        seconds = section_reading_seconds(views, book, chapter, longest)
        eojeol_read = section_eojeol_read(views, book, chapter)
        fields = {
            "reading_seconds": seconds,
            "eojeol_read": eojeol_read,
            "section_eojeol": section,
            "position_eojeol": position,
            "rest_of_section_eojeol": rest,
        }
        before_seconds = before_eojeol = 0.0
        if chapter > 0:
            before_title, before_body = chapters[chapter - 1]
            before_seconds = section_reading_seconds(views, book, chapter - 1, longest)
            before_eojeol = page_group_count(before_body, before_title)
        if seconds > 0 and eojeol_read:
            pace, source = seconds / eojeol_read, "pace_in_section_so_far"
        elif before_seconds > 0 and before_eojeol:
            pace, source = before_seconds / before_eojeol, "pace_of_section_before"
        else:
            share = rest / section
            return fields | {
                "expected_return_seconds": self.settings.fallback_expected_return_seconds * share,
                "expected_return_from": "fallback",
            }
        return fields | {
            "reading_seconds_per_eojeol": pace,
            "expected_return_seconds": pace * rest,
            "expected_return_from": source,
        }

    def reading_review_returns(
        self, book_path: Path, chapter: int, start: int, length: int | None, seconds: float
    ) -> list[dict]:
        """The `block_start` field for the words whose readings are reviews and that occur in
        the reading until the next block: section `chapter` from eojeol `start` on, `length`
        eojeol read in the expected `seconds`. Per word, the eojeol position of its first
        occurrence there and the seconds from the block to it, at that pace (a word k eojeol
        into the reading is met after k / length of the seconds)."""
        if not length:
            return []
        words = [w.word for w in self.state.words.values() if w.lane == READING_REVIEW_LANE]
        positions = self.candidates.first_occurrences(book_path, chapter, words, start)
        seconds_per_eojeol = seconds / length
        return [
            {
                "word": word,
                "first_occurrence_eojeol": positions[word],
                "seconds": (positions[word] - start) * seconds_per_eojeol,
            }
            for word in words
            if word in positions
        ]

    # ---- answers --------------------------------------------------------------------------

    def finish_card(
        self,
        showing: Showing,
        block: Block,
        given: Answers,
        times: ScreenTimes,
        now: datetime,
    ) -> None:
        """Grade a card, update the word's memory with the real elapsed time and log it. A
        card in first-meeting format is also written as ordinary vocabulary-quiz evidence;
        one in recall format is not (the module docstring says why). A card failed for the
        `leech_failures_per_block`-th time in the block is set aside."""
        word = self.state.words[showing.word]
        grade = given.grade(showing.format)
        draw = self.fuzz_draw()
        memory, elapsed_days = review(
            word.memory, grade, now, self.settings.desired_retention, draw
        )
        answer, self_grade = given.answer, given.self_grade
        observation = None
        if self.record_evidence is not None and showing.format == FORMAT_FIRST_MEETING:
            observation = Observation(
                id=f"{OBSERVATION_SOURCE}-{showing.id}",
                time=now.isoformat(timespec="milliseconds"),
                source=f"{OBSERVATION_SOURCE}/{block.id}",
                kind=KIND_VOCABULARY_ANSWER,
                word=word.word,
                part_of_speech=word.part_of_speech,
                is_real_word=True,
                answer_scale=THREE_BUTTON_SCALE,
                answer=answer,
                response_ms=times.screens[0].duration_ms,
                purpose=PURPOSE_GENERAL,
                selection=None,  # not a draw from the quiz pool; the lanes log has the draws
                follow_up=FollowUp(PATH_SELF_TEST, 1.0, True, None, self_grade, "conditioned"),
                screen_times=times,
            )
            self.record_evidence(observation)
        self.write(
            events.KIND_CARD_ANSWER,
            now,
            block=block.id,
            showing=showing.id,
            word=word.word,
            lane=word.lane,
            format=showing.format,
            answer=answer,
            self_grade=self_grade,
            recalled=given.recalled,
            grade=grade.name,
            **screen_time_fields(times),
            showing_in_block=len(block.finished_cards(word.word)) + 1,
            failures_in_block=block.card_failures(word.word) + (grade == Grade.AGAIN),
            desired_retention=self.settings.desired_retention,
            elapsed_days=elapsed_days,
            memory_before=word.memory.to_dict() if word.memory else None,
            memory_after=memory.to_dict(),
            fuzz_draw=draw,
            fuzz_delta_days=fuzz_delta(memory.interval_days),
            observation=observation.id if observation else None,
        )
        self.set_aside_if_leech(showing, block, now)

    def set_aside_if_leech(self, showing: Showing, block: Block, now: datetime) -> None:
        """Log that the card of `showing` became a leech in the block, once per card and
        block: it was failed `leech_failures_per_block` times there, counted after any
        corrections. The line is a record; `lanes.block` sets the card aside by the count
        itself, so a correction that takes a failure back lets the card in again. The word's
        memory and due time are untouched: it is due in the next block."""
        word = self.state.words[showing.word]
        if word.word in block.set_aside or not is_leech(word.word, block, self.settings):
            return
        self.write(
            events.KIND_CARD_SET_ASIDE,
            now,
            block=block.id,
            showing=showing.id,
            word=word.word,
            lane=word.lane,
            reason=LEFT_LEECH,
            failures=block.card_failures(word.word),
            leech_failures_per_block=self.settings.leech_failures_per_block,
            showings_in_block=len(block.finished_cards(word.word)),
            memory=word.memory.to_dict(),
        )

    def finish_probe(
        self,
        showing: Showing,
        answer: str,
        self_grade: str | None,
        times: ScreenTimes,
        now: datetime,
    ) -> None:
        """Log a probe in full. It never reaches the scheduler or the learner's evidence."""
        word = self.state.words[showing.word]
        self.write(
            events.KIND_PROBE_ANSWER,
            now,
            block=showing.block,
            showing=showing.id,
            word=word.word,
            lane=word.lane,
            answer=answer,
            verified=word.probe_verified,
            self_grade=self_grade,
            **screen_time_fields(times),
            probe_due=word.probe_due.isoformat(),
            assigned_at=word.assigned_at.isoformat(),
        )

    def finish_extra(
        self,
        showing: Showing,
        block: Block,
        answer: str,
        self_grade: str | None,
        times: ScreenTimes,
        now: datetime,
    ) -> None:
        """Log an extra item and write its answer as ordinary vocabulary-quiz evidence. It
        touches no tracked word."""
        extra = self.state.extra_items[showing.id]
        observation = None
        if self.record_evidence is not None:
            observation = extra_observation(showing, block, extra, answer, self_grade, times, now)
            self.record_evidence(observation)
        self.write(
            events.KIND_EXTRA_ANSWER,
            now,
            block=block.id,
            showing=showing.id,
            word=extra.word,
            answer=answer,
            verified=extra.verified,
            self_grade=self_grade,
            **screen_time_fields(times),
            observation=observation.id if observation else None,
        )

    def evidence_correction(
        self,
        observation: str | None,
        source: str,
        block: Block,
        correction: Correction,
        field: str,
        old: str | None,
        new: str | None,
    ) -> CorrectionRecord | None:
        """Write a changed answer into the learner's observation log as a correction of the
        observation it was recorded as, the way the vocabulary quiz records one. None when no
        evidence is written (the dev view) or the answer was never evidence."""
        if self.record_evidence is None or observation is None:
            return None
        record = CorrectionRecord(
            id=f"{observation}-correction-{correction.number}",
            time=correction.corrected_at,
            source=f"{source}/{block.id}",
            target=observation,
            field=field,
            old=old,
            new=new,
        )
        self.record_evidence(record)
        return record

    def review_again(
        self,
        showing: Showing,
        block: Block,
        answers: dict[str, str | None],
        field: str,
        old: str,
        correction: Correction,
    ) -> dict:
        """The log fields of a corrected card: its grade from the corrected `answers`, and the
        word's memory as if that grade had been given at the card's own time (the same memory
        before, elapsed time, desired retention and fuzz draw as the review it replaces). The
        change to a card that was written as evidence (first-meeting format) also goes to the
        learner's observation log as a correction of that answer, the way the vocabulary quiz
        records one. Raises ValueError when the word was reviewed again since: only a word's
        latest review can be computed again."""
        word = self.state.words[showing.word]
        card = showing.card_answer
        reviewed_at = datetime.fromisoformat(card["time"])
        if word.memory is None or word.memory.last_review != reviewed_at:
            raise ValueError("the word was reviewed again after this card")
        before = CardMemory.from_dict(card["memory_before"]) if card["memory_before"] else None
        corrected = Answers(
            answers[FIELD_ANSWER], answers[FIELD_SELF_GRADE], answers[FIELD_RECALLED]
        )
        grade = corrected.grade(showing.format)
        memory, elapsed_days = review(
            before, grade, reviewed_at, card["desired_retention"], card["fuzz_draw"]
        )
        record = self.evidence_correction(
            card["observation"], OBSERVATION_SOURCE, block, correction, field, old, answers[field]
        )
        return {
            "grade_before": showing.grade.name,
            "grade": grade.name,
            "review_time": card["time"],
            "desired_retention": card["desired_retention"],
            "elapsed_days": elapsed_days,
            "memory_before": card["memory_before"],
            "memory_replaced": word.memory.to_dict(),
            "memory_after": memory.to_dict(),
            "fuzz_draw": card["fuzz_draw"],
            "fuzz_delta_days": fuzz_delta(memory.interval_days),
            "observation_correction": record.id if record else None,
        }

    # ---- reading --------------------------------------------------------------------------

    def page_views(self) -> list[PageView]:
        with self.reading_log.lock:
            logged = read_reading_events(self.reading_log.path)
        return page_views(logged)

    def take_readings(self, views: list[PageView], now: datetime) -> None:
        """Feed the readings logged since the last block to the scheduler (lane C words), and
        note out-of-text words that turned up in a page that was read."""
        state = self.state
        pending: list[ReadingReview] = []
        for view in views:
            if not view.first_completion:
                continue
            shown = view.shown
            for occurrence, lemma in shown.lemmas.items():
                word = state.words.get(lemma)
                if (
                    word is not None
                    and word.pool == POOL_OUT_OF_TEXT
                    and not word.seen_in_text
                    and shown.kinds[occurrence] == KIND_CONTENT
                    and view.advance.time >= word.assigned_at
                ):
                    self.write(
                        events.KIND_OUT_OF_TEXT_WORD_SEEN,
                        now,
                        word=lemma,
                        lane=word.lane,
                        book=shown.book,
                        chapter=shown.chapter,
                        page_view=str(shown.page_view),
                        occurrence=occurrence,
                        page_turned=view.advance.time.isoformat(),
                    )
            if not any(
                lemma in state.words and state.words[lemma].lane == READING_REVIEW_LANE
                for lemma in shown.lemmas.values()
            ):
                continue
            for reading in page_reading_reviews(view):
                word = state.words.get(reading.word)
                if (
                    word is not None
                    and word.lane == READING_REVIEW_LANE
                    and reading.id not in state.reading_reviews
                    and reading.time >= word.assigned_at
                ):
                    pending.append(reading)
        from_reading: set[str] = set()  # words whose latest review is one of this batch
        for reading in sorted(pending, key=lambda reading: reading.time):
            self.take_reading(reading, from_reading, now)

    def take_reading(self, reading: ReadingReview, from_reading: set[str], now: datetime) -> None:
        """Apply one reading review to its word's memory and log it, applied or not. Two
        reviews never share a time: one that would is moved a second after the other."""
        word = self.state.words[reading.word]
        grade = READING_GRADES[reading.outcome]
        time = reading.time
        memory = elapsed_days = draw = reason = None
        if word.memory is None:
            reason = "no_card_answered_yet"
        elif time <= word.memory.last_review and word.word not in from_reading:
            reason = "before_the_latest_card_review"
        else:
            if time <= word.memory.last_review:
                time = word.memory.last_review + timedelta(seconds=1)
            draw = self.fuzz_draw()
            memory, elapsed_days = review(
                word.memory, grade, time, self.settings.desired_retention, draw
            )
            from_reading.add(word.word)
        self.write(
            events.KIND_READING_REVIEW,
            now,
            review=reading.id,
            word=word.word,
            lane=word.lane,
            book=reading.book,
            chapter=reading.chapter,
            page_view=reading.page_view,
            occurrence=reading.occurrence,
            tap_event=reading.tap_event,
            outcome=reading.outcome,
            grade=grade.name,
            position_in_page=reading.position,
            page_shown=reading.page_shown.isoformat(),
            page_turned=reading.page_turned.isoformat(),
            reading_time=reading.time.isoformat(),
            reading_time_is_estimated=reading.estimated,
            review_time=time.isoformat(),
            applied=memory is not None,
            not_applied_because=reason,
            desired_retention=self.settings.desired_retention,
            elapsed_days=elapsed_days,
            memory_before=word.memory.to_dict() if word.memory else None,
            memory_after=memory.to_dict() if memory else None,
            fuzz_draw=draw,
            fuzz_delta_days=fuzz_delta(memory.interval_days) if memory else None,
        )

    # ---- assignment -----------------------------------------------------------------------

    def assign_sections(self, book_path: Path, chapter: int, now: datetime) -> None:
        """Assign words for the section after the one just read (it is normally written
        already), and for the one just read if it has none (the experiment's first block, or
        a section that was not written in time): that one is late, its words cannot be
        pre-taught."""
        book = book_path.parent.name
        written = len(self.reader.chapters(book_path))
        for section in (chapter, chapter + 1):
            if (book, section) in self.state.assigned_sections:
                continue
            if section >= written:
                self.skip_assignment(book, section, "section_not_written_yet", now)
                continue
            self.assign_section(book_path, section, section <= chapter, now)

    def skip_assignment(self, book: str, chapter: int, reason: str, now: datetime) -> None:
        self.write(events.KIND_ASSIGNMENT_SKIPPED, now, book=book, chapter=chapter, reason=reason)

    def assign_section(self, book_path: Path, chapter: int, late: bool, now: datetime) -> None:
        book = book_path.parent.name
        # a word that was an extra item is never assigned to a lane
        tracked = set(self.state.words) | self.state.extra_words
        in_text = self.candidates.in_text(book_path, chapter, tracked)
        out_of_text = self.candidates.out_of_text(book_path, tracked)
        if in_text is None or out_of_text is None:
            self.skip_assignment(book, chapter, "no_learner_model", now)
            return
        candidates, excluded = in_text
        draw = draw_section(candidates, out_of_text, self.settings, self.new_seed(), late)
        if not draw.words:
            self.skip_assignment(book, chapter, "no_candidates", now)
            return
        learner = self.reader.learner_at_hand()
        quiz = section_quiz(book_path, chapter)
        self.write(
            events.KIND_ASSIGNMENT,
            now,
            book=book,
            chapter=chapter,
            section=quiz["section"] if quiz else None,
            late=late,
            seed=draw.seed,
            settings=self.settings.to_dict(),
            learner_model=learner.fingerprint if learner else None,
            rewrite_run=rewrite_run(book_path),
            **assignment_fields(draw, excluded, now),
        )


def extra_observation(
    showing: Showing,
    block: Block,
    extra: ExtraItem,
    answer: str,
    self_grade: str | None,
    times: ScreenTimes,
    now: datetime,
) -> Observation:
    """An extra item's answer as a vocabulary-quiz observation: the word was drawn uniformly
    from `pool_size` words, and its meaning was shown with the probe's share."""
    if extra.verified:
        probability = extra.verified_probability
        follow_up = FollowUp(PATH_SELF_TEST, probability, True, None, self_grade, "conditioned")
    else:
        follow_up = FollowUp.none(extra.verified_probability)
    return Observation(
        id=f"{EXTRA_OBSERVATION_SOURCE}-{showing.id}",
        time=now.isoformat(timespec="milliseconds"),
        source=f"{EXTRA_OBSERVATION_SOURCE}/{block.id}",
        kind=KIND_VOCABULARY_ANSWER,
        word=extra.word,
        part_of_speech=extra.part_of_speech,
        is_real_word=True,
        answer_scale=THREE_BUTTON_SCALE,
        answer=answer,
        response_ms=times.screens[0].duration_ms,
        purpose=PURPOSE_GENERAL,
        selection=Selection(EXTRA_DESIGN, {"pool_size": extra.pool_size}, 1.0 / extra.pool_size),
        follow_up=follow_up,
        screen_times=times,
    )


@dataclass(frozen=True)
class Answers:
    """What the reader answered on one item. Recall format: `recalled` alone. The other
    formats: `answer` and, when the meaning was shown, `self_grade`."""

    answer: str | None
    self_grade: str | None
    recalled: str | None

    def grade(self, item_format: str) -> Grade:
        """The scheduler grade of a card with these answers."""
        if item_format == FORMAT_RECALL:
            return recall_grade(self.recalled)
        return card_grade(self.answer, self.self_grade)


def check_answer(item: ShownItem, given: Answers, times: ScreenTimes) -> None:
    """Raises ValueError unless the answers fit the item. Recall format: one of the two
    recall answers, no first answer and no self-grade. The other formats: no recall answer, a
    known first answer, and a self-grade exactly when the meaning was shown (one of the two
    offered after that first answer). Always: screen times that list the item's screens."""
    if SCREEN_RECALL_GRADE in item.screens:
        if given.answer is not None or given.self_grade is not None:
            raise ValueError("a card in recall format takes no first answer and no self-grade")
        if given.recalled not in RECALL_ANSWERS:
            raise ValueError(f"unknown recall answer {given.recalled!r}")
    else:
        if given.recalled is not None:
            raise ValueError("the item asks for no recall answer")
        if given.answer not in THREE_BUTTON_ANSWERS:
            raise ValueError(f"unknown answer {given.answer!r}")
        if SCREEN_SELF_GRADE not in item.screens:
            if given.self_grade is not None:
                raise ValueError("the item asks for no self-grade")
        elif given.self_grade not in self_grades_for(given.answer):
            raise ValueError(
                f"self-grade {given.self_grade!r} was not offered after {given.answer!r}"
            )
    shown = tuple(screen.screen for screen in times.screens)
    if shown != item.screens:
        raise ValueError(f"screen times {shown} are not the item's screens")


def correctable_fields(item_format: str) -> tuple[str, ...]:
    """The answers of an item in this format that a correction can change."""
    return (FIELD_RECALLED,) if item_format == FORMAT_RECALL else CORRECTABLE_FIELDS


def offered_values(field: str, answer: str | None, self_grade: str | None) -> tuple[str, ...]:
    """What a correction can change `field` of an item with these answers to: either recall
    answer; any first answer; for a self-grade, what `observations.self_grade_corrections`
    allows."""
    if field == FIELD_RECALLED:
        return RECALL_ANSWERS
    if field == FIELD_ANSWER:
        return THREE_BUTTON_ANSWERS
    return self_grade_corrections(answer, self_grade)


def screen_time_fields(times: ScreenTimes) -> dict:
    """The log fields for when each screen of an item was shown and tapped, as the phone
    measured it (`learner/screen_times.py`)."""
    return {
        "screens": [asdict(screen) for screen in times.screens],
        "time_zone": times.time_zone,
        "session_started_at": times.session_started_at,
    }


def rewrite_run(book_path: Path) -> str | None:
    """The run that wrote the rewritten book, as its `rewrite.json` names it."""
    try:
        info = json.loads((book_path.parent / REWRITE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info.get("run")


def assignment_fields(draw: SectionDraw, excluded: dict[str, int], now: datetime) -> dict:
    """The log fields of a section's draw: the pools, the buckets and, per tracked word, every
    draw with the probability it had."""
    thresholds = draw.thresholds
    return {
        "band": list(draw.band),
        "bands_tried": draw.bands_tried,
        "bucket_thresholds": asdict(thresholds),
        "in_text_excluded": excluded,
        "in_text_pool": [
            {
                "word": candidate.word,
                "frequency_rank": candidate.frequency_rank,
                "tap_chance": candidate.tap_chance,
                "plan_group": candidate.plan_group,
                "bucket": thresholds.bucket(candidate),
            }
            for candidate in draw.in_text_pool
        ],
        "out_of_text_pool_size": draw.out_of_text_pool_size,
        "out_of_text_bucket_sizes": draw.out_of_text_bucket_sizes,
        "words": [
            {
                "word": word.candidate.word,
                "part_of_speech": word.candidate.part_of_speech,
                "gloss": word.candidate.gloss,
                "frequency_rank": word.candidate.frequency_rank,
                "tap_chance": word.candidate.tap_chance,
                "plan_group": word.candidate.plan_group,
                "pool": word.pool,
                "bucket": word.bucket,
                "bucket_size": word.bucket_size,
                "bucket_quota": word.bucket_quota,
                "selection_probability": word.selection_probability,
                "lane": word.lane,
                "lane_probabilities": word.lane_probabilities,
                "timing": word.timing,
                "timing_probability": word.timing_probability,
                "probe_delay_days": word.probe_delay_days,
                "probe_due": (now + timedelta(days=word.probe_delay_days)).isoformat(),
                "probe_verified": word.probe_verified,
            }
            for word in draw.words
        ],
    }
