"""The word block between reading sections: cards and probes of the five-lane experiment.

One `WordBlocks` per reading log (real reading, and the dev view with a log of its own). It
ties the experiment's pure parts (`leveler.lanes`) to the reader: when a section's last page
is turned and its comprehension quiz is done, `start` feeds the readings logged since the
last block to the scheduler (lane C), assigns words for the sections that have none yet, and
opens a block (which has no time limit: `leveler.lanes.block` ends it when no card should be
shown before the next reading, and fills the wait for a card with extra items: words that
are not tracked, whose answers are quiz evidence); `study_now` opens one the reader asked for
from the menu in the middle of a section (the same rule and items; the next reading is the
rest of the section, and the block at its end still comes); `answer` records what the reader
did on an item and returns the next one; `correct` takes a change of mind about the item
answered last; `flag` writes the reader's note that an item seems odd (for the developers: it
changes no state and reaches no evidence). The page gets each item in the shape of a
vocabulary quiz's plan item (the word and its list of screens) and runs it with the quiz's
screen code. Every decision is made here and written to the append-only log `word_lanes.jsonl`
next to the reading log.

The page holds one item ahead (`lanes.block`, "One item ahead"): every reply names the item
on show and the item decided after it, so the page shows the next item at the tap and posts
the answer behind it. Each item is decided and logged (`item_shown`) when it is sent: at the
answer to the item two before it, or when the block starts. With nothing decided after the
item on show (the rule gives nothing more, or after a card, rarely, nothing can be decided
before its answer) the page waits for the reply to its answer, and the server decides again
then: the block ends only at that answer (`last` in the reply is the page's hint that it
probably will). An item sent and never put on screen (the block ended while the page held
it) is counted out by the block's `block_end` (`lanes/state.py`) and is no showing, no
exposure and no probe.

Every item is the app's one item, the same as on the vocabulary quiz page: the word with the
four answers (unknown / familiar / guess / known), and, when the item has a reveal, the
meaning with a second tap (unknown / known). Whether it has a reveal is fixed and logged
when the item is shown, before any answer:
  card         (lanes A, B and C) always. Every finished showing is a review in the
               scheduler, the word's first showing included, graded by
               `lanes.memory.card_grade`. A showing while the word's probe is due is also
               its probe (`lanes.block`).
  probe item   (lanes D and E) never: the first tap alone. It is logged and nothing else.
  extra item   with the chance `LaneSettings.extra_reveal_share`.
The page learns the word, the screens and the meaning of an item and nothing else: not its
kind, the lane, the lead, the first-card kind or the bucket.

The meaning a card reveals is the one the reader is about to meet (`app/card_back.py`): the
meaning in context stored for the word's next use in the reading after the block, as the
reader's popup will show it there; when no use ahead has one, that of the word's last use
behind the reader; and the word's dictionary meaning (the gloss of its assignment) only when
no use in the written text has one. It is decided when the card is shown, by one rule for
every lane, and logged on the card's `item_shown` line (`card_back`: the text, its source and
why it is not a coming use's); with a meaning from the text the page gets the dictionary
meaning too, for the card's Definitions section. An extra item reveals its dictionary meaning.

Learner evidence (the observation log the learner model is fitted on), on the four buttons:
  - the first showing of a word's card and every extra item are written as ordinary
    vocabulary-quiz answers;
  - a probe item is never written (it is the experiment's yardstick);
  - a later showing of a card is not written: the word was taught in the block, often minutes
    before, and the lanes log keeps the showing in full (`card_answer`). That holds for a
    card a `card_repair` line started again as a new one too: the evidence takes a word's first
    finished card ever and no second "first" answer (`TrackedWord.card_answered`).

Clocks: cards and blocks use the server's clock; reading reviews use the times the phone
logged for pages and taps. Both are written to the log.
"""

from __future__ import annotations

import json
import random
import secrets
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock, Thread
from uuid import uuid4

from leveler.app.card_back import SOURCE_DICTIONARY, CardBack, CardBacks
from leveler.app.reader import Reader, ReadingLog, revision
from leveler.app.word_candidates import WordCandidates
from leveler.books.blocks import page_group_count
from leveler.books.rewritten import REWRITE_FILE, rewrite_source, section_quiz
from leveler.lanes import state as events
from leveler.lanes.assignment import SectionDraw, draw_section
from leveler.lanes.block import (
    LEFT_BY_DECISION,
    LEFT_LEECH,
    SHOWN_EXTRA_REASONS,
    block_generator,
    cards_left,
    draw_item_after,
    draw_next_item,
    is_leech,
    left_over,
    timing_fields,
)
from leveler.lanes.memory import READING_GRADES, CardMemory, card_grade, fuzz_delta, review
from leveler.lanes.reading_reviews import (
    ReadingReview,
    page_reading_reviews,
    section_eojeol_read,
    section_reading_seconds,
)
from leveler.lanes.settings import POOL_OUT_OF_TEXT, READING_REVIEW_LANE, LaneSettings
from leveler.lanes.state import (
    ITEM_CARD,
    ITEM_EXTRA,
    SKIPPED_NO_WORD_RECORD,
    SKIPPED_NOT_WRITTEN_YET,
    TRIGGER_MENU,
    TRIGGER_SECTION_END,
    Block,
    ExtraItem,
    LaneState,
    Showing,
    TrackedWord,
)
from leveler.learner.log_annotations import FIELD_ANSWER, FIELD_SELF_GRADE, CorrectionRecord
from leveler.learner.observations import (
    FOUR_BUTTON_ANSWERS,
    FOUR_BUTTON_SCALE,
    KIND_VOCABULARY_ANSWER,
    PATH_SELF_TEST,
    PURPOSE_GENERAL,
    SECOND_TAPS,
    FollowUp,
    Observation,
    Record,
    Selection,
)
from leveler.learner.quiz_session import QuizBank
from leveler.learner.quiz_types import SCREENS_WITH_REVEAL, SCREENS_WITHOUT_REVEAL
from leveler.learner.reading_events import read_reading_events
from leveler.learner.reading_evidence import PageView, page_alignment, page_views
from leveler.learner.screen_times import ScreenTimes, check_local_time
from leveler.scheduling.fsrs7 import Grade
from leveler.stored import append_jsonl
from leveler.text.tags import KIND_CONTENT

LOG_FILE = "word_lanes.jsonl"
REFUSED_FILE = "refused_word_block_requests.jsonl"  # beside it: what the block refused


@contextmanager
def past_the_checks() -> Iterator[None]:
    """Where a request has passed its checks and is being recorded: a ValueError raised here is
    a fault of the server (500), not a refusal of the request (422, kept by `refuse`)."""
    try:
        yield
    except ValueError as error:
        raise RuntimeError(f"word block: {error}") from error


OBSERVATION_SOURCE = "word-block"
# The source and the selection design of an extra item's answer in the observation log.
EXTRA_OBSERVATION_SOURCE = "word-block-extra"
EXTRA_DESIGN = "word_block_extra_uniform"

END_EMPTY = "nothing_left"
# Nothing can be shown, and at least one card that could have been shown before the reading
# was held back: by the comparison of recall now and at the return, by spacing or as a leech.
END_CARDS_HELD_BACK = "cards_left_for_after_the_reading"
END_LEFT = "left_by_reader"
END_REPLACED = "another_block_started"


FLAG_NOTE_MAX_LENGTH = 200  # as in the vocabulary quiz


class UnknownShowing(Exception):
    """No item was shown under this id."""


@dataclass(frozen=True)
class ShownItem:
    """An item as the page gets it: the opaque id of the showing, and the word and follow-up
    of a quiz plan item."""

    showing: str
    word: str
    screens: tuple[str, ...]
    meaning: str | None  # what the reveal shows; None for an item without one
    # The word's dictionary meaning when the reveal shows another text (a card whose back shows
    # the meaning the book uses): the first line of the card's Definitions section. Else None.
    dictionary_meaning: str | None = None

    def to_dict(self) -> dict:
        follow_up = {
            "screens": list(self.screens),
            "meaning": self.meaning,
            "dictionary_meaning": self.dictionary_meaning,
        }
        return {"showing": self.showing, "word": self.word, "follow_up": follow_up}


@dataclass(frozen=True)
class AnsweredItem:
    """The item answered just before the one on show, with its two taps as they stand
    (`self_grade`: the second, None for an item without a reveal), for the page's "Change
    the last answer"."""

    item: ShownItem
    answer: str
    self_grade: str | None

    def to_dict(self) -> dict:
        responses = {"answer": self.answer, "self_grade": self.self_grade}
        return {"item": self.item.to_dict(), "responses": responses}


@dataclass(frozen=True)
class Step:
    """What the page gets after each request, and nothing else: the item on show (None: the
    block is over and the reader goes on to the next section), the item decided after it
    (`next_item`) or whether the block ends after it (`last`; neither: the next item is
    decided when its answer arrives), and the item answered before it."""

    item: ShownItem | None = None
    next_item: ShownItem | None = None
    last: bool = False
    previous: AnsweredItem | None = None

    @property
    def done(self) -> bool:
        return self.item is None

    def to_dict(self) -> dict:
        return {
            "done": self.done,
            "item": self.item.to_dict() if self.item else None,
            "next": self.next_item.to_dict() if self.next_item else None,
            "last": self.last,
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
    """The word blocks of one reading log. `record_evidence` writes an answer that is learner
    evidence, or a correction of one, into the learner's observation log (None: the dev view,
    whose answers are no evidence)."""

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
        self.card_backs = CardBacks(reader)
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
                state = LaneState.from_log(self.log)
                # a card word is compared as stored with the words of the texts that are read
                index = self.reader.lexicon(revision(self.reader.settings.lexicon)).words
                # not among them, on purpose: the rows in an assignment's `words_joined`, which
                # keep the identity they had before their word was joined to another
                index.require_canonical([*state.words, *state.extra_words], str(self.log))
                self.loaded = state
            return self.loaded

    def tracked_words(self) -> frozenset[str]:
        """The spellings of the words assigned to a lane. They are shown in word blocks only:
        no quiz, which shows a spelling alone, draws them."""
        with self.lock:
            return frozenset(self.spelling(word) for word in self.state.words)

    def spelling(self, word: str) -> str:
        """The dictionary form of a tracked or extra word (the log names it by its distinct
        word's identity): what a card shows."""
        return self.reader.lexicon(revision(self.reader.settings.lexicon)).words.headword(word)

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
        of it, after a reload); a done step when the section has no block (any more).

        A section can have a second block: when the next section was not written yet at its
        block and has been written since (`next_section_arrived`), the reader going on gets
        a block that assigns that section's words, so that they can still be taught before
        they are read, and shows what has fallen due in the wait."""
        path = self.experiment_book(book, chapter)
        if path is None:
            return Step()
        with self.lock:
            state = self.state
            now = self.now()
            existing = state.blocks.get(state.block_of_section.get((book, chapter), ""))
            if existing is not None and not (
                existing.ended and self.next_section_arrived(path, chapter)
            ):
                return self.current_step(existing, now)
            views = self.page_views()
            self.take_readings(views, now)
            self.assign_sections(path, chapter, views, now)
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
            return self.first_items(block, now)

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
            return self.first_items(block, now)

    def answer(
        self, showing_id: str, answer: str, self_grade: str | None, times: ScreenTimes
    ) -> Step:
        """What the reader did on the item on show, and when each screen was shown and
        tapped: the first tap (`answer`: unknown, familiar, guess or known) and, when the
        item has a reveal, the second (`self_grade`: unknown or known). Decides the item
        after the next one and returns the step that shows the next one. An item is answered
        once: a second answer to it (the reply to the first was lost on the way) changes
        nothing and gets the step as it stands. Raises ValueError for an answer to an item
        held ahead, which the page has not shown."""
        with self.lock:
            showing, block = self.showing(showing_id)
            now = self.now()
            records = not showing.done and not block.ended
            if records:
                if showing is not block.on_show():
                    raise ValueError("the item answered is not the one on show")
                check_answer(self.shown_item(showing), answer, self_grade, times)
            with past_the_checks():
                if records:
                    if showing.item == ITEM_CARD:
                        self.finish_card(showing, block, answer, self_grade, times, now)
                    elif showing.item == ITEM_EXTRA:
                        self.finish_extra(showing, block, answer, self_grade, times, now)
                    else:
                        self.finish_probe(showing, answer, times, now)
                    self.after_answer(block, now)
                return self.current_step(block, now)

    def correct(
        self, showing_id: str, field: str, new: str, number: int, corrected_at: str
    ) -> Step:
        """The reader went back and changed one tap of a finished item to `new` (`field`:
        "answer" for the first tap, "self_grade" for the second). `number` tells the
        corrections of one item apart, so one that is sent again is taken once;
        `corrected_at` is the phone's local time. A card is graded again and its review
        computed again (and it is set aside if that makes it a leech); a probe item's logged
        answer changes and nothing else. An item already sent ahead stays what it is. Returns
        the block's step as it stands then. Raises ValueError for a change that cannot be
        made."""
        with self.lock:
            showing, block = self.showing(showing_id)
            correction = Correction(f"{showing.id}-correction-{number}", number, corrected_at)
            if correction.key in showing.corrections:
                with past_the_checks():
                    return self.current_step(block, self.now())
            if not showing.done:
                raise ValueError("the item has not been answered yet")
            if showing.answer_scale != FOUR_BUTTON_SCALE:
                raise ValueError("an item in a format that is no longer shown cannot be changed")
            check_local_time(corrected_at)
            taps = {FIELD_ANSWER: showing.answer, FIELD_SELF_GRADE: showing.self_grade}
            if field not in taps:
                raise ValueError(f"cannot correct field {field!r}")
            old = taps[field]
            if new not in offered_values(field, showing.with_reveal):
                raise ValueError(f"{field} cannot be changed from {old!r} to {new!r}")
            if showing.item == ITEM_CARD and new != old:
                self.check_latest_review(showing)
            with past_the_checks():
                return self.corrected(showing, block, taps, field, old, new, correction)

    def corrected(
        self,
        showing: Showing,
        block: Block,
        taps: dict,
        field: str,
        old: str,
        new: str,
        correction: Correction,
    ) -> Step:
        """`correct` once the change is known to be one that can be made: it is recorded."""
        if new == old:
            return self.current_step(block, self.now())
        taps[field] = new
        tracked = self.state.words.get(showing.word)  # None for an extra item
        review_fields = {}
        if showing.item == ITEM_CARD:
            review_fields = self.review_again(showing, block, taps, field, old, correction)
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
            number=correction.number,
            corrected_at=correction.corrected_at,
            field=field,
            old=old,
            new=new,
            answer_scale=FOUR_BUTTON_SCALE,
            answer=taps[FIELD_ANSWER],
            self_grade=taps[FIELD_SELF_GRADE],
            **review_fields,
        )
        now = self.now()
        if showing.item == ITEM_CARD:
            self.set_aside_if_leech(showing, block, now)
        return self.current_step(block, now)

    def flag(
        self, showing_id: str, flagged: bool, note: str | None, number: int, flagged_at: str
    ) -> None:
        """The reader flagged the item (`flagged`) or took the flag back, with an optional
        `note`, on the item on show or the one answered before it. It is a note for the
        developers: nothing else changes. `number` tells the flags of one item apart, so
        one that is sent again is logged once; `flagged_at` is the phone's local time.
        Raises ValueError for a note that is too long or a time that is not local."""
        with self.lock:
            showing, block = self.showing(showing_id)
            if note is not None and len(note) > FLAG_NOTE_MAX_LENGTH:
                raise ValueError(f"a note has at most {FLAG_NOTE_MAX_LENGTH} characters")
            check_local_time(flagged_at)
            key = f"{showing.id}-flag-{number}"
            if key in self.state.flag_keys:
                return
            self.write(
                events.KIND_ITEM_FLAG,
                self.now(),
                block=block.id,
                showing=showing.id,
                word=showing.word,
                item=showing.item,
                flag=key,
                number=number,
                flagged_at=flagged_at,
                flagged=flagged,
                note=note,
            )

    def leave(self, showing_id: str) -> Step:
        """The reader chose to go on reading, with the item `showing_id` the last on screen
        (on show, or answered while the page waited for the next): the block ends, what is
        left stays due, and the items after that one were never on screen. Raises ValueError
        for an item held ahead, which the page has not shown."""
        with self.lock:
            showing, block = self.showing(showing_id)
            if not block.ended:
                later = block.showings[block.showings.index(showing) + 1 :]
                if showing is block.ahead() or any(other.done for other in later):
                    raise ValueError("the item named is not the last one on screen")
                with past_the_checks():
                    self.end_block(block, END_LEFT, self.now(), last_on_screen=showing)
            return Step()

    def refuse(self, action: str, request: dict, reason: str) -> None:
        """Keep a request the page sent and the block refused (an answer, a correction or
        Later), with the reason, in `refused_word_block_requests.jsonl` beside the log: the
        page drops it and says so, and this is its record. Such a refusal does not happen in
        normal use."""
        entry = {"received": self.now().isoformat(), "action": action, "reason": reason}
        with self.lock:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            append_jsonl(self.log.parent / REFUSED_FILE, {**entry, "request": request})
        print(f"refused a word-block {action}: {reason}", file=sys.stderr)

    # ---- blocks ---------------------------------------------------------------------------

    def experiment_book(self, book: str, chapter: int) -> Path | None:
        """The path of `book` when it is a reader's book of the pipeline (retold or as written)
        that has section `chapter`: the experiment runs in those only."""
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
        """A showing as the page gets it: the word, and the meaning when it has a reveal.
        Raises ValueError for a showing of a format that is no longer shown."""
        if showing.answer_scale != FOUR_BUTTON_SCALE:
            raise ValueError("an item in a format that is no longer shown")
        if not showing.with_reveal:
            return ShownItem(showing.id, self.spelling(showing.word), SCREENS_WITHOUT_REVEAL, None)
        if showing.item == ITEM_EXTRA:
            meaning, dictionary_meaning = self.state.extra_items[showing.id].gloss, None
        else:  # a card: its back is what its line logged, whatever the text ahead is by now
            gloss = self.state.words[showing.word].gloss
            back = showing.card_back
            if back is None:  # shown before backs were logged: the gloss was the back
                meaning, dictionary_meaning = gloss, None
            else:
                from_text = back["source"] != SOURCE_DICTIONARY
                meaning, dictionary_meaning = back["meaning"], gloss if from_text else None
        return ShownItem(
            showing.id,
            self.spelling(showing.word),
            SCREENS_WITH_REVEAL,
            meaning,
            dictionary_meaning,
        )

    def step(self, block: Block) -> Step:
        """The step of an open block with an item on show: that item, what follows it and the
        item finished last before it. `last` is a hint: nothing is decided after a filler on
        show, so the block will end at its answer unless the rule then finds more (after a
        card with nothing decided, the next item is decided at its answer)."""
        on_show, ahead = block.on_show(), block.ahead()
        finished = [earlier for earlier in block.showings if earlier.done]
        previous = None
        if finished:
            last = finished[-1]
            previous = AnsweredItem(self.shown_item(last), last.answer, last.self_grade)
        return Step(
            self.shown_item(on_show),
            self.shown_item(ahead) if ahead else None,
            ahead is None and on_show.item != ITEM_CARD,
            previous,
        )

    def current_step(self, block: Block, now: datetime) -> Step:
        """Where a block stands: the item on show and what follows it (the page was reloaded,
        or the reply that named them was lost on the way). A block with no item on show (one
        of before items were decided ahead) gets its next items now."""
        if block.ended:
            return Step()
        return self.step(block) if block.on_show() else self.first_items(block, now)

    def first_items(self, block: Block, now: datetime) -> Step:
        """Decide the item to show and the one after it, in a block with none on show (a new
        block, or the next item after a card was left to its answer); end the block when
        nothing can be shown."""
        if self.decide(block, now) is None:
            self.end_by_rule(block, now)
            return Step()
        self.decide(block, now)
        return self.step(block)

    def after_answer(self, block: Block, now: datetime) -> None:
        """After the answer to the item on show: decide the item after the next one. With
        nothing decided after the answered item, the rule decides again now: the next item and
        the one after it, or the end of the block."""
        if block.on_show() is not None:
            self.decide(block, now)
        else:
            self.first_items(block, now)

    def end_by_rule(self, block: Block, now: datetime) -> None:
        """End a block that has nothing more to show, saying whether cards were held back."""
        left = cards_left(self.state, block, now, self.settings)
        held_back = any(card["reason"] in LEFT_BY_DECISION for card in left)
        self.end_block(block, END_CARDS_HELD_BACK if held_back else END_EMPTY, now)

    def decide(self, block: Block, now: datetime) -> Showing | None:
        """Draw and log the item to follow the block's last one (`lanes.block.draw_item_after`).
        None when no item is logged: the rule ends the block there (after the item on show, or
        now when none is on show), or, after a card on show, nothing can be decided before its
        answer."""
        draw = draw_item_after(self.state, block, now, self.settings)
        extra = extra_has_reveal = None
        if draw is not None and draw.reason in SHOWN_EXTRA_REASONS:
            drawn = self.draw_extra_item(block)
            if drawn is None:  # no word to fill the wait with: the rule goes on without
                draw = draw_item_after(self.state, block, now, self.settings, False)
            else:
                extra, extra_has_reveal = drawn
        if draw is None or draw.reason is None:
            return None
        item = draw.item
        tracked = self.state.words[item.word] if item else None
        if item is None:
            with_reveal = extra_has_reveal
        else:  # a card always has a reveal, a probe item never
            with_reveal = item.item == ITEM_CARD
        showing_id = uuid4().hex
        self.write(
            events.KIND_ITEM_SHOWN,
            now,
            block=block.id,
            showing=showing_id,
            word=item.word if item else extra["word"],
            item=item.item if item else ITEM_EXTRA,
            answer_scale=FOUR_BUTTON_SCALE,
            with_reveal=with_reveal,
            probe=item.probe if item else False,
            lane=tracked.lane if tracked else None,
            number_in_block=len(block.showings) + 1,
            reason=draw.reason,
            step=draw.step,
            candidates=draw.candidates,
            expected_return_seconds=block.expected_return_seconds,
            **timing_fields(item.timing if item else None),
            memory=tracked.memory.to_dict() if tracked and tracked.memory else None,
            extra=extra,
            card_back=(
                self.card_back(block, tracked).to_dict()
                if item is not None and item.item == ITEM_CARD
                else None
            ),
        )
        return self.state.showings[showing_id]

    def card_back(self, block: Block, word: TrackedWord) -> CardBack:
        """What the back of the word's card shows in `block`: the meaning in context of the
        word's next use in the reading after the block and the written sections after it,
        else that of its last use before that reading, else the gloss of its assignment
        (`app/card_back.py`). The same for every lane: the lane is not looked at."""
        return self.card_backs.back(
            self.reader.books()[block.book],
            word.word,
            word.gloss,
            block.first_section_ahead,
            block.first_eojeol_ahead,
        )

    def draw_extra_item(self, block: Block) -> tuple[dict, bool] | None:
        """The `extra` field of the showing of a new extra item, and whether the item has a
        reveal: a word drawn uniformly, with the block's generator, from the out-of-text
        candidates that are not tracked and were never an extra item (the list at hand: one
        that is being brought up to a new fit or section is not waited for); the reveal is
        drawn with the chance `extra_reveal_share`. None when there is no such word (or no
        learner model to list the candidates with)."""
        state = self.state
        path = self.reader.books()[block.book]
        pool = self.candidates.out_of_text_at_hand(path, set(state.words) | state.extra_words)
        if not pool:
            return None
        generator = block_generator(block)
        index = int(generator.integers(len(pool)))
        share = self.settings.extra_reveal_share
        with_reveal = bool(generator.random() < share)
        chosen = pool[index]
        extra = {
            "word": chosen.word,
            "part_of_speech": chosen.part_of_speech,
            "gloss": chosen.gloss,
            "frequency_rank": chosen.frequency_rank,
            "pool_size": len(pool),
            "pool_index": index,
            "selection_probability": 1.0 / len(pool),
            "with_reveal_probability": share if with_reveal else 1.0 - share,
        }
        return extra, with_reveal

    def end_block(
        self, block: Block, reason: str, now: datetime, last_on_screen: Showing | None = None
    ) -> None:
        """Log the end of a block. The items put on screen are those up to `last_on_screen`
        (by default the item on show, or every item when none is): the items the server
        knows were on screen. The ones after it were held ahead by the page, and what is left
        is counted as if they had never been decided. An item held ahead that the page did
        show, while the answer before it never arrived, counts as not shown."""
        last_on_screen = last_on_screen or block.on_show()
        on_screen = block.showings
        if last_on_screen is not None:
            on_screen = block.showings[: block.showings.index(last_on_screen) + 1]
        shown = replace(block, showings=on_screen)
        self.write(
            events.KIND_BLOCK_END,
            now,
            block=block.id,
            reason=reason,
            elapsed_seconds=(now - block.started).total_seconds(),
            seconds_on_screen=block.seconds_spent(),
            expected_return_seconds=block.expected_return_seconds,
            showings=len(on_screen),
            left=left_over(self.state, shown, now),
            cards_left=cards_left(self.state, shown, now, self.settings),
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
        words = [w.word for w in self.state.words.values() if readings_are_reviews(w)]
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
        answer: str,
        self_grade: str,
        times: ScreenTimes,
        now: datetime,
    ) -> None:
        """Grade a card from its two taps, update the word's memory with the real elapsed
        time and log it: a review, whether it is the word's first showing or a later one.
        The first showing is also written as ordinary vocabulary-quiz evidence (the module
        docstring says why a later one is not, nor the first after a repair). A card failed for the
        `leech_failures_per_block`-th time in the block is set aside."""
        word = self.state.words[showing.word]
        grade = card_grade(answer, self_grade)
        draw = self.fuzz_draw()
        memory, elapsed_days = review(
            word.memory, grade, now, self.settings.desired_retention, draw
        )
        observation = None
        if self.record_evidence is not None and not word.card_answered:
            observation = Observation(
                id=f"{OBSERVATION_SOURCE}-{showing.id}",
                time=now.isoformat(timespec="milliseconds"),
                source=f"{OBSERVATION_SOURCE}/{block.id}",
                kind=KIND_VOCABULARY_ANSWER,
                word=self.spelling(word.word),
                part_of_speech=word.part_of_speech,
                distinct_word=word.word,
                is_real_word=True,
                answer_scale=FOUR_BUTTON_SCALE,
                answer=answer,
                response_ms=times.screens[0].duration_ms,
                purpose=PURPOSE_GENERAL,
                selection=None,  # not a draw from the quiz pool; the lanes log has the draws
                follow_up=FollowUp(PATH_SELF_TEST, 1.0, True, None, self_grade),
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
            answer_scale=FOUR_BUTTON_SCALE,
            answer=answer,
            self_grade=self_grade,
            grade=grade.name,
            probe=showing.probe,
            probe_due=word.probe_due.isoformat(),
            assigned_at=word.assigned_at.isoformat(),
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
        self, showing: Showing, answer: str, times: ScreenTimes, now: datetime
    ) -> None:
        """Log a probe item in full. It never reaches the scheduler or the learner's
        evidence."""
        word = self.state.words[showing.word]
        self.write(
            events.KIND_PROBE_ANSWER,
            now,
            block=showing.block,
            showing=showing.id,
            word=word.word,
            lane=word.lane,
            answer_scale=FOUR_BUTTON_SCALE,
            answer=answer,
            self_grade=None,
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
            observation = extra_observation(
                showing, block, extra, self.spelling(extra.word), answer, self_grade, times, now
            )
            self.record_evidence(observation)
        self.write(
            events.KIND_EXTRA_ANSWER,
            now,
            block=block.id,
            showing=showing.id,
            word=extra.word,
            answer_scale=FOUR_BUTTON_SCALE,
            answer=answer,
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

    def check_latest_review(self, showing: Showing) -> None:
        """Raises ValueError when the card's word was reviewed again since, or its card was
        repaired since: only a word's latest review can be computed again, from the memory its
        line holds."""
        word = self.state.words[showing.word]
        answered_at = datetime.fromisoformat(showing.card_answer["time"])
        if word.repaired_at is not None and word.repaired_at > answered_at:
            raise ValueError("the card was repaired after this answer")
        memory = word.memory
        if memory is None or memory.last_review != answered_at:
            raise ValueError("the word was reviewed again after this card")

    def review_again(
        self,
        showing: Showing,
        block: Block,
        taps: dict[str, str | None],
        field: str,
        old: str,
        correction: Correction,
    ) -> dict:
        """The log fields of a corrected card: its grade from the corrected `taps`, and the
        word's memory as if that grade had been given at the card's own time (the same memory
        before, elapsed time, desired retention and fuzz draw as the review it replaces). The
        change to a card that was written as evidence (the word's first showing) also goes to
        the learner's observation log as a correction of that answer, the way the vocabulary
        quiz records one. Assumes `check_latest_review` passed."""
        word = self.state.words[showing.word]
        card = showing.card_answer
        reviewed_at = datetime.fromisoformat(card["time"])
        before = CardMemory.from_dict(card["memory_before"]) if card["memory_before"] else None
        grade = card_grade(taps[FIELD_ANSWER], taps[FIELD_SELF_GRADE])
        memory, elapsed_days = review(
            before, grade, reviewed_at, card["desired_retention"], card["fuzz_draw"]
        )
        record = self.evidence_correction(
            card["observation"], OBSERVATION_SOURCE, block, correction, field, old, taps[field]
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
            if not view.first_reading:
                continue
            shown = view.shown
            # the distinct word of each content occurrence, as the reading evidence reads it
            alignment = page_alignment(shown, self.reader.units_of_shown_page)
            words = alignment.words
            for occurrence, identity in words.items():
                word = state.words.get(identity)
                if (
                    occurrence in view.counted_words
                    and word is not None
                    and word.pool == POOL_OUT_OF_TEXT
                    and not word.seen_in_text
                    and shown.kinds[occurrence] == KIND_CONTENT
                    and view.completed_at >= word.assigned_at
                ):
                    self.write(
                        events.KIND_OUT_OF_TEXT_WORD_SEEN,
                        now,
                        word=identity,
                        lane=word.lane,
                        book=shown.book,
                        chapter=shown.chapter,
                        page_view=str(shown.page_view),
                        occurrence=occurrence,
                        page_turned=view.completed_at.isoformat(),
                    )
            if not any(
                identity in state.words and readings_are_reviews(state.words[identity])
                for identity in words.values()
            ):
                continue
            for reading in page_reading_reviews(view, alignment):
                word = state.words.get(reading.word)
                if (
                    word is not None
                    and readings_are_reviews(word)
                    and state.meetings_reviewed.isdisjoint(reading.meetings)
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

    def next_section_arrived(self, book_path: Path, chapter: int) -> bool:
        """Whether the section after `chapter` was not ready (not written, or without its
        per-word record) when its words were to be assigned and is ready now."""
        awaited = (book_path.parent.name, chapter + 1) in self.state.sections_awaited
        written = chapter + 1 < len(self.reader.chapters(book_path))
        return awaited and written and self.candidates.has_record(book_path, chapter + 1)

    def assign_sections(
        self, book_path: Path, chapter: int, views: list[PageView], now: datetime
    ) -> None:
        """Assign words for every written section from the one just read (if it has none: the
        experiment's first block, or a section the reader opened without a block before it) up
        to the longest lead after it, each with the sections the reader still reads before it
        (`sections_before`). A section at or before `chapter` or one the reader has already
        been shown a page of has None: no lead is possible. The section right after `chapter`
        not being written yet is logged as skipped; further ones are left for a later block.
        A written section whose text has no per-word record yet offers no words (which word a
        position is, is not settled: `WordCandidates.has_record`): it is logged as skipped,
        whichever section it is, and assigned by a later block once it has its record."""
        book = book_path.parent.name
        written = len(self.reader.chapters(book_path))
        opened = {view.shown.chapter for view in views if view.shown.book == book}
        last = chapter + 1 + max(self.settings.lead_sections)
        for section in range(chapter, last + 1):
            if (book, section) in self.state.assigned_sections:
                continue
            if section >= written:
                if section <= chapter + 1:
                    self.skip_assignment(book, section, SKIPPED_NOT_WRITTEN_YET, now)
                continue
            if not self.candidates.has_record(book_path, section):
                self.skip_assignment(book, section, SKIPPED_NO_WORD_RECORD, now)
                continue
            late = section <= chapter or section in opened
            self.assign_section(book_path, section, None if late else section - chapter - 1, now)

    def skip_assignment(self, book: str, chapter: int, reason: str, now: datetime) -> None:
        self.write(events.KIND_ASSIGNMENT_SKIPPED, now, book=book, chapter=chapter, reason=reason)

    def assign_section(
        self, book_path: Path, chapter: int, sections_before: int | None, now: datetime
    ) -> None:
        book = book_path.parent.name
        # a word that was an extra item is never assigned to a lane
        tracked = set(self.state.words) | self.state.extra_words
        in_text = self.candidates.in_text(book_path, chapter, tracked, sections_before or 0)
        out_of_text = self.candidates.out_of_text(book_path, tracked)
        if in_text is None or out_of_text is None:
            self.skip_assignment(book, chapter, "no_learner_model", now)
            return
        candidates, excluded = in_text
        draw = draw_section(
            candidates, out_of_text, self.settings, self.new_seed(), sections_before
        )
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
            sections_before=sections_before,
            seed=draw.seed,
            settings=self.settings.to_dict(),
            learner_model=learner.fingerprint if learner else None,
            rewrite_run=rewrite_run(book_path),
            **assignment_fields(draw, excluded, now),
        )


def readings_are_reviews(word: TrackedWord) -> bool:
    """Whether a meeting with the word while reading is a review of its card."""
    return word.lane == READING_REVIEW_LANE and not word.card_closed


def extra_observation(
    showing: Showing,
    block: Block,
    extra: ExtraItem,
    spelling: str,
    answer: str,
    self_grade: str | None,
    times: ScreenTimes,
    now: datetime,
) -> Observation:
    """An extra item's answer as a vocabulary-quiz observation: the word was drawn uniformly
    from `pool_size` words, and whether it has a reveal with the chance its showing logged."""
    probability = extra.with_reveal_probability
    if showing.with_reveal:
        follow_up = FollowUp(PATH_SELF_TEST, probability, True, None, self_grade)
    else:
        follow_up = FollowUp.none(probability)
    return Observation(
        id=f"{EXTRA_OBSERVATION_SOURCE}-{showing.id}",
        time=now.isoformat(timespec="milliseconds"),
        source=f"{EXTRA_OBSERVATION_SOURCE}/{block.id}",
        kind=KIND_VOCABULARY_ANSWER,
        word=spelling,
        part_of_speech=extra.part_of_speech,
        distinct_word=extra.word,
        is_real_word=True,
        answer_scale=FOUR_BUTTON_SCALE,
        answer=answer,
        response_ms=times.screens[0].duration_ms,
        purpose=PURPOSE_GENERAL,
        selection=Selection(EXTRA_DESIGN, {"pool_size": extra.pool_size}, 1.0 / extra.pool_size),
        follow_up=follow_up,
        screen_times=times,
    )


def check_answer(item: ShownItem, answer: str, self_grade: str | None, times: ScreenTimes) -> None:
    """Raises ValueError unless the taps fit the item: a first tap on the four buttons, a
    second tap exactly when the item has a reveal, and screen times that list the item's
    screens."""
    if answer not in FOUR_BUTTON_ANSWERS:
        raise ValueError(f"unknown answer {answer!r}")
    if item.screens == SCREENS_WITH_REVEAL:
        if self_grade not in SECOND_TAPS:
            raise ValueError(f"unknown second tap {self_grade!r}")
    elif self_grade is not None:
        raise ValueError("the item has no reveal and takes no second tap")
    shown = tuple(screen.screen for screen in times.screens)
    if shown != item.screens:
        raise ValueError(f"screen times {shown} are not the item's screens")


def offered_values(field: str, with_reveal: bool) -> tuple[str, ...]:
    """What a correction can change `field` of an item to: any of the four answers for the
    first tap; either second tap for an item with a reveal, nothing for one without."""
    if field == FIELD_ANSWER:
        return FOUR_BUTTON_ANSWERS
    return SECOND_TAPS if with_reveal else ()


def screen_time_fields(times: ScreenTimes) -> dict:
    """The log fields for when each screen of an item was shown and tapped, as the phone
    measured it (`learner/screen_times.py`)."""
    return {
        "screens": [
            {**asdict(screen), "actions": [asdict(action) for action in screen.actions]}
            for screen in times.screens
        ],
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
                "first_card": word.first_card,
                "lead_sections": word.lead_sections,
                "first_card_probability": word.first_card_probability,
                "probe_delay_days": word.probe_delay_days,
                "probe_due": (now + timedelta(days=word.probe_delay_days)).isoformat(),
            }
            for word in draw.words
        ],
    }
