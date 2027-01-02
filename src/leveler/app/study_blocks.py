"""The study blocks of a reader: opens one, records what the reader does, decides what comes next.

`StudyBlocks` ties the pure parts (`leveler.study`) to the reader's logs and texts. What the page
calls:

    readiness()   "ready", or why a block cannot be opened yet; starts the preparation
    overview()    the day so far: commitment, seconds done, what is due, the coming days
    start()       opens a block of the length the reader chose; its first item
    current()     the open block as it stands, after a reload
    answer()      an item's taps and screen times; the next item
    correct()     a change of mind about an item answered before
    flag()        a note for the developers
    leave()       the reader stops before the block's end

A word's memory is worked out from the logs each time the numbers are asked for
(`study/word_memory.py`), so nothing the reader did in between has to be taken into a card. One
thing is written down: the forecast each memory starts from, when the reader has seen the word's
answer for the first time (`take_in_first_sights`).

Every reply is a `Step`: the item on show, the one after it when it is decided, and the one before
it. Every line goes through `write` to the study log (`study/state.py`). There is one state, folded
from that log as it grows (`StudyLogs.study`), and the numbers are worked out from it too.

The numbers of a book take up to some minutes the first time. They are made in the background
(`warm_up` at the start of the server and when the home page opens, `readiness` when the book being
read has changed); until then `start` raises `NotReady`. A decision that fails never fails the
request: what the reader did is in the log by then, and the page is told the trouble instead
(`Step.trouble`) and asks again.

A block chooses with one fit of the learner model from its first item to its last (`fit_for`),
whatever is fitted meanwhile. Its end has the model fitted in the background and the numbers made
with it (`refit`), so that the next block opens with both at once.

Clocks: items are dated by the server, readings by the phone.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from threading import Lock, RLock, Thread
from uuid import uuid4

from leveler.app.learner_fits import LearnerFits
from leveler.app.reader import Reader, last_shown
from leveler.app.study_logs import StudyHistory
from leveler.app.study_numbers import StudyNumbers
from leveler.app.word_fronts import WordFronts
from leveler.learner.current_strength import StrengthLearner
from leveler.learner.log_annotations import FIELD_ANSWER, FIELD_SELF_GRADE
from leveler.learner.observations import FOUR_BUTTON_ANSWERS, FOUR_BUTTON_SCALE, SECOND_TAPS
from leveler.learner.quiz_types import SCREENS_WITH_REVEAL, SCREENS_WITHOUT_REVEAL
from leveler.learner.screen_times import ScreenTimes, check_local_time
from leveler.scheduling.card_memory import card_grade
from leveler.scheduling.fsrs7 import Grade
from leveler.stored import append_jsonl
from leveler.study import state as log
from leveler.study.chance_known import recall_now
from leveler.study.checks import MEETINGS_LOGGED
from leveler.study.next_item import (
    ITEM,
    WAIT,
    Decision,
    cards_today,
    coming_days,
    next_item,
)
from leveler.study.settings import SETTINGS_FILE, StoredSettings, StudySettings
from leveler.study.state import (
    ACTION_TEACH,
    ACTION_TEST,
    EVIDENCE_HERE,
    STANDINGS_IN_HAND,
    Block,
    Item,
    StudyState,
    count_lapses,
)
from leveler.study.study_day import study_day
from leveler.study.word_numbers import WordNumbers

REFUSED_FILE = "refused_study_requests.jsonl"  # beside the log
FLAG_NOTE_MAX_LENGTH = 200  # as in the vocabulary quiz
LONGEST_BLOCK_MINUTES = 180.0
BOOKS_KEPT_READY = 2  # as many as `StudyNumbers` keeps the words of

READY = "ready"
PREPARING = "preparing"
NO_BOOK = "no_book"  # nothing was read yet: there is no text to look ahead in
NO_LEARNER_MODEL = "no_learner_model"  # and no evidence about any word

END_LEFT = "left_by_reader"
END_REPLACED = "another_block_started"


class NotReady(Exception):
    """A block cannot be opened now; the message is the readiness."""


class PreparationFailed(RuntimeError):
    """The numbers could not be made; the message names the book and the error."""


class StudyLogUnreadable(RuntimeError):
    """The study log cannot be gone on with. No ValueError: the fault is the server's, so the page
    keeps the request it sent and sends it again."""


class UnknownItem(Exception):
    """No item was shown under this id."""


@dataclass(frozen=True)
class ShownItem:
    """An item as the page gets it. The page is not told what the item is for."""

    id: str
    word: str  # the dictionary form, by which the page looks the word up
    front: str  # what the first screen shows
    marked: tuple[int, int] | None  # the characters of the word in a phrase
    screens: tuple[str, ...]
    meaning: str | None = None  # what the reveal shows; None for a test
    first_meaning: str | None = None  # the first-listed sense, when the front uses another
    phrase_english: str | None = None  # of the whole phrase on the front, when there is one

    def to_dict(self) -> dict:
        follow_up = {
            "screens": list(self.screens),
            "meaning": self.meaning,
            "first_meaning": self.first_meaning,
            "phrase_english": self.phrase_english,
        }
        front = {"text": self.front, "marked": list(self.marked) if self.marked else None}
        return {"showing": self.id, "word": self.word, "front": front, "follow_up": follow_up}


@dataclass(frozen=True)
class Step:
    """Where a block stands. `item` None: it is over. With neither `next_item` nor `last` the next
    item is decided when the answer arrives. `preparing`: the block goes on, but the numbers to
    decide with are being made (after a restart, or when the texts changed), or the decision
    failed (`trouble`): ask `current` again in a moment."""

    item: ShownItem | None = None
    next_item: ShownItem | None = None
    last: bool = False
    previous: tuple[ShownItem, str, str | None] | None = None  # the item before, and its taps
    progress: dict | None = None  # seconds: of the block and of the day
    preparing: bool = False
    end_reason: str | None = None  # of a block that is over, as logged
    trouble: str | None = None  # why nothing could be decided, when that is an error

    def to_dict(self) -> dict:
        previous = None
        if self.previous is not None:
            item, answer, self_grade = self.previous
            responses = {"answer": answer, "self_grade": self_grade}
            previous = {"item": item.to_dict(), "responses": responses}
        return {
            "done": self.item is None and not self.preparing,
            "preparing": self.preparing,
            "end_reason": self.end_reason,
            "trouble": self.trouble,
            "item": self.item.to_dict() if self.item else None,
            "next": self.next_item.to_dict() if self.next_item else None,
            "last": self.last,
            "previous": previous,
            "progress": self.progress,
        }


class StudyBlocks:
    def __init__(
        self,
        reader: Reader,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        new_seed: Callable[[], int] = lambda: secrets.randbits(64),
        in_background: Callable[[Callable[[], None]], None] = lambda work: Thread(
            target=work, daemon=True
        ).start(),
    ) -> None:
        self.reader = reader
        self.log = reader.study_log
        self.settings = StoredSettings(self.log.parent / SETTINGS_FILE)
        self.numbers = StudyNumbers(reader)
        self.fronts = WordFronts(reader)
        self.fits = LearnerFits(reader.settings.cache_dir)
        self.chosen_with: StrengthLearner | None = None  # the fit of the latest item shown
        self.now = now
        self.new_seed = new_seed
        self.in_background = in_background
        self.lock = RLock()
        self.checked: StudyHistory | None = None  # the last one `state` found fit to go on with
        self.ready_lock = Lock()
        # what the numbers at hand were made for, the latest last: book and stamps of its texts
        self.ready_for: list[tuple] = []
        self.preparing_for: tuple | None = None
        self.failure: tuple[tuple, Exception] | None = None  # and what it was preparing
        self.trouble: str | None = None  # what the latest decision failed on

    @property
    def state(self) -> StudyState:
        """The state as the study log says it now. After anything but added lines (`FoldedLog`) it
        is another object, and so are its blocks and items. Raises `StudyLogUnreadable` for a log
        with a line that cannot be read or taken in, or that is not fit to go on with."""
        with self.lock:
            try:
                history = self.numbers.logs.study.current()
                if history is not self.checked:
                    self.check(history)
                    self.checked = history
            except Exception as error:
                message = f"{self.log} cannot be used ({type(error).__name__}: {error})"
                logging.getLogger(__name__).error("study blocks: %s", message)
                raise StudyLogUnreadable(message) from error
            return history.state

    def check(self, history: StudyHistory) -> None:
        """Raises for a log that was read but must not be gone on with."""
        self.reader.require_earlier_log_gone(history.lines)
        state = history.state
        words = [*state.cards, *state.tests, *state.closed]
        self.fronts.index.require_canonical(words, str(self.log))

    def write(self, kind: str, time: datetime, **fields) -> None:
        """Take one line into the state and append it to the log: a line the state refuses never
        reaches the file. After any failure the state is read again from the file."""
        line = {"id": uuid4().hex, "kind": kind, "time": time.isoformat(), **fields}
        with self.lock:
            _ = self.state  # raises for a log that must not be gone on with
            self.log.parent.mkdir(parents=True, exist_ok=True)
            self.numbers.logs.study.append(line)

    # ---- readiness ------------------------------------------------------------------------------

    def book_being_read(self) -> str | None:
        """The book whose page was shown last, of those that are in the library."""
        books = self.reader.books()
        shown = {book: at for book, at in last_shown(self.reader).items() if book in books}
        return max(shown, key=shown.get, default=None)

    def warm_up(self) -> None:
        """Prepare the numbers in the background, so that the first block opens at once. Does
        nothing where the app prepares nothing by itself (`prepare_plans_on_startup`)."""
        if self.reader.settings.prepare_plans_on_startup:
            self.in_background(self._warm_up)

    def _warm_up(self) -> None:
        try:
            self.readiness()
        except PreparationFailed:  # logged when it failed; the page of the blocks says so
            logging.getLogger(__name__).warning("study blocks: preparing the numbers again")

    def readiness(self) -> str:
        """Whether a block can be opened. When the numbers for the book being read, as its texts
        stand, are not at hand, this starts making them and says `PREPARING`. Raises
        `PreparationFailed` once after a preparation that failed; the next call tries again."""
        book = self.book_being_read()
        return NO_BOOK if book is None else self.readiness_for(book)

    def readiness_for(self, book: str) -> str:
        """`readiness` of one book: that of an open block need not be the one read since."""
        path = self.reader.books()[book]
        samples = self.numbers.future.sample_books(path)
        needed = (book, *(self.numbers.future.stamp(p) for p in (path, *samples)))
        with self.ready_lock:
            if needed in self.ready_for:
                return READY if self.reader.last_learner is not None else NO_LEARNER_MODEL
            if self.failure is not None and self.failure[0] == needed:
                failure, self.failure = self.failure[1], None
                cause = f"{type(failure).__name__}: {failure}"
                raise PreparationFailed(
                    f"the numbers for {book} could not be made ({cause})"
                ) from failure
            if self.preparing_for == needed:
                return PREPARING
            self.preparing_for = needed
        self.in_background(lambda: self._prepare(book, needed))
        with self.ready_lock:
            return READY if needed in self.ready_for else PREPARING

    def _prepare(self, book: str, needed: tuple) -> None:
        try:
            self.make_numbers(book)
        except Exception as error:
            logging.getLogger(__name__).exception("study blocks: no numbers for %s", book)
            with self.ready_lock:
                self.failure, self.preparing_for = (needed, error), None
            return
        with self.ready_lock:
            self.ready_for = [*self.ready_for, needed][-BOOKS_KEPT_READY:]
            self.preparing_for = self.failure = None

    def make_numbers(self, book: str) -> None:
        """Work out what a decision for a reader of `book` needs, so that the next one finds it:
        with the fit of the open block, else with the one at hand."""
        if self.reader.learner_at_hand() is None:
            return
        settings = self.settings.load()
        self.numbers.logs.memories(self.now())  # the slow part, outside the lock
        with self.lock:
            now = self.now()  # after every line a request wrote in the meantime
            fitted = self.fit_for(self.state.open_block())
            self.take_in_first_sights(now, fitted)
            cards = list(self.state.cards.values())
        # no zone is at hand here, and nothing that is kept depends on it
        numbers = self.numbers.at(book, now, "UTC", settings, fitted)
        self.fronts.can_be_asked(numbers, settings)
        if cards:
            coming_days(cards, numbers, now, "UTC", settings)

    def refit(self) -> None:
        """Fit the learner model on the evidence there is now (nothing is fitted when there is none
        since the last fit) and make the numbers with it. One job, so that the numbers are never
        made before the fit they are for. When it fails, the model at hand stays."""
        self.reader.learner()
        book = self.book_being_read()
        if book is not None:
            self.make_numbers(book)

    def fit_for(self, block: Block | None) -> StrengthLearner | None:
        """The learner model that `block` chooses with: the one its items so far were chosen with,
        also after a newer fit or a restart; the model at hand before its first item, without a
        block, and when the block's fit is not kept any more."""
        at_hand = self.reader.learner_at_hand()
        if block is None or not block.items or at_hand is None:
            return at_hand
        fingerprint = block.items[-1].shown["model"]["fit"]
        for fitted in (self.chosen_with, at_hand):
            if fitted is not None and fitted.fingerprint == fingerprint:
                return fitted
        reason = "is not kept"
        try:
            self.chosen_with = self.fits.load(fingerprint, at_hand.source)
        except ValueError as error:  # made by code with other parameters
            self.chosen_with, reason = None, f"cannot be used: {error}"
        if self.chosen_with is None:
            logging.getLogger(__name__).warning(
                "study blocks: the fit of block %s %s; it goes on with the one at hand",
                block.id,
                reason,
            )
        return self.chosen_with or at_hand

    def numbers_now(
        self,
        book: str,
        now: datetime,
        time_zone: str,
        settings: StudySettings,
        block: Block | None = None,
    ) -> WordNumbers:
        """The numbers to decide with (in `block`, when it is open already), after taking in what
        the reader saw since."""
        fitted = self.fit_for(block)
        self.take_in_first_sights(now, fitted)
        numbers = self.numbers.at(book, now, time_zone, settings, fitted)
        if numbers is None:
            raise NotReady(NO_LEARNER_MODEL)
        return numbers

    def take_in_first_sights(self, now: datetime, fitted: StrengthLearner | None) -> None:
        """Log the forecast that the memory of each word starts from whose answer the reader saw for
        the first time, in whatever log that is: the learner model's, with the parameters of
        `fitted`, on the evidence from before that moment. When an earlier sight turns up later, or
        the first one is undone, the word gets another line for the sight that is its first now.
        Call it with the lock held and a `now` taken under it."""
        if fitted is None:
            return
        for sight, read_without_lookup in self.numbers.first_sights(now, fitted):
            if (sight.word, sight.id) in self.state.first_sights:
                continue  # in a line dated after `now`: the clock was set back
            self.write(
                log.KIND_FIRST_SIGHT,
                now,
                word=sight.word,
                event=sight.id,
                source=sight.source,
                seen_at=sight.at.isoformat(),
                grade=sight.grade.name,
                read_without_lookup=read_without_lookup,
                fit=fitted.fingerprint,
            )

    # ---- what the page asks ---------------------------------------------------------------------

    def overview(self, time_zone: str) -> dict:
        """The day so far, for the page a block is opened from. Seconds are counted seconds; the
        forecasts are None until the numbers are ready."""
        readiness = self.readiness()
        with self.lock:
            now, settings, state = self.now(), self.settings.load(), self.state
            block = state.open_block()
            overview = {
                "readiness": readiness,
                "commitment_seconds": settings.daily_commitment_seconds,
                "done_today_seconds": state.seconds_on(study_day(now, time_zone)),
                "open_block": None
                if block is None
                else {
                    "block_seconds": block.seconds_spent(),
                    "chosen_seconds": block.chosen_seconds,
                },
                "cards": len(state.cards),
                "due_today": None,
                "due_today_seconds": None,
                "coming_days_seconds": None,
            }
            if readiness == READY:
                numbers = self.numbers_now(self.book_being_read(), now, time_zone, settings)
                today = cards_today(state, numbers, now, time_zone, settings)
                ahead = coming_days(state.cards.values(), numbers, now, time_zone, settings)
                overview |= {
                    "due_today": len(today.due) + len(today.repeats),
                    "due_today_seconds": today.due_seconds + today.repeat_seconds,
                    "coming_days_seconds": ahead.tolist(),
                }
            return overview

    def start(self, minutes: float, time_zone: str) -> Step:
        """Open a block of `minutes`, after ending one that is still open. Raises `NotReady` while
        the numbers are being made and ValueError for a length that cannot be."""
        if not 0 < minutes <= LONGEST_BLOCK_MINUTES:
            raise ValueError(f"a block takes up to {LONGEST_BLOCK_MINUTES:g} minutes: {minutes!r}")
        readiness = self.readiness()
        if readiness != READY:
            raise NotReady(readiness)
        with self.lock:
            now, settings, state = self.now(), self.settings.load(), self.state
            today = study_day(now, time_zone)
            for other in state.blocks.values():
                if not other.ended:
                    self.end(other, END_REPLACED, now)
            book = self.book_being_read()
            numbers = self.numbers_now(book, now, time_zone, settings)
            due = cards_today(state, numbers, now, time_zone, settings)
            block_id = uuid4().hex
            self.write(
                log.KIND_BLOCK_START,
                now,
                block=block_id,
                book=book,
                place=list(numbers.place),
                chosen_seconds=60.0 * minutes,
                time_zone=time_zone,
                seed=str(self.new_seed()),
                settings=settings.to_dict(),
                done_today_seconds=state.seconds_on(today),
                due_today=len(due.due) + len(due.repeats),
                due_today_seconds=due.due_seconds + due.repeat_seconds,
                coming_days_seconds=coming_days(
                    state.cards.values(), numbers, now, time_zone, settings
                ).tolist(),
                expected_seconds=asdict(numbers.seconds),
            )
            block = self.state.blocks[block_id]
            self.go_on(block, now, numbers)
            return self.step(block)

    def current(self) -> Step:
        """The open block as it stands; a step without an item when none is open."""
        with self.lock:
            block, now = self.state.open_block(), self.now()
            if block is None:
                return Step()
            if block.on_show() is None:  # the server stopped between an answer and the decision
                self.go_on(block, now)
            return self.step(block)

    def answer(self, item_id: str, answer: str, self_grade: str | None, times: ScreenTimes) -> Step:
        """The taps on the item on show: the first, and for an item with a reveal the second. An
        item is answered once: the same taps sent again change nothing. The answer is in the log
        before anything is decided, so it is kept also when the numbers are not ready. Raises
        ValueError for an answer that is not taken: taps that do not fit the item, an item that is
        not on show, one answered with other taps, and one whose block is over."""
        with self.lock:
            item, block = self.item(item_id)
            if item.done:
                # as first given: the reader may have changed them since
                given = item.answer_line
                if (answer, self_grade) != (given["answer"], given["self_grade"]):
                    raise ValueError("the word was answered already, in another tab or window")
                return self.step(block) if block.ended else self.current()
            if block.ended:
                raise ValueError("the block was ended before this answer, in another tab or window")
            if item is not block.on_show():
                raise ValueError("the item answered is not the one on show")
            check_taps(item, answer, self_grade, times)
            now = self.now()
            self.record_answer(item, block, answer, self_grade, times, now)
            self.go_on(block, now)
            return self.step(block)

    def correct(self, item_id: str, field: str, new: str, number: int, corrected_at: str) -> Step:
        """The reader changed one tap (`field`: "answer" or "self_grade") of an answered item.
        `number` tells the corrections of one item apart, so that one sent twice is taken once;
        `corrected_at`: the phone's local time. The word's memory follows. An item decided already
        stays. Raises ValueError for a change that cannot be made."""
        with self.lock:
            item, block = self.item(item_id)
            key = f"{item.id}-correction-{number}"
            if key in item.corrections:
                return self.step(block)
            check_local_time(corrected_at)
            taps = {FIELD_ANSWER: item.answer, FIELD_SELF_GRADE: item.self_grade}
            offered = {
                FIELD_ANSWER: FOUR_BUTTON_ANSWERS,
                FIELD_SELF_GRADE: SECOND_TAPS if item.with_reveal else (),
            }
            if not item.done or item.answer_line["answer_scale"] != FOUR_BUTTON_SCALE:
                raise ValueError("the item has no answer that can be changed")
            if new not in offered.get(field, ()):
                raise ValueError(f"{field!r} cannot be changed to {new!r}")
            old = taps[field]
            if new == old:
                return self.step(block)
            taps[field] = new
            result = {}
            if item.action == ACTION_TEST:
                if item.word in self.state.cards:
                    raise ValueError("the word has a card since this test")
            else:
                result = self.graded_again(item, taps)
            self.write(
                log.KIND_ANSWER_CORRECTION,
                self.now(),
                block=block.id,
                item=item.id,
                word=item.word,
                action=item.action,
                correction=key,
                corrected_at=corrected_at,
                field=field,
                old=old,
                new=new,
                **taps,
                **result,
            )
            return self.step(block)

    def change_settings(self, values: dict) -> StudySettings:
        """Set `values`; they count from the next block on. Raises ValueError for one that cannot
        be."""
        with self.lock:
            return self.settings.change(values)

    def words_in_study(self) -> frozenset[str]:
        """The spellings the blocks have in hand, which the vocabulary quiz leaves alone: of words
        with a card, waiting to be taught, held back or due for a second test, and of closed ones.
        A word that rests after a pass may be asked: that is evidence about it and nothing more."""
        with self.lock:
            now, settings, state = self.now(), self.settings.load(), self.state
            words = [
                word
                for word in state.words_with_a_past()
                if state.standing(word, now, settings).kind in STANDINGS_IN_HAND
            ]
        return frozenset(self.fronts.index.headword(word) for word in words)

    def flag(
        self, item_id: str, flagged: bool, note: str | None, number: int, flagged_at: str
    ) -> None:
        """A note for the developers that an item seems odd, or that it does not after all."""
        with self.lock:
            item, block = self.item(item_id)
            if note is not None and len(note) > FLAG_NOTE_MAX_LENGTH:
                raise ValueError(f"a note has at most {FLAG_NOTE_MAX_LENGTH} characters")
            check_local_time(flagged_at)
            key = f"{item.id}-flag-{number}"
            if key not in self.state.flag_keys:
                self.write(
                    log.KIND_ITEM_FLAG,
                    self.now(),
                    block=block.id,
                    item=item.id,
                    word=item.word,
                    flag=key,
                    flagged_at=flagged_at,
                    flagged=flagged,
                    note=note,
                )

    def leave(self, item_id: str, answered: bool) -> Step:
        """The reader stops, with the item `item_id` the last on screen; `answered`: they had
        answered it there and nothing followed yet. Raises ValueError when the block has gone on
        elsewhere: a page that is behind must not withdraw the item another one shows."""
        with self.lock:
            item, block = self.item(item_id)
            if not block.ended:
                if item.done and not answered:
                    raise ValueError(
                        "the block went on in another tab or window, and is still open"
                    )
                later = block.items[block.items.index(item) + 1 :]
                if item is block.ahead() or any(other.done for other in later):
                    raise ValueError("the item named is not the last one on screen")
                self.end(block, END_LEFT, self.now(), item)
            return self.step(block)

    def refuse(self, action: str, request: dict, reason: str) -> None:
        """Keep a request that was refused, with the reason: the page drops it."""
        entry = {"received": self.now().isoformat(), "action": action, "reason": reason}
        with self.lock:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            append_jsonl(self.log.parent / REFUSED_FILE, {**entry, "request": request})

    # ---- the block ------------------------------------------------------------------------------

    def item(self, item_id: str) -> tuple[Item, Block]:
        state = self.state
        item = state.items.get(item_id)
        if item is None:
            raise UnknownItem(item_id)
        return item, state.blocks[item.block]

    def go_on(self, block: Block, now: datetime, numbers: WordNumbers | None = None) -> None:
        """Decide what can be decided now: the item to show if none is, and the one after it; or
        end the block. Nothing while the numbers are being made: no request waits for them. An
        error is logged and kept as the trouble the page is told of: the answer before it is taken,
        and a failed request would have the page send that again without end. `numbers`: the block's
        at `now`, when they are at hand."""
        self.trouble = None
        try:
            self.decide(block, now, numbers)
        except Exception as error:
            logging.getLogger(__name__).exception("study blocks: no decision in %s", block.id)
            self.trouble = (
                str(error)
                if isinstance(error, PreparationFailed)
                else f"{type(error).__name__}: {error}"
            )

    def decide(self, block: Block, now: datetime, numbers: WordNumbers | None) -> None:
        settings = block.settings
        if self.readiness_for(block.book) == PREPARING:
            return
        # once for both items: that an item was decided says nothing about any word
        numbers = numbers or self.numbers_now(block.book, now, block.time_zone, settings, block)
        asked = self.fronts.can_be_asked(numbers, settings)
        # looked up each time: the log may have been read again
        while (block := self.state.blocks[block.id]).ahead() is None:
            decision = next_item(self.state, block, numbers, asked, now, settings)
            if decision.kind == ITEM:
                self.show(block, decision, numbers, now)
            elif decision.kind == WAIT or block.on_show() is not None:
                return  # the end is decided at the answer to the item on show
            else:
                self.end(block, decision.reason, now, seen=decision.seen)
                return

    def show(self, block: Block, decision: Decision, numbers: WordNumbers, now: datetime) -> None:
        """Log an item with everything it was chosen from."""
        word, row = decision.word, numbers.rows[decision.word]
        self.fits.keep(numbers.fitted)
        self.chosen_with = numbers.fitted
        card, memory = self.state.cards.get(word), numbers.memories.get(word)
        value = {
            ACTION_TEST: numbers.test,
            ACTION_TEACH: numbers.teaching,
            log.ACTION_REVIEW: numbers.review,
        }[decision.action]
        gloss = card.gloss if card else self.fronts.meaning(word)
        part_of_speech = card.part_of_speech if card else self.fronts.part_of_speech(word)
        front = self.fronts.front(word, decision.action, self.state, block, numbers, block.settings)
        back = None
        if decision.action != ACTION_TEST:
            back = self.fronts.back(word, front, gloss)
        chance_known = float(numbers.chance_known[row])
        if decision.action == log.ACTION_REVIEW:  # the recall its gain and seconds are made from
            chance_known = recall_now(memory, numbers.at)
        forecast = {
            "chance_known": chance_known,
            "gain": float(value.gain[row]),
            "seconds": float(value.seconds[row]),
            "per_second": float(value.per_second[row]),
            "next_meetings": numbers.next_meetings(word, MEETINGS_LOGGED),
            "uses_per_eojeol_outside": float(numbers.general_rate[row]),
        }
        if memory is None:
            forecast["read_without_lookup"] = float(numbers.read_without_lookup[row])
        self.write(
            log.KIND_ITEM_SHOWN,
            now,
            block=block.id,
            item=uuid4().hex,
            number=len(block.items) + 1,
            action=decision.action,
            word=word,
            part_of_speech=part_of_speech,
            gloss=gloss,
            front=front,
            back=back,
            with_reveal=decision.action != ACTION_TEST,
            answer_scale=FOUR_BUTTON_SCALE,
            reason=decision.reason,
            chance=decision.chance,
            rule_chance=decision.rule_chance,
            by_random_part=decision.by_random_part,
            hold_back=decision.hold_back,
            forecast=forecast,
            seen=decision.seen,
            memory=numbers.schedule.get(word, memory).to_dict() if memory else None,
            model={
                "fit": numbers.fitted.fingerprint,
                "learner": numbers.learner.fingerprint,
                "texts": numbers.texts,
                "tables": self.fronts.tables(),
            },
        )

    def end(
        self,
        block: Block,
        reason: str,
        now: datetime,
        last_on_screen: Item | None = None,
        seen: dict | None = None,
    ) -> None:
        """End a block. Its items up to `last_on_screen` (default: the one on show, or every item)
        were on screen; one after that was held by the page and never shown. `seen`: what the rule
        that ended it saw. Every end of a block comes here, and has `refit` run in the
        background."""
        last_on_screen = last_on_screen or block.on_show()
        shown = len(block.items)
        if last_on_screen is not None:
            shown = block.items.index(last_on_screen) + 1
        counts = {action: 0 for action in (ACTION_TEST, ACTION_TEACH, log.ACTION_REVIEW)}
        for item in block.items:
            counts[item.action] += item.done
        self.write(
            log.KIND_BLOCK_END,
            now,
            block=block.id,
            reason=reason,
            seen=seen,
            items=shown,
            answered=counts,
            chosen_seconds=block.chosen_seconds,
            seconds=block.seconds_spent(),
            elapsed_seconds=(now - block.started).total_seconds(),
        )
        self.reader.background.submit("after a study block", self.refit)

    def step(self, block: Block) -> Step:
        block = self.state.blocks[block.id]  # read again if a line could not be written
        done = block.seconds_spent()
        progress = {
            "block_seconds": done,
            "chosen_seconds": block.chosen_seconds,
            "today_seconds": self.state.seconds_on(study_day(self.now(), block.time_zone)),
            "commitment_seconds": block.settings.daily_commitment_seconds,
        }
        answered = [item for item in block.items if item.done]
        previous = None
        if answered:
            last = answered[-1]
            previous = (self.shown_item(last), last.answer, last.self_grade)
        on_show = None if block.ended else block.on_show()
        if on_show is None:
            return Step(
                previous=previous,
                progress=progress,
                preparing=not block.ended,
                end_reason=block.end_reason,
                trouble=None if block.ended else self.trouble,
            )
        ahead = block.ahead()
        expected = block.start["expected_seconds"]
        takes = expected["test" if on_show.action == ACTION_TEST else "card_showing"]
        ends = ahead is None and done + takes >= block.chosen_seconds
        next_item_shown = self.shown_item(ahead) if ahead else None
        return Step(self.shown_item(on_show), next_item_shown, ends, previous, progress)

    def shown_item(self, item: Item) -> ShownItem:
        front, back = item.shown["front"], item.shown["back"]
        marked = tuple(front["marked"]) if front["marked"] else None
        shown = (item.id, self.fronts.spelling(item.word), front["text"], marked)
        if not item.with_reveal:
            return ShownItem(*shown, SCREENS_WITHOUT_REVEAL)
        first = back["first_sense"]["meaning"] if back["first_sense"] else None
        # a back logged before phrases had English has no such field, and showed none
        english = back.get("phrase_english")
        return ShownItem(*shown, SCREENS_WITH_REVEAL, back["meaning"], first, english)

    # ---- answers --------------------------------------------------------------------------------

    def record_answer(
        self,
        item: Item,
        block: Block,
        answer: str,
        self_grade: str | None,
        times: ScreenTimes,
        now: datetime,
    ) -> None:
        fields = {
            "block": block.id,
            "item": item.id,
            "word": item.word,
            "action": item.action,
            "front": item.shown["front"],
            "answer_scale": FOUR_BUTTON_SCALE,
            "answer": answer,
            "self_grade": self_grade,
            # a test and a word's first card are what the learner model learns from
            "evidence_in": None if item.action == log.ACTION_REVIEW else EVIDENCE_HERE,
            **asdict(times),
        }
        if item.action != ACTION_TEST:
            fields |= self.graded(item, answer, self_grade, study_day(now, times.time_zone))
        self.write(log.KIND_ANSWER, now, **fields)

    def graded(self, item: Item, answer: str, self_grade: str, day: date) -> dict:
        """The log fields of a card's answer, the latest of its card: the grade, and what the leech
        rule says."""
        grade = card_grade(answer, self_grade)
        leech_lapses = self.state.blocks[item.block].settings.leech_lapses
        return {"grade": grade.name, **self.lapses(item, grade, day, leech_lapses)}

    def lapses(self, item: Item, grade: Grade, day: date, leech_lapses: int) -> dict:
        """The leech rule: the card's failed reviews with this answer, its latest, among them, and
        whether that drops it. Only a failed review can: a card with many of them stays when the
        limit was lowered since."""
        lapses, one_more = 0, False
        if item.action != ACTION_TEACH:
            card = self.state.cards.get(item.word) or self.state.dropped[item.word][0]
            earlier = card.results[:-1] if card.answers[-1] is item else card.results
            lapses = count_lapses([*earlier, (day, grade)])
            one_more = lapses > count_lapses(earlier)
        return {"lapses": lapses, "dropped": one_more and lapses >= leech_lapses}

    def graded_again(self, item: Item, taps: dict) -> dict:
        """The log fields of a corrected card: as if the taps had been these from the start. Raises
        ValueError unless it is the card's latest answer: the ones after it were chosen by it, and
        the lapses are counted at the latest."""
        state = self.state
        dropped = state.dropped.get(item.word)
        card = state.cards.get(item.word) or (dropped[0] if dropped else None)
        if (
            card is None
            or card.answers[-1] is not item
            or item.answer_line["evidence_in"] == log.EVIDENCE_IN_QUIZ_LOG
        ):
            raise ValueError("something happened to the card after this answer")
        return self.graded(item, taps[FIELD_ANSWER], taps[FIELD_SELF_GRADE], item.study_day)


def check_taps(item: Item, answer: str, self_grade: str | None, times: ScreenTimes) -> None:
    """Raises ValueError unless the taps and the screens are those of the item."""
    if answer not in FOUR_BUTTON_ANSWERS:
        raise ValueError(f"unknown answer {answer!r}")
    if item.with_reveal and self_grade not in SECOND_TAPS:
        raise ValueError(f"unknown second tap {self_grade!r}")
    if not item.with_reveal and self_grade is not None:
        raise ValueError("the item has no reveal and takes no second tap")
    screens = SCREENS_WITH_REVEAL if item.with_reveal else SCREENS_WITHOUT_REVEAL
    shown = tuple(screen.screen for screen in times.screens)
    if shown != screens:
        raise ValueError(f"screen times {shown} are not the item's screens")
