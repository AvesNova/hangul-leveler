"""The word block between reading sections: cards and probes of the five-lane experiment.

One `WordBlocks` per reading log (real reading, and the dev view with a log of its own). It
ties the experiment's pure parts (`leveler.lanes`) to the reader: when a section's last page
is turned and its comprehension quiz is done, `start` feeds the readings logged since the
last block to the scheduler (lane C), assigns words for the sections that have none yet, and
opens a block; `answer` and `grade` record what the reader did and return the next screen.
Every decision is made here and written to the append-only log `word_lanes.jsonl` next to
the reading log; nothing about lanes, buckets, timing or probes reaches the page.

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
from leveler.books.rewritten import REWRITE_FILE, rewrite_source, section_quiz
from leveler.lanes import state as events
from leveler.lanes.assignment import SectionDraw, draw_section
from leveler.lanes.block import budget_is_spent, draw_next_item, left_over
from leveler.lanes.memory import READING_GRADES, card_grade, fuzz_delta, review
from leveler.lanes.reading_reviews import (
    ReadingReview,
    page_reading_reviews,
    section_reading_seconds,
)
from leveler.lanes.settings import POOL_OUT_OF_TEXT, READING_REVIEW_LANE, LaneSettings
from leveler.lanes.state import ITEM_CARD, Block, LaneState, Showing
from leveler.learner.observations import (
    ANSWERS,
    KIND_VOCABULARY_ANSWER,
    PATH_SELF_TEST,
    PURPOSE_GENERAL,
    FollowUp,
    Observation,
    self_grades_for,
)
from leveler.learner.quiz_session import QuizBank
from leveler.learner.quiz_types import SCREEN_ANSWER, SCREEN_REVEAL, SCREEN_SELF_GRADE
from leveler.learner.reading_events import read_reading_events
from leveler.learner.reading_evidence import PageView, page_views
from leveler.learner.screen_times import ScreenTime, ScreenTimes
from leveler.text.tags import KIND_CONTENT

LOG_FILE = "word_lanes.jsonl"
OBSERVATION_SOURCE = "word-block"

SCREEN_ASK = "ask"  # the word alone, with the three answers
SCREEN_SHOW = "show"  # the meaning, with the two self-grades
SCREEN_DONE = "done"  # the block is over: the reader goes on to the next section

END_EMPTY = "nothing_left"
END_BUDGET = "time_budget_spent"
END_LEFT = "left_by_reader"
END_REPLACED = "another_block_started"


class UnknownShowing(Exception):
    """No item was shown under this id."""


@dataclass(frozen=True)
class TapTime:
    """When a screen was shown and tapped, as the phone measured it (`screen_times.py`)."""

    shown_at: str
    answered_at: str
    duration_ms: int
    time_zone: str


@dataclass(frozen=True)
class Step:
    """What the page shows next. Only these fields ever reach a template."""

    screen: str
    showing: str | None = None
    word: str | None = None
    meaning: str | None = None
    grades: tuple[str, str] | None = None  # the two self-grade buttons, positive first


class WordBlocks:
    """The word blocks of one reading log. `record_evidence` writes a card answer into the
    learner's observation log (None: the dev view, whose answers are no evidence)."""

    def __init__(
        self,
        reader: Reader,
        reading_log: ReadingLog,
        bank: Callable[[], QuizBank],
        record_evidence: Callable[[Observation], None] | None,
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

    # ---- the three things the page can do -------------------------------------------------

    def start(self, book: str, chapter: int) -> Step:
        """The first screen of the block after section `chapter` of `book` (or of what is left
        of it, after a reload); `SCREEN_DONE` when the section has no block (any more)."""
        path = self.reader.books().get(book)
        if path is None or rewrite_source(path) is None:
            return Step(SCREEN_DONE)  # the experiment runs in rewritten books only
        if not 0 <= chapter < len(self.reader.chapters(path)):
            return Step(SCREEN_DONE)
        with self.lock:
            state = self.state
            now = self.now()
            existing = state.blocks.get(state.block_of_section.get((book, chapter), ""))
            if existing is not None:
                return Step(SCREEN_DONE) if existing.ended else self.resume(existing, now)
            for other in state.blocks.values():
                if not other.ended:
                    self.end_block(other, END_REPLACED, now)
            views = self.page_views()
            self.take_readings(views, now)
            self.assign_sections(path, chapter, now)
            seconds = section_reading_seconds(
                views, book, chapter, self.settings.longest_counted_page_seconds
            )
            budget = self.settings.block_share_of_reading_time * seconds
            block_id = uuid4().hex
            self.write(
                events.KIND_BLOCK_START,
                now,
                block=block_id,
                book=book,
                chapter=chapter,
                reading_seconds=seconds,
                budget_seconds=budget if seconds > 0 else self.settings.fallback_block_seconds,
                budget_from="page_times" if seconds > 0 else "fallback",
                seed=str(self.new_seed()),
                settings=self.settings.to_dict(),
            )
            return self.next_step(state.blocks[block_id], now)

    def answer(self, showing_id: str, answer: str, tap: TapTime) -> Step:
        """The reader's first answer (know, familiar or new) to the item on screen."""
        if answer not in ANSWERS:
            raise ValueError(f"unknown answer {answer!r}")
        with self.lock:
            showing, block = self.showing(showing_id)
            now = self.now()
            if showing.done or block.ended:
                return self.next_step(block, now)
            word = self.state.words[showing.word]
            if showing.first_answer is None:
                self.write(
                    events.KIND_FIRST_ANSWER,
                    now,
                    block=block.id,
                    showing=showing.id,
                    word=word.word,
                    answer=answer,
                    tap=asdict(tap),
                )
            if showing.item == ITEM_CARD or word.probe_verified:
                return self.show_step(showing)
            self.finish_probe(showing, None, None, now)
            return self.next_step(block, now)

    def grade(self, showing_id: str, self_grade: str, tap: TapTime) -> Step:
        """The reader's self-grade after the meaning was shown."""
        with self.lock:
            showing, block = self.showing(showing_id)
            now = self.now()
            if showing.done or block.ended:
                return self.next_step(block, now)
            if showing.first_answer is None:
                raise ValueError("the item has no first answer yet")
            if self_grade not in self_grades_for(showing.first_answer["answer"]):
                raise ValueError(f"self-grade {self_grade!r} was not offered")
            if showing.item == ITEM_CARD:
                self.finish_card(showing, block, self_grade, tap, now)
            else:
                self.finish_probe(showing, self_grade, tap, now)
            return self.next_step(block, now)

    def leave(self, showing_id: str) -> Step:
        """The reader chose to go on reading: the block ends, what is left stays due."""
        with self.lock:
            _, block = self.showing(showing_id)
            if not block.ended:
                self.end_block(block, END_LEFT, self.now())
            return Step(SCREEN_DONE)

    # ---- screens --------------------------------------------------------------------------

    def showing(self, showing_id: str) -> tuple[Showing, Block]:
        showing = self.state.showings.get(showing_id)
        if showing is None:
            raise UnknownShowing(showing_id)
        return showing, self.state.blocks[showing.block]

    def show_step(self, showing: Showing) -> Step:
        word = self.state.words[showing.word]
        positive_last = self_grades_for(showing.first_answer["answer"])
        return Step(SCREEN_SHOW, showing.id, word.word, word.gloss, positive_last[::-1])

    def resume(self, block: Block, now: datetime) -> Step:
        """The screen of a block that was left open (the page was reloaded): the item still on
        screen, else the next one."""
        pending = block.pending()
        if pending is None:
            return self.next_step(block, now)
        word = self.state.words[pending.word]
        answered = pending.first_answer is not None
        if answered and (pending.item == ITEM_CARD or word.probe_verified):
            return self.show_step(pending)
        return Step(SCREEN_ASK, pending.id, word.word)

    def next_step(self, block: Block, now: datetime) -> Step:
        """Draw and log the block's next item, or end the block: when nothing waits, or when
        the time budget is spent (checked only here, between items, never inside a card)."""
        if block.ended:
            return Step(SCREEN_DONE)
        item, waiting = draw_next_item(self.state, block, now, self.settings)
        if item is None:
            self.end_block(block, END_EMPTY, now)
            return Step(SCREEN_DONE)
        if budget_is_spent(block, now):
            self.end_block(block, END_BUDGET, now)
            return Step(SCREEN_DONE)
        word, kind = item
        memory = self.state.words[word].memory
        showing_id = uuid4().hex
        self.write(
            events.KIND_ITEM_SHOWN,
            now,
            block=block.id,
            showing=showing_id,
            word=word,
            item=kind,
            lane=self.state.words[word].lane,
            number_in_block=len(block.showings) + 1,
            waiting=waiting,
            memory=memory.to_dict() if memory else None,
        )
        return Step(SCREEN_ASK, showing_id, word)

    def end_block(self, block: Block, reason: str, now: datetime) -> None:
        self.write(
            events.KIND_BLOCK_END,
            now,
            block=block.id,
            reason=reason,
            cut_short_by_budget=reason == END_BUDGET,
            elapsed_seconds=(now - block.started).total_seconds(),
            budget_seconds=block.budget_seconds,
            showings=len(block.showings),
            left=left_over(self.state, block, now),
        )

    # ---- answers --------------------------------------------------------------------------

    def screens(self, showing: Showing, self_grade: str | None, tap: TapTime | None) -> list[dict]:
        """The item's screens with their tap times, as the vocabulary quiz records them: the
        answer, then (when the meaning was shown) the reveal and the self-grade. The reveal
        and the self-grade are one screen here, so the reveal takes no time of its own."""
        first = showing.first_answer
        answered = ScreenTime(
            SCREEN_ANSWER,
            first["tap"]["shown_at"],
            first["tap"]["answered_at"],
            first["tap"]["duration_ms"],
            first["answer"],
        )
        if tap is None:
            return [asdict(answered)]
        reveal = ScreenTime(SCREEN_REVEAL, tap.shown_at, tap.shown_at, 0, None)
        graded = ScreenTime(
            SCREEN_SELF_GRADE, tap.shown_at, tap.answered_at, tap.duration_ms, self_grade
        )
        return [asdict(answered), asdict(reveal), asdict(graded)]

    def finish_card(
        self, showing: Showing, block: Block, self_grade: str, tap: TapTime, now: datetime
    ) -> None:
        """Grade a card, update the word's memory with the real elapsed time, log it, and write
        the answer as ordinary vocabulary-quiz evidence."""
        word = self.state.words[showing.word]
        first = showing.first_answer
        grade = card_grade(first["answer"], self_grade)
        draw = self.fuzz_draw()
        memory, elapsed_days = review(
            word.memory, grade, now, self.settings.desired_retention, draw
        )
        screens = self.screens(showing, self_grade, tap)
        observation = None
        if self.record_evidence is not None:
            observation = Observation(
                id=f"{OBSERVATION_SOURCE}-{showing.id}",
                time=now.isoformat(timespec="milliseconds"),
                source=f"{OBSERVATION_SOURCE}/{block.id}",
                kind=KIND_VOCABULARY_ANSWER,
                word=word.word,
                part_of_speech=word.part_of_speech,
                is_real_word=True,
                answer=first["answer"],
                response_ms=first["tap"]["duration_ms"],
                purpose=PURPOSE_GENERAL,
                selection=None,  # not a draw from the quiz pool; the lanes log has the draws
                follow_up=FollowUp(PATH_SELF_TEST, 1.0, True, None, self_grade, "conditioned"),
                screen_times=ScreenTimes(
                    block.started.isoformat(timespec="milliseconds"),
                    tap.time_zone,
                    tuple(ScreenTime(**screen) for screen in screens),
                ),
            )
            self.record_evidence(observation)
        self.write(
            events.KIND_CARD_ANSWER,
            now,
            block=block.id,
            showing=showing.id,
            word=word.word,
            lane=word.lane,
            answer=first["answer"],
            self_grade=self_grade,
            grade=grade.name,
            screens=screens,
            time_zone=tap.time_zone,
            showing_in_block=len(block.finished_cards(word.word)) + 1,
            desired_retention=self.settings.desired_retention,
            elapsed_days=elapsed_days,
            memory_before=word.memory.to_dict() if word.memory else None,
            memory_after=memory.to_dict(),
            fuzz_draw=draw,
            fuzz_delta_days=fuzz_delta(memory.interval_days),
            observation=observation.id if observation else None,
        )

    def finish_probe(
        self, showing: Showing, self_grade: str | None, tap: TapTime | None, now: datetime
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
            answer=showing.first_answer["answer"],
            verified=word.probe_verified,
            self_grade=self_grade,
            screens=self.screens(showing, self_grade, tap),
            time_zone=showing.first_answer["tap"]["time_zone"],
            probe_due=word.probe_due.isoformat(),
            assigned_at=word.assigned_at.isoformat(),
        )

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
        tracked = set(self.state.words)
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
