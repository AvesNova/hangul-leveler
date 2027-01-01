"""Quiz sessions for the app: preparing plans ahead, storing them, recording the answers.

All choices (words, probabilities, follow-up paths) come from `leveler.learner.quiz_session`;
this module loads its inputs, keeps a plan per quiz type ready in the background so that starting
is instant, stores each started plan in the private repository (what a quiz showed is kept, and a
server restart does not strand a quiz in progress) and serialises writes to the observation log.

A prepared plan is as long as the longest preset. Repeats depend on the log (a word answered in
one session must not come back within the minimum gap in the next), and a plan is used only while
the log is unchanged, so every answer written makes the prepared plans stale and they are rebuilt.
Words are drawn one after another with their
probabilities recorded, so the first n items of it are a correct session of length n.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable, Collection
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from leveler.app.computing import LogSignature, log_signature
from leveler.app.reader import Reader, revision
from leveler.app.settings import AppSettings
from leveler.learner.observations import read_observations
from leveler.learner.quiz_answers import (
    PhoneAnswer,
    PhoneCorrection,
    PhoneFlag,
    PhoneLearnLater,
    record_answers,
)
from leveler.learner.quiz_plan import SessionPlan
from leveler.learner.quiz_session import QuizBank, build_session, load_quiz_bank
from leveler.learner.quiz_types import QUIZ_TYPES, QuizType
from leveler.stored import write_whole

logger = logging.getLogger(__name__)
SESSION_ID = re.compile(r"s\d{8}T\d{6}-[0-9a-f]{4}")
PLANS_FOLDER = Path("learner") / "quiz_session_plans"  # in the private repository
MAX_LENGTH = 200  # the longest session that can be asked for


class UnknownSession(Exception):
    """No stored plan has this id."""


class QuizUnavailable(Exception):
    """A session cannot be built (e.g. the general quiz has no learner model yet)."""


def default_bank_loader(settings: AppSettings) -> Callable[[], QuizBank]:
    def load() -> QuizBank:
        return load_quiz_bank(
            settings.lexicon, settings.data_dir, settings.cache_dir / "item_bank.json"
        )

    return load


class QuizService:
    """Builds and stores sessions and records their answers.

    `load_bank` runs once. `warm_up` loads the bank and prepares a plan for every quiz type in
    the background; `prepare` refreshes plans that the log has made stale (call it when a
    session ends). `start` uses a fresh prepared plan if there is one, else builds one now.
    `words_in_study` are the spellings the study blocks have in hand, which no quiz draws; a plan
    prepared before the study log last changed is stale like one from an older answer log.
    """

    def __init__(
        self,
        settings: AppSettings,
        load_bank: Callable[[], QuizBank],
        reader: Reader,
        words_in_study: Callable[[], Collection[str]],
    ) -> None:
        self._settings = settings
        self._reader = reader
        self._words_in_study = words_in_study
        self._load_bank = load_bank
        self._bank: QuizBank | None = None
        self._bank_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._prepared: dict[str, tuple[tuple[LogSignature, ...], SessionPlan]] = {}
        self._prepared_lock = threading.Lock()
        self._preparing = False
        self._prepare_again = False
        self._idle = threading.Event()
        self._idle.set()

    @property
    def bank(self) -> QuizBank:
        with self._bank_lock:
            if self._bank is None:
                self._bank = self._load_bank()
            return self._bank

    def warm_up(self) -> None:
        """Start loading the bank and preparing plans in the background."""
        self.prepare()

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        """Block until no preparation is running (for tests); False on timeout."""
        return self._idle.wait(timeout)

    def prepare(self) -> None:
        """In the background, (re)build the prepared plan of every type whose plan is missing or
        was made before the log last changed."""
        with self._prepared_lock:
            if self._preparing:
                self._prepare_again = True
                return
            self._preparing = True
            self._idle.clear()
        threading.Thread(target=self._prepare_all, daemon=True).start()

    def start(self, purpose: str, length: int | None = None) -> SessionPlan:
        """A new session of `purpose` (default length of its type), stored for the answers."""
        quiz_type = QUIZ_TYPES[purpose]
        length = quiz_type.default_length if length is None else length
        if not 1 <= length <= MAX_LENGTH:
            raise ValueError(f"a session has between 1 and {MAX_LENGTH} items")
        with self._prepared_lock:
            prepared = self._prepared.pop(purpose, None)
        fresh = prepared and prepared[0] == self._signature()
        if fresh and length <= len(prepared[1].items):
            plan = prepared[1].first(length)
        else:
            plan = self._build(quiz_type, length)
        path = self._plan_path(plan.session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_whole(path, json.dumps(plan.to_dict(), ensure_ascii=False))
        return plan

    def plan(self, session_id: str) -> SessionPlan:
        path = self._plan_path(session_id)
        if not path.exists():
            raise UnknownSession(session_id)
        return SessionPlan.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def record(
        self,
        session_id: str,
        answers: list[PhoneAnswer],
        corrections: list[PhoneCorrection],
        flags: list[PhoneFlag],
        learn_later: list[PhoneLearnLater],
    ) -> int:
        """Append the answers, corrections, flags and stars to the log; records already there are
        skipped. Returns how many were new. Raises ValueError for records that do not fit the
        plan."""
        plan = self.plan(session_id)
        log = self._settings.observations
        words = self._reader.lexicon(revision(self._settings.lexicon)).words
        with self._log_lock:
            return record_answers(log, words, plan, answers, corrections, flags, learn_later)

    def _prepare_all(self) -> None:
        while True:
            for quiz_type in QUIZ_TYPES.values():
                self._prepare_one(quiz_type)
            with self._prepared_lock:
                if not self._prepare_again:
                    self._preparing = False
                    self._idle.set()
                    return
                self._prepare_again = False

    def _signature(self) -> tuple[LogSignature, ...]:
        settings = self._settings
        return tuple(
            log_signature(path)
            for path in (
                settings.observations,
                self._reader.reading_log.path,
                self._reader.study_log,
                settings.lexicon,
                settings.facts,
            )
        )

    def _prepare_one(self, quiz_type: QuizType) -> None:
        signature = self._signature()
        with self._prepared_lock:
            current = self._prepared.get(quiz_type.purpose)
        if current and current[0] == signature:
            return
        try:
            plan = self._build(quiz_type, max(quiz_type.length_presets))
        except (QuizUnavailable, ValueError) as error:
            logger.info("no prepared %s plan: %s", quiz_type.purpose, error)
            return
        except Exception:  # keep preparing the other types
            logger.exception("preparing the %s plan failed", quiz_type.purpose)
            return
        with self._prepared_lock:
            self._prepared[quiz_type.purpose] = (signature, plan)

    def _build(self, quiz_type: QuizType, length: int) -> SessionPlan:
        log = self._settings.observations
        history = read_observations(log) if log.exists() else []
        model = self._reader.learner() if quiz_type.needs_model else None
        if quiz_type.needs_model and model is None:
            raise QuizUnavailable(
                "need at least one completed reading or real-word quiz observation"
            )
        # Reading probes are words read in any book.
        reading = self._reader.measurements_by_spelling() if quiz_type.draw.mixture else ()
        now = datetime.now(UTC)
        return build_session(
            quiz_type,
            self.bank,
            history,
            model,
            np.random.default_rng(),
            length,
            now,
            reading,
            self._words_in_study(),
        )

    def _plan_path(self, session_id: str) -> Path:
        if not SESSION_ID.fullmatch(session_id):
            raise UnknownSession(session_id)
        return self._settings.private_repo / PLANS_FOLDER / f"{session_id}.json"
