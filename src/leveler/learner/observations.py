"""The observation log: one JSON line per question asked of the learner.

Every piece of evidence about what the learner knows is appended here and never edited afterwards.
A later change of mind is a separate `correction` line, a "this item seems odd" mark a `flag` line
and a "learn this later" star a `learn_later` line (log_annotations.py); `read_log` applies the
corrections, so every reader sees the effective answer and self-grade, and keeps the flags and
stars apart from the observations. Models read the
observations; nothing derived (frequency rank, dictionary facts) is stored in the log.

The log lives in the private data repository: `observation_log_path()`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

from leveler.learner.log_annotations import (
    FIELD_ANSWER,
    KIND_CORRECTION,
    KIND_FLAG,
    KIND_LEARN_LATER,
    OLD_FIELD_MULTIPLE_CHOICE,
    CorrectionRecord,
    FlagRecord,
    LearnLaterRecord,
)
from leveler.learner.screen_times import ScreenTimes
from leveler.paths import DATA_DIR

KIND_VOCABULARY_ANSWER = "vocabulary_answer"
KINDS = (KIND_VOCABULARY_ANSWER,)

PURPOSE_GENERAL = "general"
PURPOSE_VALIDATION = "validation"
PURPOSES = (PURPOSE_GENERAL, PURPOSE_VALIDATION)

# What was actually pressed; the buttons are never merged in the data. The first tap was given on
# one of two scales, and every answer line says which (`answer_scale`):
#   three buttons   know / familiar / new, then (on the self-test path) a reveal question that
#                   depends on the first tap: match or miss after know, recognized or
#                   unrecognized after familiar or new;
#   four buttons    unknown / familiar / guess / known, then (on the self-test path) the meaning
#                   and a second tap: unknown or known.
# No category of one scale is assumed to equal a category of the other ("familiar" had "know" as
# its neighbour on three buttons and "guess" on four), so a model reads them as separate readouts.
THREE_BUTTON_SCALE = "know_familiar_new"
FOUR_BUTTON_SCALE = "unknown_familiar_guess_known"
THREE_BUTTON_ANSWERS = ("know", "familiar", "new")
FOUR_BUTTON_ANSWERS = ("unknown", "familiar", "guess", "known")
ANSWERS_OF_SCALE = {
    THREE_BUTTON_SCALE: THREE_BUTTON_ANSWERS,
    FOUR_BUTTON_SCALE: FOUR_BUTTON_ANSWERS,
}

PATH_NONE = "none"
# Old records only: early quizzes asked a multiple-choice question after the first answer. Nothing
# asks it any more and no model uses it; the path stays here so old logs still parse.
PATH_MULTIPLE_CHOICE = "multiple_choice"
PATH_SELF_TEST = "self_test"
PATHS = (PATH_NONE, PATH_MULTIPLE_CHOICE, PATH_SELF_TEST)

# Three buttons: the reveal question depends on the initial tap. Store the actual question and
# answer together so a later first-tap correction cannot reinterpret a recognition as recall.
MATCH_GRADES = ("miss", "match")
RECOGNITION_GRADES = ("unrecognized", "recognized")
SELF_GRADES = MATCH_GRADES + RECOGNITION_GRADES
REVEAL_PROTOCOLS = ("conditioned", "recoded")
# Four buttons: the second tap, given after the meaning was shown. It is stored next to the
# first tap (as `follow_up.self_grade`) and never replaces it.
SECOND_TAPS = ("unknown", "known")
SELF_GRADES_OF_SCALE = {THREE_BUTTON_SCALE: SELF_GRADES, FOUR_BUTTON_SCALE: SECOND_TAPS}


def self_grades_for(answer: str) -> tuple[str, str]:
    """Three buttons: the two buttons offered after this first answer."""
    return MATCH_GRADES if answer == "know" else RECOGNITION_GRADES


def self_grade_corrections(answer: str, self_grade: str | None) -> tuple[str, ...]:
    """Three buttons: what a correction may change a self-grade to (nothing where none was
    given): the two buttons of the question that goes with the first answer as it now stands,
    so a misclicked first answer can be put right together with its self-grade, and the two of
    the question that was asked."""
    if self_grade is None:
        return ()
    asked = MATCH_GRADES if self_grade in MATCH_GRADES else RECOGNITION_GRADES
    return tuple(dict.fromkeys(self_grades_for(answer) + asked))


def observation_log_path(data_dir: Path = DATA_DIR) -> Path:
    """The default log file, inside the private data checkout."""
    return data_dir / "external" / "learner" / "observations.jsonl"


@dataclass(frozen=True)
class MultipleChoice:
    """Old records only (early logs; nothing asks it any more): a "pick the meaning" question
    that was actually asked.

    `chosen` is None when the learner pressed "I don't know" (which counts as wrong; only
    offered when the check version allows it). `version` identifies how the options were built
    and whether "I don't know" was offered, because the chance of guessing right differs.
    """

    version: int
    options: tuple[str, ...]
    correct_option: str
    chosen: str | None
    correct: bool

    def __post_init__(self) -> None:
        if self.correct_option not in self.options:
            raise ValueError("correct_option is not among the options")
        if self.chosen is not None and self.chosen not in self.options:
            raise ValueError("chosen is not among the options")
        if self.correct != (self.chosen == self.correct_option):
            raise ValueError("correct disagrees with chosen and correct_option")


@dataclass(frozen=True)
class FollowUp:
    """What was asked after the first answer, and how it came to be asked.

    path                  PATH_NONE, PATH_MULTIPLE_CHOICE or PATH_SELF_TEST, as drawn (a made-up
                          word keeps the path it drew, though it gets no follow-up screens)
    path_probability      chance of the path actually taken (None: unknown, old data)
    decided_before_answer True if the path was drawn before the first answer (None: unknown)
    multiple_choice       old records only: the multiple-choice question and the pick
    self_grade            what was pressed after the meaning was shown, if anything was asked:
                          on three buttons the reveal question's response (SELF_GRADES), on four
                          buttons the second tap (SECOND_TAPS); the observation checks it against
                          its scale
    reveal_protocol       three buttons only: conditioned question or recoded historical
                          measurement
    """

    path: str
    path_probability: float | None
    decided_before_answer: bool | None
    multiple_choice: MultipleChoice | None
    self_grade: str | None
    reveal_protocol: str | None = None

    def __post_init__(self) -> None:
        if self.path not in PATHS:
            raise ValueError(f"unknown follow-up path {self.path!r}")
        if self.path_probability is not None and not 0.0 < self.path_probability <= 1.0:
            raise ValueError("path_probability must be in (0, 1]")
        if self.multiple_choice is not None and self.path != PATH_MULTIPLE_CHOICE:
            raise ValueError("a multiple choice was recorded on another path")
        if self.self_grade is not None:
            if self.self_grade not in SELF_GRADES + SECOND_TAPS:
                raise ValueError(f"unknown self-grade {self.self_grade!r}")
            if self.path == PATH_NONE:
                raise ValueError("a self-grade was recorded on the path without follow-up")
        if self.reveal_protocol is not None:
            if self.self_grade is None or self.reveal_protocol not in REVEAL_PROTOCOLS:
                raise ValueError("invalid reveal protocol")

    @classmethod
    def none(cls, path_probability: float | None = 1.0) -> FollowUp:
        """No follow-up: the first answer was all that was asked."""
        return cls(PATH_NONE, path_probability, True, None, None)

    @classmethod
    def from_dict(cls, data: dict) -> FollowUp:
        choice = data["multiple_choice"]
        if choice is not None:
            choice = MultipleChoice(**{**choice, "options": tuple(choice["options"])})
        return cls(**{**data, "multiple_choice": choice})


def unaided_self_grade(observation: Observation) -> str | None:
    """The self-grade as a measurement of recall, or None. In old records a rating given after a
    multiple choice was aided by the options and the pick, so it is not used as one."""
    follow_up = observation.follow_up
    return None if follow_up.multiple_choice is not None else follow_up.self_grade


def meaning_was_shown(observation: Observation) -> bool:
    """Whether the learner saw the word's meaning on this occasion (the self-test path ends in the
    reveal, and so did the multiple-choice path of old records). A made-up word has no meaning to
    show."""
    return observation.is_real_word and observation.follow_up.path != PATH_NONE


@dataclass(frozen=True)
class Selection:
    """How an item came to be asked: the design that chose it and the chance it had.

    `probability` is the probability, under the design and at the moment of the draw, of choosing
    exactly this item (including whether the slot was a real or a made-up word). Items are drawn
    one at a time without replacement from the pool that remained, so the pool shrinks within a
    session; `parameters` holds the design's settings and that remaining pool size.
    """

    design: str
    parameters: dict
    probability: float

    def __post_init__(self) -> None:
        if not 0.0 < self.probability <= 1.0:
            raise ValueError("selection probability must be in (0, 1]")


@dataclass(frozen=True)
class Observation:
    """One question asked and how it was answered.

    id                         unique within the log
    time                       ISO 8601, UTC, with offset
    source                     which test page/version and session produced it
    kind                       see KINDS
    word, part_of_speech       as tested (part_of_speech is None for made-up words)
    distinct_word              the identity (`text/lexicon/words.py`) of the distinct word the
                               answer is about, when the asker knew which word of the spelling
                               it showed (a card of a word of a text); None when a spelling was
                               shown alone (the answer then counts for the most basic word the
                               spelling can be, `event_replay.observed_word`) and for made-up
                               words
    is_real_word               False for made-up words, which are "not known" by construction
    base_word                  for a made-up word, the real word it was derived from
    context                    {"phrase": ..., "span": [start, end]} when shown inside a phrase
    answer_scale               THREE_BUTTON_SCALE or FOUR_BUTTON_SCALE: the buttons the first tap
                               was given on; it decides what `answer` and the follow-up's
                               self-grade may be
    answer                     one of the scale's answers (ANSWERS_OF_SCALE); as pressed in the
                               file, after any corrections when read with `read_log` /
                               `read_observations`
    response_ms                time from showing the item to the answer
    follow_up                  what was asked after the first answer (see FollowUp)
    screen_times               when each screen was shown and answered (screen_times.py); None
                               only for lines converted from before it was recorded
    purpose                    "general" or "validation" (the developer validation quiz); both are
                               fitted, validation is reported apart (SPEC §3)
    selection                  how the item was chosen (see Selection); None when unknown (an old
                               design that never recorded it)
    """

    id: str
    time: str
    source: str
    kind: str
    word: str
    part_of_speech: str | None
    is_real_word: bool
    answer_scale: str
    answer: str
    response_ms: int | None
    purpose: str
    selection: Selection | None
    follow_up: FollowUp
    screen_times: ScreenTimes | None
    base_word: str | None = None
    context: dict | None = None
    distinct_word: str | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("id must not be empty")
        if self.distinct_word is not None and not self.is_real_word:
            raise ValueError("a made-up word is no distinct word")
        if datetime.fromisoformat(self.time).utcoffset() is None:
            raise ValueError(f"time {self.time!r} has no UTC offset")
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")
        if self.answer_scale not in ANSWERS_OF_SCALE:
            raise ValueError(f"unknown answer scale {self.answer_scale!r}")
        if self.answer not in ANSWERS_OF_SCALE[self.answer_scale]:
            raise ValueError(f"unknown answer {self.answer!r} on scale {self.answer_scale!r}")
        if self.purpose not in PURPOSES:
            raise ValueError(f"unknown purpose {self.purpose!r}")
        follow_up = self.follow_up
        if follow_up.self_grade not in (None, *SELF_GRADES_OF_SCALE[self.answer_scale]):
            raise ValueError(
                f"self-grade {follow_up.self_grade!r} is not on scale {self.answer_scale!r}"
            )
        if self.answer_scale == FOUR_BUTTON_SCALE and (
            follow_up.multiple_choice is not None or follow_up.reveal_protocol is not None
        ):
            raise ValueError("a four-button answer has no multiple choice or reveal protocol")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Observation:
        data = dict(data)
        for key in (
            "answer_scale",
            "purpose",
            "selection",
            "follow_up",
            "screen_times",
            "distinct_word",
        ):
            if key not in data:
                raise ValueError(f"missing required key {key!r}")
        data["follow_up"] = FollowUp.from_dict(data["follow_up"])
        if data["screen_times"] is not None:
            data["screen_times"] = ScreenTimes.from_dict(data["screen_times"])
        if data.get("selection") is not None:
            data["selection"] = Selection(**data["selection"])
        return cls(**data)


def quiz_window(observation: Observation) -> tuple[datetime, datetime]:
    """Quiz presentation and completion times, falling back to the time logged."""
    if observation.screen_times is None:
        recorded = datetime.fromisoformat(observation.time)
        return recorded, recorded
    screens = observation.screen_times.screens
    shown = datetime.fromisoformat(screens[0].shown_at)
    completed = max(datetime.fromisoformat(screen.answered_at) for screen in screens)
    return shown, max(shown, completed)


@dataclass(frozen=True)
class ObservationLog:
    """The whole log: observations with corrections applied, the correction lines, the flag lines
    and the learn-later lines.

    The flag and learn-later lines are kept apart: they never enter a fit.
    """

    observations: list[Observation]
    corrections: list[CorrectionRecord]
    flags: list[FlagRecord]
    learn_later: list[LearnLaterRecord]

    def flagged_ids(self) -> set[str]:
        """Ids of the observations whose latest flag line says flagged."""
        latest = {flag.target: flag.flagged for flag in self.flags}
        return {target for target, flagged in latest.items() if flagged}

    def learn_later_ids(self) -> set[str]:
        """Ids of the observations whose latest learn-later line says wanted."""
        latest = {line.target: line.wanted for line in self.learn_later}
        return {target for target, wanted in latest.items() if wanted}


Record = Observation | FlagRecord | CorrectionRecord | LearnLaterRecord


def append_records(path: Path, records: Iterable[Record]) -> int:
    """Append records to the log (created if missing); returns how many were written.

    Refuses an id already in the log (any kind), so a repeated import cannot create duplicates.
    """
    existing = _ids_in(path) if path.exists() else set()
    lines = []
    for record in records:
        if record.id in existing:
            raise ValueError(f"record id {record.id!r} is already in {path}")
        existing.add(record.id)
        lines.append(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as log:
        log.writelines(lines)
    return len(lines)


def read_observations(path: Path) -> list[Observation]:
    """The effective observations of the log, in file order (see `read_log`)."""
    return read_log(path).observations


def read_log(path: Path, *, apply_corrections: bool = True) -> ObservationLog:
    """Every record in the log (`read_records`, `log_of_records`)."""
    return log_of_records(read_records(path), path, apply_corrections=apply_corrections)


def read_records(path: Path) -> list[Record]:
    """The records of the log, in file order. Raises on a malformed line or a duplicate id."""
    records: list[Record] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as log:
        for number, line in enumerate(log, start=1):
            if not line.strip():
                continue
            try:
                record = _parse(json.loads(line))
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            if record.id in seen:
                raise ValueError(f"{path}:{number}: duplicate id {record.id!r}")
            seen.add(record.id)
            records.append(record)
    return records


def log_of_records(
    records: Iterable[Record], path: Path, *, apply_corrections: bool = True
) -> ObservationLog:
    """The log that these records of the file `path` make. Raises on a correction, flag or
    learn-later line whose target is not among them. By default, apply corrections in file order."""
    observations: dict[str, Observation] = {}
    corrections: list[CorrectionRecord] = []
    flags: list[FlagRecord] = []
    learn_later: list[LearnLaterRecord] = []
    for record in records:
        if isinstance(record, Observation):
            observations[record.id] = record
        elif isinstance(record, CorrectionRecord):
            corrections.append(record)
        elif isinstance(record, FlagRecord):
            flags.append(record)
        else:
            learn_later.append(record)
    original = None if apply_corrections else list(observations.values())
    for correction in corrections:
        target = _target(observations, correction.target, correction.id, path)
        observations[target.id] = apply_correction(target, correction)
    for annotation in (*flags, *learn_later):
        _target(observations, annotation.target, annotation.id, path)
    return ObservationLog(
        list(observations.values()) if original is None else original,
        corrections,
        flags,
        learn_later,
    )


def _parse(data: dict) -> Record:
    kind = data.get("kind")
    if kind == KIND_FLAG:
        return FlagRecord(**data)
    if kind == KIND_CORRECTION:
        return CorrectionRecord(**data)
    if kind == KIND_LEARN_LATER:
        return LearnLaterRecord(**data)
    return Observation.from_dict(data)


def _ids_in(path: Path) -> set[str]:
    with open(path, encoding="utf-8") as log:
        return {json.loads(line)["id"] for line in log if line.strip()}


def _target(observations: dict[str, Observation], target: str, record_id: str, path: Path):
    if target not in observations:
        raise ValueError(f"{path}: {record_id!r} refers to unknown observation {target!r}")
    return observations[target]


def apply_correction(observation: Observation, correction: CorrectionRecord) -> Observation:
    """Return the effective observation after validating the corrected field."""
    if correction.field == FIELD_ANSWER:
        if correction.new not in ANSWERS_OF_SCALE[observation.answer_scale]:
            raise ValueError(f"{correction.id!r}: unknown answer {correction.new!r}")
        return replace(observation, answer=correction.new)
    if correction.field == OLD_FIELD_MULTIPLE_CHOICE:  # old records only
        choice = observation.follow_up.multiple_choice
        if choice is None or choice.chosen != correction.old:
            raise ValueError(f"{correction.id!r}: previous multiple choice does not match")
        updated = replace(
            choice, chosen=correction.new, correct=correction.new == choice.correct_option
        )
        return replace(
            observation, follow_up=replace(observation.follow_up, multiple_choice=updated)
        )
    if observation.follow_up.self_grade is None:
        raise ValueError(f"{correction.id!r}: the observation has no self-grade to correct")
    if correction.new not in SELF_GRADES_OF_SCALE[observation.answer_scale]:
        raise ValueError(f"{correction.id!r}: unknown self-grade {correction.new!r}")
    if (
        observation.answer_scale == THREE_BUTTON_SCALE
        and correction.new
        not in self_grade_corrections(observation.answer, observation.follow_up.self_grade)
    ):
        raise ValueError(f"{correction.id!r}: not a self-grade of the answer's reveal question")
    follow_up = replace(observation.follow_up, self_grade=correction.new)
    return replace(observation, follow_up=follow_up)
