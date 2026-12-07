"""Turning what the phone sends for a planned session into records for the log: the answers
(observations), the later changes to them (corrections), the flags and the learn-later stars."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from leveler.learner.log_annotations import (
    CORRECTABLE_FIELDS,
    FIELD_ANSWER,
    FIELD_MULTIPLE_CHOICE,
    FIELD_SELF_GRADE,
    CorrectionRecord,
    FlagRecord,
    LearnLaterRecord,
)
from leveler.learner.observations import (
    ANSWERS,
    KIND_VOCABULARY_ANSWER,
    SELF_GRADES,
    FollowUp,
    MultipleChoice,
    Observation,
    Record,
    append_records,
    apply_correction,
    read_log,
    self_grades_for,
)
from leveler.learner.quiz_plan import PlannedItem, SessionPlan
from leveler.learner.quiz_session import QUIZ_SOURCE
from leveler.learner.quiz_types import SCREEN_MULTIPLE_CHOICE, SCREEN_SELF_GRADE
from leveler.learner.screen_times import ScreenTimes


@dataclass(frozen=True)
class ChoiceResponse:
    chosen: str | None  # the option picked; None for "I don't know"


@dataclass(frozen=True)
class PhoneCorrection:
    """A change of one field of the word's answer. `number` is unique within the session, so a
    resent correction is recognised."""

    word: str
    field: str
    old: str | None
    new: str | None
    number: int
    time: str  # when it was done: the phone's local time with its UTC offset


@dataclass(frozen=True)
class PhoneFlag:
    """The learner set (`flagged`) or removed the flag on a word, with an optional note."""

    word: str
    screen: str
    flagged: bool
    note: str | None
    number: int
    time: str  # when it was done: the phone's local time with its UTC offset


@dataclass(frozen=True)
class PhoneLearnLater:
    """The learner starred (`wanted`) or un-starred a word."""

    word: str
    wanted: bool
    number: int
    time: str  # when it was done: the phone's local time with its UTC offset


@dataclass(frozen=True)
class PhoneAnswer:
    """What the phone sends for one word. The multiple-choice response and the self-grade are
    required exactly when the item's screens include them; the screen times always, and they
    list exactly the item's planned screens."""

    word: str
    answer: str  # one of observations.ANSWERS
    response_ms: int | None
    multiple_choice: ChoiceResponse | None = None
    self_grade: str | None = None
    screen_times: ScreenTimes | None = None

    @classmethod
    def from_dict(cls, data: dict) -> PhoneAnswer:
        response = data.get("multiple_choice")
        return cls(
            data["word"],
            data["answer"],
            data.get("response_ms"),
            None if response is None else ChoiceResponse(response.get("chosen")),
            data.get("self_grade"),
            ScreenTimes.from_dict(data["screen_times"]),
        )


def observations_from_answers(
    plan: SessionPlan, answers: Sequence[PhoneAnswer], recorded_at: datetime | None = None
) -> list[Observation]:
    """The log records for the phone's answers to a session.

    Raises ValueError for an answer to a word not in the plan, a second answer to a word, an
    unknown answer button or self-grade, a multiple-choice response or self-grade where none was
    planned (or none where one was), or a pick the question did not offer. Unanswered items
    produce no record.
    """
    recorded_at = recorded_at or datetime.now(UTC)
    index_of = {item.word: index for index, item in enumerate(plan.items)}
    seen: set[str] = set()
    observations = []
    for answer in answers:
        if answer.word not in index_of:
            raise ValueError(f"{answer.word!r} is not in session {plan.session_id}")
        if answer.word in seen:
            raise ValueError(f"{answer.word!r} was answered twice")
        seen.add(answer.word)
        if answer.answer not in ANSWERS:
            raise ValueError(f"unknown answer {answer.answer!r}")
        index = index_of[answer.word]
        item = plan.items[index]
        observations.append(
            Observation(
                id=f"{plan.session_id}-{index:03d}",
                time=recorded_at.isoformat(timespec="milliseconds"),
                source=f"{QUIZ_SOURCE}/{plan.session_id}",
                kind=KIND_VOCABULARY_ANSWER,
                word=item.word,
                part_of_speech=item.part_of_speech,
                is_real_word=item.is_real_word,
                answer=answer.answer,
                response_ms=answer.response_ms,
                follow_up=_follow_up(item, answer),
                screen_times=_screen_times(item, answer),
                base_word=item.base_word,
                purpose=plan.purpose,
                selection=item.selection,
            )
        )
    return observations


def _follow_up(item: PlannedItem, answer: PhoneAnswer) -> FollowUp:
    planned = item.follow_up
    asks_choice = SCREEN_MULTIPLE_CHOICE in planned.screens
    asks_grade = SCREEN_SELF_GRADE in planned.screens
    if asks_choice != (answer.multiple_choice is not None):
        raise ValueError(f"{item.word!r}: multiple-choice response does not match the plan")
    if asks_grade != (answer.self_grade is not None):
        raise ValueError(f"{item.word!r}: self-grade does not match the plan")
    if asks_grade and answer.self_grade not in self_grades_for(answer.answer):
        raise ValueError(
            f"self-grade {answer.self_grade!r} was not offered after {answer.answer!r}"
        )
    choice = None
    if asks_choice:
        planned_choice = planned.multiple_choice
        chosen = answer.multiple_choice.chosen
        if chosen is None and not planned_choice.offers_dont_know:
            raise ValueError(f'{item.word!r}: this multiple choice has no "I don\'t know"')
        choice = MultipleChoice(
            planned_choice.version,
            planned_choice.options,
            planned_choice.correct_option,
            chosen,
            chosen == planned_choice.correct_option,
        )
    protocol = "conditioned" if asks_grade else None
    return FollowUp(
        planned.path, planned.path_probability, True, choice, answer.self_grade, protocol
    )


def _screen_times(item: PlannedItem, answer: PhoneAnswer) -> ScreenTimes:
    if answer.screen_times is None:
        raise ValueError(f"{item.word!r}: the screen times are missing")
    shown = tuple(screen.screen for screen in answer.screen_times.screens)
    if shown != item.follow_up.screens:
        raise ValueError(f"{item.word!r}: screen times {shown} do not match the plan")
    return answer.screen_times


def _item_of(plan: SessionPlan, word: str) -> tuple[int, PlannedItem]:
    for index, item in enumerate(plan.items):
        if item.word == word:
            return index, item
    raise ValueError(f"{word!r} is not in session {plan.session_id}")


def _observation_id(plan: SessionPlan, index: int) -> str:
    return f"{plan.session_id}-{index:03d}"


def corrections_from_phone(
    plan: SessionPlan, corrections: Sequence[PhoneCorrection]
) -> list[CorrectionRecord]:
    """The log records for the learner's corrections. Raises ValueError for a word not in the
    plan, a field that cannot be corrected, a self-grade on an item that has none, or a value
    that is not a button."""
    records = []
    for correction in corrections:
        index, item = _item_of(plan, correction.word)
        if correction.field not in CORRECTABLE_FIELDS:
            raise ValueError(f"cannot correct field {correction.field!r}")
        has_self_grade = SCREEN_SELF_GRADE in item.follow_up.screens
        if correction.field == FIELD_SELF_GRADE and not has_self_grade:
            raise ValueError(f"{item.word!r} has no self-grade to correct")
        if correction.field == FIELD_MULTIPLE_CHOICE:
            choice = item.follow_up.multiple_choice
            if choice is None or SCREEN_MULTIPLE_CHOICE not in item.follow_up.screens:
                raise ValueError(f"{item.word!r} has no multiple choice to correct")
            allowed = (*choice.options, None) if choice.offers_dont_know else choice.options
        else:
            allowed = ANSWERS if correction.field == FIELD_ANSWER else SELF_GRADES
        if correction.old not in allowed or correction.new not in allowed:
            raise ValueError(f"unknown {correction.field} value in {correction!r}")
        target = _observation_id(plan, index)
        records.append(
            CorrectionRecord(
                id=f"{target}-correction-{correction.number}",
                time=correction.time,
                source=f"{QUIZ_SOURCE}/{plan.session_id}",
                target=target,
                field=correction.field,
                old=correction.old,
                new=correction.new,
            )
        )
    return records


def flags_from_phone(plan: SessionPlan, flags: Sequence[PhoneFlag]) -> list[FlagRecord]:
    """The log records for the learner's flags. Raises ValueError for a word not in the plan."""
    records = []
    for flag in flags:
        index, item = _item_of(plan, flag.word)
        target = _observation_id(plan, index)
        records.append(
            FlagRecord(
                id=f"{target}-flag-{flag.number}",
                time=flag.time,
                source=f"{QUIZ_SOURCE}/{plan.session_id}",
                target=target,
                word=item.word,
                screen=flag.screen,
                flagged=flag.flagged,
                note=flag.note or None,
            )
        )
    return records


def learn_later_from_phone(
    plan: SessionPlan, stars: Sequence[PhoneLearnLater]
) -> list[LearnLaterRecord]:
    """The log records for the learner's stars. Raises ValueError for a word not in the plan."""
    records = []
    for star in stars:
        index, item = _item_of(plan, star.word)
        target = _observation_id(plan, index)
        records.append(
            LearnLaterRecord(
                id=f"{target}-learn-later-{star.number}",
                time=star.time,
                source=f"{QUIZ_SOURCE}/{plan.session_id}",
                target=target,
                word=item.word,
                wanted=star.wanted,
            )
        )
    return records


def record_answers(
    log_path: Path,
    plan: SessionPlan,
    answers: Sequence[PhoneAnswer],
    corrections: Sequence[PhoneCorrection] = (),
    flags: Sequence[PhoneFlag] = (),
    learn_later: Sequence[PhoneLearnLater] = (),
    recorded_at: datetime | None = None,
) -> int:
    """Append the session's answers, corrections, flags and stars to the log; returns how many
    records were new.

    A record already in the log (same id) is skipped, so the phone can resend until the server
    confirms without creating duplicates. A correction, flag or star must concern an answer that is
    in the log or in this batch; nothing is written if any record is invalid.
    """
    recorded_at = recorded_at or datetime.now(UTC)
    records: list[Record] = [
        *observations_from_answers(plan, answers, recorded_at),
        *corrections_from_phone(plan, corrections),
        *flags_from_phone(plan, flags),
        *learn_later_from_phone(plan, learn_later),
    ]
    recorded = read_log(log_path) if log_path.exists() else None
    already = (
        {
            r.id
            for r in (
                *recorded.observations,
                *recorded.corrections,
                *recorded.flags,
                *recorded.learn_later,
            )
        }
        if recorded
        else set()
    )
    new_records = [r for r in records if r.id not in already]
    observations = {r.id: r for r in recorded.observations} if recorded else {}
    for record in new_records:
        if isinstance(record, Observation):
            observations[record.id] = record
        elif record.target not in observations:
            raise ValueError(f"{record.id!r} refers to an answer that was not recorded")
        elif isinstance(record, CorrectionRecord):
            observations[record.target] = apply_correction(observations[record.target], record)
    return append_records(log_path, new_records)
