"""The observation log: one JSON line per question asked of the learner.

Every piece of evidence about what the learner knows is appended here, in one format, and never
edited afterwards (a manual fix goes in the `correction` field of the observation it concerns).
Models read the whole log; nothing derived (frequency rank, dictionary facts) is stored in it.

The log lives in the private data repository: `observation_log_path()`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from leveler.paths import DATA_DIR

KIND_VOCABULARY_ANSWER = "vocabulary_answer"
KINDS = (KIND_VOCABULARY_ANSWER,)

# What was actually pressed; the buttons are never merged in the data.
ANSWERS = ("know", "unsure", "dont_know", "looks_made_up")


def observation_log_path(data_dir: Path = DATA_DIR) -> Path:
    """The default log file, inside the private data checkout."""
    return data_dir / "external" / "learner" / "observations.jsonl"


@dataclass(frozen=True)
class MeaningCheck:
    """A follow-up "pick the meaning" question that was actually asked.

    `chosen` is None when the learner pressed "I don't know" (which counts as wrong).
    `version` identifies how the options were built (4 options in version 1, 5 in later ones),
    because the chance of guessing right differs.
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
class Correction:
    """A manual override: `answer` replaces the recorded answer when reading the observation."""

    answer: str
    note: str

    def __post_init__(self) -> None:
        if self.answer not in ANSWERS:
            raise ValueError(f"unknown corrected answer {self.answer!r}")


@dataclass(frozen=True)
class Observation:
    """One question asked and how it was answered.

    id                         unique within the log
    time                       ISO 8601, UTC, with offset
    source                     which test page/version and session produced it
    kind                       see KINDS
    word, part_of_speech       as tested (part_of_speech is None for made-up words)
    is_real_word               False for made-up words, which are "not known" by construction
    base_word                  for a made-up word, the real word it was derived from
    context                    {"phrase": ..., "span": [start, end]} when shown inside a phrase
    answer                     one of ANSWERS, as pressed
    response_ms                time from showing the item to the answer
    meaning_check              the follow-up question and its result, or None if none was asked
    check_probability          chance that a meaning check would be asked for this item
                               (0.0 if the design never asked it), None if unknown
    check_decided_before_answer  True if that was decided before the learner answered, False if
                               after (it may then depend on the answer), None if unknown
    correction                 a manual override, or None
    """

    id: str
    time: str
    source: str
    kind: str
    word: str
    part_of_speech: str | None
    is_real_word: bool
    answer: str
    response_ms: int | None
    meaning_check: MeaningCheck | None = None
    check_probability: float | None = None
    check_decided_before_answer: bool | None = None
    base_word: str | None = None
    context: dict | None = None
    correction: Correction | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("id must not be empty")
        if datetime.fromisoformat(self.time).utcoffset() is None:
            raise ValueError(f"time {self.time!r} has no UTC offset")
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")
        if self.answer not in ANSWERS:
            raise ValueError(f"unknown answer {self.answer!r}")
        if self.check_probability is not None and not 0.0 <= self.check_probability <= 1.0:
            raise ValueError("check_probability must be between 0 and 1")
        if self.meaning_check and self.check_probability == 0.0:
            raise ValueError("a meaning check was asked although its probability was 0")

    @property
    def effective_answer(self) -> str:
        """The answer after any manual correction."""
        return self.correction.answer if self.correction else self.answer

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Observation:
        data = dict(data)
        check = data.get("meaning_check")
        if check is not None:
            data["meaning_check"] = MeaningCheck(**{**check, "options": tuple(check["options"])})
        if data.get("correction") is not None:
            data["correction"] = Correction(**data["correction"])
        return cls(**data)


def append_observations(path: Path, observations: Iterable[Observation]) -> int:
    """Append observations to the log (created if missing); returns how many were written.

    Refuses an id already in the log, so a repeated import cannot create duplicates.
    """
    existing = {o.id for o in read_observations(path)} if path.exists() else set()
    lines = []
    for observation in observations:
        if observation.id in existing:
            raise ValueError(f"observation id {observation.id!r} is already in {path}")
        existing.add(observation.id)
        lines.append(json.dumps(observation.to_dict(), ensure_ascii=False) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as log:
        log.writelines(lines)
    return len(lines)


def read_observations(path: Path) -> list[Observation]:
    """Every observation in the log, in file order. Raises on a malformed or duplicate line."""
    return list(_iterate(path))


def _iterate(path: Path) -> Iterator[Observation]:
    seen: set[str] = set()
    with open(path, encoding="utf-8") as log:
        for number, line in enumerate(log, start=1):
            if not line.strip():
                continue
            try:
                observation = Observation.from_dict(json.loads(line))
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            if observation.id in seen:
                raise ValueError(f"{path}:{number}: duplicate id {observation.id!r}")
            seen.add(observation.id)
            yield observation
