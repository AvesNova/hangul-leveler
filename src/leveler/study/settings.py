"""The settings of the study blocks: what the reader or a developer may set, kept in one small file
in the private data folder.

The file holds only what was set (`{"daily_commitment_minutes": 20}`); everything else has the
default below. A name or a value this module does not know raises, when it is read as when it is
saved. A block logs the whole record it ran with, so a later change does not touch its replay.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from leveler.stored import write_whole
from leveler.study.value import DISCOUNT_HALF_LIFE_DAYS

SETTINGS_FILE = "study_settings.json"  # in the folder of the reading log


@dataclass(frozen=True)
class StudySettings:
    # what the reader means to spend on blocks a day
    daily_commitment_minutes: float = 30.0
    # Korean met outside the app; None: not stated, taken as much text as is read in the app
    outside_minutes_per_day: float | None = None
    half_life_days: float = DISCOUNT_HALF_LIFE_DAYS  # of the discount of a later meeting
    desired_retention: float = 0.80  # the recall a card is reviewed at
    # A word that passed a test, or whose card was dropped, is not picked as the best for this
    # long (a random test may still draw it): a pass moves the forecast too little to take the
    # word off the top of the list.
    rest_after_pass_days: float = 21.0
    # of the new work, tests and teaching: a test of a word drawn by its frequency, not the best
    random_test_share: float = 0.05
    # Of the words that fail a test this share is held back from teaching for so many days, then
    # tested again: what happens to a word that is not taught.
    held_back_share: float = 0.10
    held_back_days: float = 21.0
    leech_lapses: int = 8  # failed reviews over a card's life after which the card is dropped
    # A word is tested for teaching only while the words waiting to be taught are fewer than so
    # many coming days have room to teach.
    days_until_taught: int = 7
    days_ahead: int = 21  # the coming days whose reviews must leave room for a new card
    items_between_showings: int = 2  # other items between two showings of a word in a block
    # The fronts (`fronts.py`). Of the fronts of a word without homonyms, the share that is a phrase
    # when one qualifies: its other words are each known with at least this chance.
    phrase_front_share: float = 0.5
    phrase_words_known: float = 0.8
    phrases_not_repeated: int = 3  # the word's last different phrases, left out while others remain

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "outside_minutes_per_day" and value is None:
                continue
            whole = isinstance(field.default, int)
            if isinstance(value, bool) or not isinstance(value, int if whole else int | float):
                raise ValueError(f"{field.name}: not a number of the right kind: {value!r}")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field.name}: must not be negative: {value!r}")
        for name in (
            "random_test_share",
            "held_back_share",
            "phrase_front_share",
            "phrase_words_known",
        ):
            if getattr(self, name) > 1:
                raise ValueError(f"{name}: not a share: {getattr(self, name)!r}")
        if not 0 < self.desired_retention < 1:
            raise ValueError(f"desired_retention: not between 0 and 1: {self.desired_retention!r}")
        for name in (
            "half_life_days",
            "leech_lapses",
            "days_until_taught",
            "days_ahead",
            "items_between_showings",
        ):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name}: must be positive")

    @property
    def daily_commitment_seconds(self) -> float:
        return 60.0 * self.daily_commitment_minutes

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> StudySettings:
        return cls().changed(values)

    def changed(self, values: dict) -> StudySettings:
        """These settings with `values` in place. Raises ValueError for an unknown name or a value
        that cannot be."""
        unknown = sorted(set(values) - {field.name for field in fields(self)})
        if unknown:
            raise ValueError(f"unknown study settings: {', '.join(unknown)}")
        return replace(self, **values)


class StoredSettings:
    """The settings file: read at every use, so that a change counts at once."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> StudySettings:
        return StudySettings.from_dict(self._set())

    def change(self, values: dict) -> StudySettings:
        """Set `values` and keep them; nothing is written when one of them cannot be."""
        chosen = {**self._set(), **values}
        settings = StudySettings.from_dict(chosen)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_whole(self.path, json.dumps(chosen, indent=2) + "\n")
        return settings

    def _set(self) -> dict:
        if not self.path.is_file():
            return {}
        values = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError(f"{self.path}: not an object of settings")
        return values
