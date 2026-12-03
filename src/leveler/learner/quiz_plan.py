"""A quiz session as a plain, serialisable plan: every word, how it was chosen, its screens.

The plan is made before the first answer (see quiz_session.py) and sent to the phone as JSON; the
phone only walks each item's `screens` in order. Nothing here depends on the learner model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from leveler.learner.observations import PURPOSES, Selection


@dataclass(frozen=True)
class PlannedMultipleChoice:
    version: int
    options: tuple[str, ...]
    correct_option: str
    offers_dont_know: bool


@dataclass(frozen=True)
class PlannedFollowUp:
    """The follow-up drawn for a word: `path` with the probability it had, and the screens the
    phone shows. `meaning` is what the reveal screen shows (None if there is no reveal)."""

    path: str
    path_probability: float
    screens: tuple[str, ...]
    multiple_choice: PlannedMultipleChoice | None
    meaning: str | None


@dataclass(frozen=True)
class PlannedItem:
    word: str
    is_real_word: bool
    part_of_speech: str | None  # None for made-up words
    base_word: str | None  # the real word a made-up word was made from
    selection: Selection
    follow_up: PlannedFollowUp


@dataclass(frozen=True)
class SessionPlan:
    session_id: str
    purpose: str
    created: str  # ISO 8601 UTC
    items: tuple[PlannedItem, ...]

    def __post_init__(self) -> None:
        if self.purpose not in PURPOSES:
            raise ValueError(f"unknown purpose {self.purpose!r}")
        words = [item.word for item in self.items]
        if len(set(words)) != len(words):
            raise ValueError("a word appears twice in the session")

    def first(self, length: int) -> SessionPlan:
        """The plan cut to its first `length` items. Items are drawn one after another with the
        probabilities recorded on each, so a prefix is itself a correctly recorded session."""
        return replace(self, items=self.items[:length])

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SessionPlan:
        return cls(
            data["session_id"],
            data["purpose"],
            data["created"],
            tuple(_item_from_dict(raw) for raw in data["items"]),
        )


def _item_from_dict(raw: dict) -> PlannedItem:
    follow_up = raw["follow_up"]
    choice = follow_up["multiple_choice"]
    if choice is not None:
        choice = PlannedMultipleChoice(**{**choice, "options": tuple(choice["options"])})
    return PlannedItem(
        **{
            **raw,
            "selection": Selection(**raw["selection"]),
            "follow_up": PlannedFollowUp(
                **{**follow_up, "screens": tuple(follow_up["screens"]), "multiple_choice": choice}
            ),
        }
    )
