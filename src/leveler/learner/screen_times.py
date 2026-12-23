"""When each screen of a quiz item was shown and answered, as the phone measured it.

Timestamps are ISO 8601 with milliseconds and the phone's local UTC offset
(2026-12-03T09:14:05.123+09:00), so the local time of day can be analysed later. `duration_ms` is
measured on the phone's monotonic clock (performance.now()), so it survives a clock change that
would make `answered_at - shown_at` wrong. `hidden_ms` is the part of it the page was hidden
(the phone locked, another app or tab in front): time away, not time on the item. A screen left
on show with the phone awake still counts whole; nothing can tell that from thinking.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


def check_local_time(time: str) -> None:
    """Raises ValueError unless `time` is an ISO 8601 timestamp with a UTC offset."""
    if datetime.fromisoformat(time).utcoffset() is None:
        raise ValueError(f"time {time!r} has no UTC offset")


ACTION_DEFINITIONS_OPENED = "definitions_opened"
ACTION_EXAMPLES_OPENED = "examples_opened"
ACTIONS = (ACTION_DEFINITIONS_OPENED, ACTION_EXAMPLES_OPENED)


def visible_ms(duration_ms: int, hidden_ms: int | None) -> int:
    """A screen's time with the page visible: its duration less the time the page was hidden.
    Where the hidden time was not measured (None) the whole duration counts, as it always did."""
    return duration_ms - (hidden_ms or 0)


@dataclass(frozen=True)
class ScreenAction:
    """Something the learner did on a screen besides answering it: opened a dictionary section
    of the card. A noisy observation for later analysis; it feeds no model and no schedule.

    action  one of ACTIONS
    at      when, as a local ISO time
    """

    action: str
    at: str

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"unknown screen action {self.action!r}")
        check_local_time(self.at)


@dataclass(frozen=True)
class ScreenTime:
    """One screen of an item.

    screen       the screen type (quiz_types.SCREEN_*; old records also hold "made_up", a card
                 that is no longer shown)
    shown_at     when it appeared
    answered_at  when it was answered or left (the tap that ended it)
    duration_ms  time from shown to answered, from the monotonic clock
    hidden_ms    the part of that time the page was hidden, on the same clock; None when it was
                 not measured (records from before 2026-12-24, and a page loaded before then)
    choice       what was pressed: the answer button or the self-grade button;
                 None on a screen that asked nothing (old records only)
    actions      what else was done while it was on show, in order (older records have none)
    """

    screen: str
    shown_at: str
    answered_at: str
    duration_ms: int
    choice: str | None
    actions: tuple[ScreenAction, ...] = ()
    hidden_ms: int | None = None

    def __post_init__(self) -> None:
        check_local_time(self.shown_at)
        check_local_time(self.answered_at)
        if self.duration_ms < 0:
            raise ValueError("duration_ms must not be negative")
        if self.hidden_ms is not None and not 0 <= self.hidden_ms <= self.duration_ms:
            raise ValueError("hidden_ms must lie between 0 and duration_ms")

    @property
    def visible_ms(self) -> int:
        """The time the screen was on show with the page visible; the whole duration when the
        hidden time was not measured."""
        return visible_ms(self.duration_ms, self.hidden_ms)

    @classmethod
    def from_dict(cls, data: dict) -> ScreenTime:
        actions = tuple(ScreenAction(**action) for action in data.get("actions", ()))
        return cls(**{**data, "actions": actions})


@dataclass(frozen=True)
class ScreenTimes:
    """The timeline of one item: its screens in the order they were shown.

    session_started_at  when the session was started on the phone
    time_zone           the phone's time zone name (e.g. "Asia/Seoul")
    """

    session_started_at: str
    time_zone: str
    screens: tuple[ScreenTime, ...]

    def __post_init__(self) -> None:
        check_local_time(self.session_started_at)
        if not self.time_zone or not self.screens:
            raise ValueError("screen times need a time zone and at least one screen")

    @classmethod
    def from_dict(cls, data: dict) -> ScreenTimes:
        screens = tuple(ScreenTime.from_dict(screen) for screen in data["screens"])
        return cls(data["session_started_at"], data["time_zone"], screens)
