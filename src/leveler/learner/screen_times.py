"""When each screen of a quiz item was shown and answered, as the phone measured it.

Timestamps are ISO 8601 with milliseconds and the phone's local UTC offset
(2026-12-03T09:14:05.123+09:00), so the local time of day can be analysed later. `duration_ms` is
measured on the phone's monotonic clock (performance.now()), so it survives a clock change that
would make `answered_at - shown_at` wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


def check_local_time(time: str) -> None:
    """Raises ValueError unless `time` is an ISO 8601 timestamp with a UTC offset."""
    if datetime.fromisoformat(time).utcoffset() is None:
        raise ValueError(f"time {time!r} has no UTC offset")


@dataclass(frozen=True)
class ScreenTime:
    """One screen of an item.

    screen       the screen type (quiz_types.SCREEN_*; old records also hold "made_up", a card
                 that is no longer shown)
    shown_at     when it appeared
    answered_at  when it was answered or left (the tap that ended it)
    duration_ms  time on the screen, from the monotonic clock
    choice       what was pressed: the answer button or the self-grade button;
                 None on a screen that asked nothing (old records only)
    """

    screen: str
    shown_at: str
    answered_at: str
    duration_ms: int
    choice: str | None

    def __post_init__(self) -> None:
        check_local_time(self.shown_at)
        check_local_time(self.answered_at)
        if self.duration_ms < 0:
            raise ValueError("duration_ms must not be negative")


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
        screens = tuple(ScreenTime(**screen) for screen in data["screens"])
        return cls(data["session_started_at"], data["time_zone"], screens)
