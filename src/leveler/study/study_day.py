"""The study day: a night's study belongs to the day before, so a day runs from 4 in the morning to
4 the next, in the time zone the reader's phone names."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

STUDY_DAY_STARTS = timedelta(hours=4)


def study_day(at: datetime, time_zone: str) -> date:
    """The study day `at` belongs to."""
    return (at.astimezone(ZoneInfo(time_zone)).replace(tzinfo=None) - STUDY_DAY_STARTS).date()


def end_of_study_day(at: datetime, time_zone: str) -> datetime:
    """When the study day `at` belongs to ends."""
    midnight = datetime.combine(study_day(at, time_zone) + timedelta(days=1), time())
    return (midnight + STUDY_DAY_STARTS).replace(tzinfo=ZoneInfo(time_zone))
