"""How much the reader reads a day, and how fast, from the reading log.

Text counts when it is read for the first time (`PageView.counted_groups`, in eojeol).
Eojeol a day: over the last `PACE_DAYS` days, or since the first reading when that is less, but at
least `LEAST_DAYS`, so that one long evening is not a daily habit. Days without reading count.
Each view counts at most `LONGEST_VIEW_SECONDS` on screen, because a page left open is not being
read. The eojeol a minute that budgets time is a mean over the same views; the one the results page
shows is that of the typical view (a median).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import median

from leveler.learner.reading_evidence import PageView
from leveler.rewrite.sections import SECTION_LENGTH_EOJEOL

PACE_DAYS = 28.0
LEAST_DAYS = 7.0
LONGEST_VIEW_SECONDS = 600.0
# For a reader with nothing read in the last days: a section a day, at a slow learner's pace.
FIRST_EOJEOL_PER_DAY = float(SECTION_LENGTH_EOJEOL)
FIRST_EOJEOL_PER_MINUTE = 40.0


@dataclass(frozen=True)
class ReadingPace:
    eojeol_per_day: float
    eojeol_per_minute: float

    def outside_eojeol_per_day(self, minutes_per_day: float | None) -> float:
        """Eojeol met outside the app a day: `minutes_per_day` of Korean at the reader's own
        speed; None (not stated): as much as is read in the app."""
        if minutes_per_day is None:
            return self.eojeol_per_day
        if not minutes_per_day >= 0:
            raise ValueError(f"not a number of minutes: {minutes_per_day!r}")
        return minutes_per_day * self.eojeol_per_minute


def counted_seconds(view: PageView) -> float:
    """The seconds of one page view that count as reading, here and on the results page."""
    return min(view.seconds_on_screen, LONGEST_VIEW_SECONDS)


def typical_eojeol_per_minute(views: Sequence[PageView]) -> float | None:
    """60 by the median seconds an eojeol of the views that first read text; None without time.

    For the results page, a median: a few pages left waiting do not move the typical one.
    """
    seconds = [counted_seconds(view) / view.counted_groups for view in views if view.first_reading]
    typical = median(seconds) if seconds else 0.0
    return 60.0 / typical if typical > 0 else None


def reading_pace(views: Sequence[PageView], now: datetime) -> ReadingPace:
    """The pace at `now` (`views`: `reading_evidence.page_views` of the whole log).

    It budgets time, so its eojeol a minute is a mean: time adds up.
    """
    read = [view for view in views if view.first_reading and view.completed_at <= now]
    recent = [view for view in read if now - view.completed_at <= timedelta(days=PACE_DAYS)]
    eojeol = sum(view.counted_groups for view in recent)
    if not eojeol:
        return ReadingPace(FIRST_EOJEOL_PER_DAY, FIRST_EOJEOL_PER_MINUTE)
    since_first = (now - min(view.completed_at for view in read)) / timedelta(days=1)
    seconds = sum(map(counted_seconds, recent))
    return ReadingPace(
        eojeol / min(max(since_first, LEAST_DAYS), PACE_DAYS),
        60.0 * eojeol / seconds if seconds > 0 else FIRST_EOJEOL_PER_MINUTE,
    )
