"""The time a screen was hidden is stored with it and left out of the time spent on the item."""

from dataclasses import asdict

import pytest

from leveler.lanes.state import seconds_on_screen
from leveler.learner.screen_times import ScreenTime, ScreenTimes, visible_ms

SHOWN = "2026-12-03T09:14:05.100+09:00"
ANSWERED = "2026-12-03T11:14:09.100+09:00"


def test_hidden_time_is_left_out_of_a_screens_visible_time():
    # two hours and four seconds on show, all but four seconds of it with the phone locked
    screen = ScreenTime("answer", SHOWN, ANSWERED, 7_204_000, "known", hidden_ms=7_200_000)
    assert screen.visible_ms == 4_000
    assert visible_ms(1500, 0) == 1500


def test_a_screen_whose_hidden_time_was_not_measured_counts_whole():
    old = ScreenTime("answer", SHOWN, ANSWERED, 7_204_000, "known")
    assert old.hidden_ms is None and old.visible_ms == 7_204_000


def test_hidden_time_is_stored_and_read_back():
    screen = {
        "screen": "answer", "shown_at": SHOWN, "answered_at": ANSWERED, "duration_ms": 9000,
        "hidden_ms": 6000, "choice": "known",
    }  # fmt: skip
    record = {"session_started_at": SHOWN, "time_zone": "Asia/Seoul", "screens": [screen]}
    times = ScreenTimes.from_dict(record)
    assert times.screens[0].hidden_ms == 6000
    assert asdict(times)["screens"][0]["hidden_ms"] == 6000  # as it is logged
    assert ScreenTimes.from_dict(asdict(times)) == times
    without = {key: value for key, value in screen.items() if key != "hidden_ms"}
    assert ScreenTimes.from_dict(record | {"screens": [without]}).screens[0].hidden_ms is None


@pytest.mark.parametrize("hidden", [-1, 9001])
def test_hidden_time_outside_the_duration_is_refused(hidden):
    with pytest.raises(ValueError, match="hidden_ms must lie between 0 and duration_ms"):
        ScreenTime("answer", SHOWN, ANSWERED, 9000, "known", hidden_ms=hidden)


def test_an_items_seconds_on_screen_leave_out_hidden_time():
    measured = {"duration_ms": 9000, "hidden_ms": 6000}
    not_measured = {"duration_ms": 2500}  # a line from before hidden time was logged
    unmeasured_null = {"duration_ms": 500, "hidden_ms": None}  # a page loaded before then
    assert seconds_on_screen({"screens": [measured, not_measured, unmeasured_null]}) == 6.0
