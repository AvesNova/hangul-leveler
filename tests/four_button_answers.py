"""The answers of a test's quiz log given again on the four buttons."""

from dataclasses import replace
from pathlib import Path

from leveler.learner.observations import FOUR_BUTTON_SCALE, append_records, read_observations

FOUR_BUTTON_TAP = {"know": "known", "new": "unknown"}


def add_four_button_answers(observations: Path) -> None:
    """Append every answer about a real word again, on the four buttons. Without such answers the
    model says 0.25 of every word, and what is uncertain about them is rounding error."""
    append_records(
        observations,
        [
            replace(
                row,
                id=f"four-{row.id}",
                time="2026-02-01T00:00:00+00:00",
                answer_scale=FOUR_BUTTON_SCALE,
                answer=FOUR_BUTTON_TAP[row.answer],
            )
            for row in read_observations(observations)
            if row.is_real_word
        ],
    )
