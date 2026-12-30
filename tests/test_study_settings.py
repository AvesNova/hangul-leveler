"""The settings of the study blocks: kept on the server, checked when read and when saved."""

import json

import pytest

from leveler.study.settings import StoredSettings, StudySettings


def test_settings_persist_and_the_file_holds_only_what_was_set(tmp_path):
    path = tmp_path / "reader" / "study_settings.json"
    stored = StoredSettings(path)
    assert stored.load() == StudySettings()
    assert StudySettings().daily_commitment_seconds == 1800
    stored.change({"daily_commitment_minutes": 20})
    stored.change({"outside_minutes_per_day": 15.0})
    assert json.loads(path.read_text()) == {
        "daily_commitment_minutes": 20, "outside_minutes_per_day": 15.0,
    }  # fmt: skip
    again = StoredSettings(path).load()
    assert again.daily_commitment_seconds == 1200 and again.outside_minutes_per_day == 15
    assert StudySettings.from_dict(again.to_dict()) == again
    stored.change({"outside_minutes_per_day": None})
    assert stored.load().outside_minutes_per_day is None


@pytest.mark.parametrize(
    "values",
    [
        {"daily_minutes": 20},
        {"daily_commitment_minutes": "20"},
        {"daily_commitment_minutes": -1},
        {"daily_commitment_minutes": True},
        {"daily_commitment_minutes": None},
        {"held_back_share": 1.5},
        {"desired_retention": 1.0},
        {"leech_lapses": 2.5},
        {"days_ahead": 0},
        {"days_until_taught": 0},
    ],
)
def test_a_name_or_value_that_cannot_be_is_refused_and_nothing_is_saved(tmp_path, values):
    stored = StoredSettings(tmp_path / "study_settings.json")
    stored.change({"daily_commitment_minutes": 20})
    with pytest.raises(ValueError):
        stored.change(values)
    assert stored.load().daily_commitment_minutes == 20
