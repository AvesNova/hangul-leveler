"""A section's preparation stored ahead (prepared.py) and used by the writer of the section."""

import dataclasses
import json

import pytest

from leveler.rewrite.loop import Context, prepare_section, rewrite_section
from leveler.rewrite.prepared import (
    Preparation,
    PreparationFileError,
    fingerprint,
    load_preparation,
    preparation_path,
    store_preparation,
)
from leveler.rewrite.roles import DEFAULT_ROLES, RoleSettings
from leveler.rewrite.run import section_record
from leveler.rewrite.sections import Section
from test_rewrite_loop import BUDGET, MADE_BY, SOURCE, _arm, _calls, _scorer

SECTION = Section(0, "장", 1, 1, SOURCE)
CONTEXT = Context("책", ("민지",))
CURRENT = fingerprint(DEFAULT_ROLES, CONTEXT.names)


def _preparation(tmp_path) -> Preparation:
    return prepare_section(_calls(tmp_path), SECTION, CONTEXT)


def _retold(tmp_path, preparation=None):
    calls = _calls(tmp_path)
    result = rewrite_section(
        calls, _scorer(), BUDGET, SECTION, CONTEXT, _arm(SECTION), (), preparation
    )
    return calls, result


def test_a_preparation_reads_back_from_its_file_as_it_was_made(tmp_path):
    made = _preparation(tmp_path / "made")
    assert made.cost_usd > 0
    store_preparation(tmp_path / "prepared", SECTION, CURRENT, made)
    stored = json.loads(preparation_path(tmp_path / "prepared", SECTION).read_text())
    assert stored["section_id"] == SECTION.id and stored["fingerprint"] == CURRENT
    assert stored["cost_usd"] == made.cost_usd and "made" in stored
    loaded = load_preparation(tmp_path / "prepared", SECTION, CURRENT)
    assert loaded == made and loaded.facts == made.facts and loaded.quiz == made.quiz
    assert [p.name for p in (tmp_path / "prepared").iterdir()] == [f"{SECTION.id}.json"]


def test_a_section_with_a_stored_preparation_makes_no_preparation_call_and_the_same_record(
    tmp_path,
):
    calls, own = _retold(tmp_path / "own")
    stored = Preparation.from_json(json.loads(json.dumps(_preparation(tmp_path / "p").to_json())))
    calls_with, with_stored = _retold(tmp_path / "with", stored)
    for role in ("fact_writer", "fact_auditor", "quiz_writer"):
        assert role in calls.providers and role not in calls_with.providers
    own_record = section_record(own, MADE_BY, calls.budget.spent)
    cost = calls_with.budget.spent + with_stored.prepared_cost
    stored_record = section_record(with_stored, MADE_BY, cost)
    for record in (own_record, stored_record):
        del record["finished"]
    assert stored_record["cost_usd"] == pytest.approx(own_record["cost_usd"], abs=1e-4)
    del own_record["cost_usd"], stored_record["cost_usd"]
    assert stored_record == own_record


def test_a_stored_preparations_cost_counts_against_the_sections_cost_limit(tmp_path):
    expensive = dataclasses.replace(_preparation(tmp_path / "p"), cost_usd=0.5)  # limit: 0.30
    calls, result = _retold(tmp_path / "run", expensive)
    assert [a.kind for a in result.attempts] == ["draft"]  # the fix pass did not start
    stopped = result.plan["choices"][-1]
    assert stopped["kind"] == "stopped_at_cost_limit" and stopped["spent_usd"] >= 0.5
    assert result.prepared_cost == 0.5 and calls.budget.spent < 0.5  # not spent by these calls


def test_a_preparation_made_by_other_settings_prompts_or_names_is_not_used(tmp_path):
    made = _preparation(tmp_path / "p")
    directory = tmp_path / "prepared"
    store_preparation(directory, SECTION, CURRENT, made)
    other_model = {**DEFAULT_ROLES, "fact_writer": RoleSettings(model="another-model")}
    assert load_preparation(directory, SECTION, fingerprint(other_model, CONTEXT.names)) is None
    assert load_preparation(directory, SECTION, fingerprint(DEFAULT_ROLES, ("someone",))) is None
    changed_prompt = json.loads(json.dumps(CURRENT))
    changed_prompt["prompts"]["quiz"] = "0123456789ab"
    assert load_preparation(directory, SECTION, changed_prompt) is None
    # the rewriter's settings are no part of a preparation
    rewriter = {**DEFAULT_ROLES, "rewriter": RoleSettings(model="another-model")}
    assert load_preparation(directory, SECTION, fingerprint(rewriter, CONTEXT.names)) == made
    other_section = Section(0, "장", 1, 1, ("다른 글",))
    assert load_preparation(directory, other_section, CURRENT) is None
    store_preparation(directory, SECTION, changed_prompt, made)  # replaced by a newer one
    assert load_preparation(directory, SECTION, CURRENT) is None
    assert load_preparation(directory, SECTION, changed_prompt) == made


def test_a_file_that_does_not_parse_or_lacks_a_field_raises(tmp_path):
    directory = tmp_path / "prepared"
    path = preparation_path(directory, SECTION)
    store_preparation(directory, SECTION, CURRENT, _preparation(tmp_path / "p"))
    good = json.loads(path.read_text())
    path.write_text('{"section_id": ')
    with pytest.raises(PreparationFileError, match="malformed"):
        load_preparation(directory, SECTION, CURRENT)
    for field in ("cost_usd", "quiz_written", "fact_audits", "fingerprint"):
        path.write_text(json.dumps({k: v for k, v in good.items() if k != field}))
        with pytest.raises(PreparationFileError, match="malformed"):
            load_preparation(directory, SECTION, CURRENT)
    path.write_text(json.dumps({**good, "section_id": "ch09-s09-other"}))
    with pytest.raises(PreparationFileError, match="holds the preparation of"):
        load_preparation(directory, SECTION, CURRENT)
