"""What made a retold section is known in full and stored with the section (rewrite/made_by.py)."""

import dataclasses
import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest

from leveler import paths
from leveler.app.settings import AppSettings
from leveler.errors import Refusal
from leveler.learner.lasting_count import TextRead
from leveler.rewrite.library import Library
from leveler.rewrite.made_by import NOT_RECORDED, check_same_settings
from leveler.rewrite.plan import PlanSettings
from leveler.rewrite.roles import RoleSettings
from leveler.rewrite.run import SECTIONS_FILE, continue_run, rewrite_sections
from leveler.rewrite.sections import Section, SectionSizes
from leveler.stored import read_jsonl
from test_rewrite_loop import MADE_BY, SOURCE, _arm, _calls, _scorer


def _retell(run_dir, made_by, limit=None) -> list[dict]:
    sections = [Section(0, "장", 1, 2, SOURCE), Section(0, "장", 2, 2, ("민지는 잤다",))]
    rewrite_sections(
        sections, _scorer(), _calls(run_dir), made_by, "책", lambda chapter: (),
        {section.id: _arm(section) for section in sections}, limit,
        lambda records: None, lambda message: None,
    )  # fmt: skip
    return read_jsonl(run_dir / SECTIONS_FILE)


def test_each_section_keeps_its_own_learner_model_and_commit(tmp_path):
    """Nothing but the learner model and the commit changes between the two sections."""
    _retell(tmp_path, MADE_BY, limit=1)
    later = dataclasses.replace(
        MADE_BY, learner_version=4, learner_fingerprint="a later fit", code_commit="a later commit"
    )
    first, second = _retell(tmp_path, later)
    assert first["made_by"] == MADE_BY.to_json()
    assert second["made_by"] == later.to_json()
    assert first["made_by"]["learner_model"] == {"version": 3, "fingerprint": "a fit"}
    assert second["made_by"]["learner_model"] == {"version": 4, "fingerprint": "a later fit"}


@pytest.mark.parametrize(
    "missing", ["book", "learner_fingerprint", "code_commit", "prompt_version"]
)
def test_a_section_cannot_be_written_when_part_of_what_makes_it_is_unknown(missing):
    for unknown in (None, ""):
        with pytest.raises(ValueError, match=missing):
            dataclasses.replace(MADE_BY, **{missing: unknown})


def test_the_roles_recorded_are_those_that_make_the_calls(tmp_path):
    others = {**MADE_BY.roles, "rewriter": RoleSettings(model="another")}
    with pytest.raises(ValueError, match="roles"):
        _retell(tmp_path, dataclasses.replace(MADE_BY, roles=others))
    assert not (tmp_path / SECTIONS_FILE).exists()


@pytest.mark.parametrize(
    ("name", "other"),
    {
        "book": "another",
        "prompt_version": "another",
        "roles": {**MADE_BY.roles, "editor": RoleSettings(model="another")},
        "section_sizes": SectionSizes(target=900),
        "budget": dataclasses.replace(MADE_BY.budget, far_rate=99.0),
        "plan": PlanSettings(free_tap=0.9),
        "retelling": {"passes": ("draft",)},
    }.items(),
)
def test_a_change_of_any_setting_is_noticed_in_any_section(tmp_path, name, other):
    changed = {"id": "s1", "made_by": dataclasses.replace(MADE_BY, **{name: other}).to_json()}
    same = {"id": "s2", "made_by": MADE_BY.to_json()}
    for records in ([changed, same], [same, changed]):
        with pytest.raises(Refusal, match=f"s1 with different {name};"):
            check_same_settings(tmp_path, records, MADE_BY)


def test_a_run_may_add_to_sections_of_its_own_settings_only(tmp_path):
    own = {"id": "s1", "made_by": MADE_BY.to_json()}
    newer_model = dataclasses.replace(MADE_BY, learner_version=4, code_commit="later")
    check_same_settings(tmp_path, [own], newer_model)
    other_prompts = dataclasses.replace(MADE_BY, prompt_version="other")
    with pytest.raises(Refusal, match="s1 with different prompt_version"):
        check_same_settings(tmp_path, [own], other_prompts)
    check_same_settings(tmp_path, [{**own, "continued_from": "an earlier run"}], other_prompts)
    unknown = {"id": "s1", "made_by": {**MADE_BY.to_json(), "plan": NOT_RECORDED}}
    with pytest.raises(Refusal, match="different plan"):
        check_same_settings(tmp_path, [unknown], MADE_BY)


def test_a_continued_section_keeps_what_made_it(tmp_path):
    earlier, new = tmp_path / "earlier", tmp_path / "new"
    new.mkdir()
    (written, _) = _retell(earlier, MADE_BY)
    continue_run(new, earlier)
    copied = read_jsonl(new / SECTIONS_FILE)[0]
    assert copied["made_by"] == written["made_by"] and copied["continued_from"] == str(earlier)


def test_the_commit_is_the_one_the_process_started_with(monkeypatch):
    first = paths.git_commit()
    moved_on = lambda *a, **o: pytest.fail("asked again")  # noqa: E731
    monkeypatch.setattr(paths.subprocess, "run", moved_on)
    assert paths.git_commit() == first


class Fit:
    """A fit whose forecasts are its own number."""

    def __init__(self, number: int):
        self.number, self.fingerprint = number, f"fit {number}"
        self.read = TextRead({}, {})

    def forecast_reading(self, before, units, book):
        return [self.number] * len(units)

    def words_of_spellings(self, spellings):
        return spellings

    def passed_meetings(self, words):
        return [self.number + len(word) for word in words]

    def reading(self, words, passed, book):
        assert passed == self.passed_meetings(words)  # as of now, by this fit
        return np.full(len(words), self.number)


def _library(tmp_path, learner) -> Library:
    library = Library(AppSettings(data_dir=tmp_path, private_repo=tmp_path))
    library.reader = SimpleNamespace(
        learner=learner, glossary=lambda book: None, read_before=lambda book: False
    )
    return library


def test_a_command_scores_with_one_fit_and_names_that_one(tmp_path):
    """Evidence logged while the command runs makes the reader fit again."""
    numbers = itertools.count(5)
    library = _library(tmp_path, lambda: Fit(next(numbers)))
    book = tmp_path / "books" / "story" / "book.md"
    for _ in range(2):
        assert library.scorer(book, []).forecast_reading((), ["a unit"]) == [5]
        assert library.tap_chances(book)(["학교"]) == [1 - 5]
        assert library.learner_fingerprint() == "fit 5"
    with pytest.raises(Refusal):
        _library(tmp_path, lambda: None).learner_fingerprint()


def test_what_made_a_section_reads_back_from_json_as_it_is_compared():
    assert json.loads(json.dumps(MADE_BY.to_json())) == MADE_BY.to_json()
