"""What the preparation relies on from the processes it starts and the runs they continue: a
reading run that goes on when its settings change, a work process detached from the server, a
stored preparation used only by its own section, and a piece stopped midway that pays for
nothing twice."""

import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace

import pytest

from leveler.cli import main
from leveler.errors import Refusal
from leveler.preparation import work
from leveler.preparation.ledger import ledger_path, read_ledger
from leveler.preparation.parts import QUESTIONS
from leveler.preparation.settings import PreparationSettings
from leveler.preparation.work import start_process
from leveler.rewrite import roles
from leveler.rewrite.prepared import PREPARED_DIR, load_preparation, store_preparation
from leveler.rewrite.prompts import ANSWER_FROM_TEXT_SYSTEM, PLAN_REWRITER_SYSTEM
from leveler.rewrite.providers import Completion, FakeProvider
from leveler.rewrite.run import start_run
from leveler.rewrite.sections import Section
from test_preparation_work import BOOK, Pipeline
from test_rewrite_loop import _model


def test_a_reading_run_keeps_going_when_its_settings_change(tmp_path):
    start_run(tmp_path, {"book": "story", "prompt_version": "a", "budget": {"caps": (1, 2)}})
    start_run(tmp_path, {"book": "story", "prompt_version": "a", "budget": {"caps": (1, 2)}})
    with pytest.raises(Refusal, match="different prompt_version"):
        start_run(tmp_path, {"book": "story", "prompt_version": "b", "budget": {"caps": (1, 2)}})
    changed = {"book": "story", "prompt_version": "b", "budget": {"caps": (1, 2)}}
    start_run(tmp_path, changed, settings_may_change=True)  # as the preparation's retelling
    assert json.loads((tmp_path / "config.json").read_text())["prompt_version"] == "b"
    assert json.loads((tmp_path / "config-history.jsonl").read_text())["prompt_version"] == "a"


def test_a_run_resumes_when_its_config_has_a_setting_that_no_longer_exists(tmp_path):
    start_run(tmp_path, {"book": "story", "rounds": 3})
    start_run(tmp_path, {"book": "story"})  # no SystemExit: `rounds` is not compared
    assert not (tmp_path / "config-history.jsonl").exists()


def test_a_detached_work_process_is_not_our_child_and_gets_the_log_and_the_environment(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LEVELER_TEST_VALUE", "kept-unchanged")
    log = tmp_path / "logs" / "preparation.log"
    log.parent.mkdir()
    log.write_text("earlier line\n")
    program = (
        "import os, time\n"
        "print('marker', os.getpid(), os.getppid(), os.getsid(0), "
        "os.environ['LEVELER_TEST_VALUE'], flush=True)\n"
        "time.sleep(0.5)\n"
    )
    start_process([sys.executable, "-c", program], log)
    deadline = time.time() + 30
    while "marker" not in log.read_text() and time.time() < deadline:
        time.sleep(0.05)
    lines = log.read_text().splitlines()
    assert lines[0] == "earlier line"  # appended, not overwritten
    _, pid, parent, session, value = lines[1].split()
    try:
        assert int(parent) != os.getpid()  # not our child: a server stop leaves it alone
        assert int(session) == int(pid) != os.getsid(0)  # a session of its own
        assert value == "kept-unchanged"
        ancestor = int(parent)
        while ancestor > 1:
            assert ancestor != os.getpid()
            ancestor = int(
                subprocess.run(
                    ["ps", "-o", "ppid=", "-p", str(ancestor)], capture_output=True, text=True
                ).stdout.strip()
                or 0
            )
    finally:
        try:
            os.kill(int(pid), 15)
        except ProcessLookupError:
            pass


def test_a_stored_preparation_of_a_section_no_longer_planned_is_not_used(tmp_path):
    class Stored:  # what a preparation stores; its parts do not matter here
        def to_json(self) -> dict:
            return {}

    before = Section(0, "첫 장", 1, 2, ("문단 하나.", "문단 둘."))
    path = store_preparation(tmp_path, before, {"roles": "now"}, Stored())
    assert path.is_file()
    # the chapter was cut otherwise: its first section is one paragraph now, another section
    after = Section(0, "첫 장", 1, 3, ("문단 하나.",))
    assert after.id != before.id
    assert load_preparation(tmp_path, after, {"roles": "now"}) is None


def test_a_piece_stopped_midway_and_started_again_pays_for_nothing_twice(
    tmp_path, monkeypatch, lexicon_path
):
    def prepare(directory, crash: bool, questions_ceiling: float | None = None):
        """The book prepared with calls of real (fake) costs; `crash`: the process is stopped
        at the first fact check of a section's questions, after the replies before it were
        stored, and the piece is started again (`prepare retry`)."""
        directory.mkdir()
        asked: list = []
        crashed: list = []

        def model(system, messages):
            asked.append((system, json.dumps(messages, ensure_ascii=False)))
            retold = any(s.startswith(PLAN_REWRITER_SYSTEM[:40]) for s, _ in asked)
            checking = system.startswith(ANSWER_FROM_TEXT_SYSTEM[:40])
            if crash and checking and not retold and not crashed:
                crashed.append(asked[-1])  # asked for, never answered
                raise RuntimeError("the process was stopped")
            reply = _model(system, messages)
            text = reply.text if isinstance(reply, Completion) else reply
            return Completion(text, "claude-opus-5-5", "end_turn", PRICED_USAGE)

        with monkeypatch.context() as patch:
            pipeline = Pipeline(directory, patch, lexicon_path)
            # the book's ceiling out of the way: these calls cost more than real ones
            base = replace(PreparationSettings(), book_base_usd=100.0)
            tight = {**base.ceilings_usd}
            if questions_ceiling is not None:
                tight[QUESTIONS] = questions_ceiling
            patch.setattr(work, "preparation_settings", lambda: replace(base, ceilings_usd=tight))
            patch.setattr(roles, "make_provider", lambda name, m, **o: FakeProvider(m, fn=model))
            pipeline.check()
            if crash:
                assert crashed and pipeline.ready() < 7  # the piece stopped
                main(["prepare", "retry", BOOK, "--private-repo", str(pipeline.repo)])
                pipeline.check()  # started again: every reply of the first process is reused
            assert pipeline.ready() == 7  # no piece stopped at its ceiling
            prepared = {
                path.name: json.loads(path.read_text())
                for path in (pipeline.run_dir / PREPARED_DIR).iterdir()
            }
            ledger = read_ledger(ledger_path(pipeline.repo, BOOK))
        return Counter(asked), crashed, prepared, ledger

    whole, _, whole_prepared, whole_ledger = prepare(tmp_path / "whole", False)
    # the questions' ceiling as tight as the uninterrupted preparation allows: what the
    # costliest section's questions cost, and room for one more call (the ceiling's check)
    sections = Counter()
    for line in whole_ledger:
        assert line["part"] == QUESTIONS
        sections[line["label"].split("/")[0]] += line["cost_usd"]
    tight = max(sections.values()) + max(line["cost_usd"] for line in whole_ledger)
    assert tight < PreparationSettings().ceilings_usd[QUESTIONS]
    again, crashed, prepared, ledger = prepare(tmp_path / "stopped", True, tight)
    # the two processes together asked what one uninterrupted preparation asks, made the same
    # (the same facts and quizzes), and cost the same, in the stored preparations and the
    # ledger: a reused reply counts at its recorded cost, and the ledger's spend is not counted
    # again on top of it (with it, the piece started again would stop at its tight ceiling)
    assert again - Counter(crashed) == whole
    assert set(prepared) == set(whole_prepared)
    for name, stored in prepared.items():
        expected = whole_prepared[name]
        assert stored["cost_usd"] == pytest.approx(expected["cost_usd"]) and stored["cost_usd"]
        del stored["made"], expected["made"]  # when
        assert stored == expected
    total = sum(line["cost_usd"] for line in ledger)
    assert total == pytest.approx(sum(line["cost_usd"] for line in whole_ledger)) and total > 0


PRICED_USAGE = {"input_tokens": 2000, "output_tokens": 400}  # a call of a few cents
