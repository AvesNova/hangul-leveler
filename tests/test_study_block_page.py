"""The study page's exchange with the server (static/study_block_flow.js) and the screens of an item
(static/quiz_screens.js): their tests are JavaScript (tests/js), run here with Node's test runner so
the usual suite covers them."""

import shutil
import subprocess
from pathlib import Path

import pytest

TESTS = Path(__file__).parent / "js"


def run_with_node(name: str, tests: int) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.fail("node is needed to test the study page (tests/js)")
    run = subprocess.run(
        [node, "--test", str(TESTS / name)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "# fail 0" in run.stdout and f"# pass {tests}\n" in run.stdout


def test_the_page_sends_in_order_waits_when_it_must_and_loses_nothing():
    run_with_node("study_block_flow.test.mjs", 30)


def test_the_back_shows_the_dictionary_form_of_an_inflected_word():
    run_with_node("item_screens.test.mjs", 5)
