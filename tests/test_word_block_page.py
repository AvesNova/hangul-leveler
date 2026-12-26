"""The word block page's exchange with the server (static/word_block_flow.js): its tests are
JavaScript (tests/js/word_block_flow.test.mjs), run here with Node's test runner so the usual
suite covers them."""

import shutil
import subprocess
from pathlib import Path

import pytest

TESTS = Path(__file__).parent / "js" / "word_block_flow.test.mjs"


def test_the_page_sends_in_order_waits_when_it_must_and_loses_nothing():
    node = shutil.which("node")
    if node is None:
        pytest.fail("node is needed to test the word block page (tests/js)")
    run = subprocess.run(
        [node, "--test", str(TESTS)], capture_output=True, text=True, timeout=120, check=False
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "# fail 0" in run.stdout and "# pass 19" in run.stdout
