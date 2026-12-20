"""Calls made at the same time: results in order, errors raised after everything has finished."""

import threading

import pytest

from leveler.rewrite.together import Pending, run_together

WAIT_SECONDS = 5


def test_results_come_back_in_the_order_given_whichever_finishes_first():
    second_done = threading.Event()

    def first():
        assert second_done.wait(WAIT_SECONDS)
        return "first"

    def second():
        second_done.set()
        return "second"

    assert run_together([first, second]) == ["first", "second"]
    assert run_together([]) == []


def test_the_first_error_in_order_is_raised_after_all_have_finished():
    finished = []

    def fails(message):
        def task():
            raise ValueError(message)

        return task

    def slow():
        threading.Event().wait(0.2)
        finished.append("slow")

    with pytest.raises(ValueError, match="one"):
        run_together([fails("one"), slow, fails("two")])
    assert finished == ["slow"]


def test_a_pending_result_is_waited_for_and_its_error_raised_at_each_read():
    release = threading.Event()
    pending = Pending(lambda: release.wait(WAIT_SECONDS) and 7)
    release.set()
    assert pending.result() == 7 and pending.result() == 7

    def fail():
        raise ValueError("broken")

    failing = Pending(fail)
    for _ in range(2):
        with pytest.raises(ValueError, match="broken"):
            failing.result()
