"""When failed work is tried again (preparation/retry.py): the kinds of failures, the slowing
probe of a provider that fails, shared by every book that waits for it."""

from datetime import UTC, datetime, timedelta

import pytest

from leveler.books.glossary.calls import CostCeilingReached, SpendingStopped
from leveler.preparation.outcomes import NETWORK_BACK, NETWORK_DOWN, read_outcomes
from leveler.preparation.retry import (
    CEILING,
    PROBE_TIMEOUT_SECONDS,
    failure_kind,
    free_retry_seconds,
    network_failed,
    network_state,
    probe,
    probed,
    waiting_providers,
)
from leveler.preparation.settings import PreparationSettings
from leveler.rewrite.providers import FREE, PERMANENT, POSSIBLY_PAID, ProviderError
from private_repo import current_format_repo

SETTINGS = PreparationSettings()
START = datetime(2026, 12, 26, 3, 0, tzinfo=UTC)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "temporary"))
    (tmp_path / "temporary").mkdir()
    return current_format_repo(tmp_path / "external")


def test_the_kind_of_a_failure_is_found_through_what_it_was_raised_from():
    assert failure_kind(ProviderError("HTTP 529", FREE, 529)) == FREE
    assert failure_kind(CostCeilingReached("spent")) == CEILING
    assert failure_kind(SpendingStopped("spent")) == CEILING  # a command's exit at its ceiling
    try:
        try:
            raise ProviderError("read timeout", POSSIBLY_PAID)
        except ProviderError as error:
            raise SystemExit("the step failed") from error
    except SystemExit as wrapped:
        assert failure_kind(wrapped) == POSSIBLY_PAID
    assert failure_kind(KeyError("a fault of the code")) == PERMANENT
    assert failure_kind(SystemExit(2)) == PERMANENT  # a bad command line


def test_the_probe_slows_from_seconds_to_hourly_with_spread_and_obeys_retry_after():
    middle = lambda: 0.5  # noqa: E731 - no spread
    assert [free_retry_seconds(t, None, SETTINGS, middle) for t in range(9)] == [
        1, 5, 15, 60, 300, 1200, 3600, 3600, 3600,
    ]  # fmt: skip
    assert free_retry_seconds(0, None, SETTINGS, lambda: 0.0) == pytest.approx(0.8)
    assert free_retry_seconds(6, None, SETTINGS, lambda: 1.0) == pytest.approx(4320)
    assert free_retry_seconds(0, 120, SETTINGS, middle) == 120


def test_one_probe_per_provider_shared_by_the_books_that_wait(repo):
    state = network_failed(repo, "story", "anthropic", None, SETTINGS, START)
    network_failed(repo, "other", "anthropic", None, SETTINGS, START + timedelta(seconds=1))
    network_failed(repo, "story", "anthropic", None, SETTINGS, START + timedelta(seconds=2))
    (waiting,) = waiting_providers(repo)
    assert waiting.books == ["story", "other"] and waiting.since == state.since
    assert [line["outcome"] for line in read_outcomes(repo, "story")] == [NETWORK_DOWN]
    assert not waiting.due(START) and waiting.due(START + timedelta(seconds=2))

    after = probed(repo, "anthropic", False, None, SETTINGS, START + timedelta(seconds=2))
    assert after.tries == 1 and not after.due(START + timedelta(seconds=3))
    assert after.due(START + timedelta(seconds=8))
    assert probed(repo, "anthropic", True, None, SETTINGS, START + timedelta(seconds=9)) is None
    assert network_state(repo, "anthropic") is None and waiting_providers(repo) == []
    for book in ("story", "other"):
        back = read_outcomes(repo, book)[-1]
        assert (back["outcome"], back["provider"], back["tries"]) == (NETWORK_BACK, "anthropic", 2)


def test_a_failure_soon_after_the_network_came_back_goes_on_from_the_probes_it_took(repo):
    network_failed(repo, "story", "anthropic", None, SETTINGS, START)
    for tries in range(4):
        probed(repo, "anthropic", tries == 3, None, SETTINGS, START + timedelta(minutes=tries))
    again = network_failed(repo, "story", "anthropic", None, SETTINGS, START + timedelta(minutes=5))
    assert again.tries == 4  # not every second again: a fault the probe does not see
    probed(repo, "anthropic", True, None, SETTINGS, START + timedelta(minutes=6))
    later = START + timedelta(hours=3)
    assert network_failed(repo, "story", "anthropic", None, SETTINGS, later).tries == 0


def test_another_private_repository_has_waitings_of_its_own(repo, tmp_path):
    copy = current_format_repo(tmp_path / "copy")
    network_failed(copy, "story", "anthropic", None, SETTINGS, START)
    assert waiting_providers(repo) == [] and len(waiting_providers(copy)) == 1


def test_a_probe_is_answered_by_any_reply_even_a_refusal(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    import httpx

    outcomes = []

    class Models:
        def list(self, limit):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    class Client:
        def __init__(self, **options):
            assert options == {"max_retries": 0, "timeout": PROBE_TIMEOUT_SECONDS}
            self.models = Models()

    monkeypatch.setattr(anthropic, "Anthropic", Client)
    request = httpx.Request("GET", "https://api.example/v1/models")

    def status(code, headers=None):
        response = httpx.Response(code, request=request, headers=headers or {})
        return anthropic.APIStatusError("x", response=response, body=None)

    outcomes[:] = [
        [],
        status(529, {"retry-after": "20"}),
        anthropic.APIConnectionError(request=request),
        status(401),
    ]
    assert probe("anthropic") == (True, None)
    assert probe("anthropic") == (False, 20)
    assert probe("anthropic") == (False, None)
    assert probe("anthropic") == (True, None)  # the network is there; the work stops for good
