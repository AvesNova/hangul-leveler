import math
import os
import resource
import sys
import threading
from pathlib import Path

# One thread of linear algebra in each test process (read when numpy is first imported): the
# matrices of the tests are too small to gain from more, and the workers share the cores.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pytest

import committed_data  # noqa: F401 - sets the data folder, so before anything of leveler
from leveler.learner.features import WordFeatureSource
from leveler.learner.model import LearnerModel
from leveler.learner.own_words import is_own
from leveler.text.analyser import Analyser, shared_analyser
from leveler.text.lexicon.table import Lexicon
from leveler.text.lexicon.words import WordIndex
from occasion_simulation import parametric_model
from reading_snapshots import page_snapshot_fields

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"

# The most resident memory one test process may ever hold, in MiB. A worker of a parallel run peaks
# near 1450, the one process of a serial run, which runs every test, near 1750; about 700 of it are
# the two Kiwi models (the default one and the reader's), loaded once each. A run with a process
# above the budget fails: before the models and lexicons were shared, a full run held 6.7 GiB.
PEAK_MEMORY_BUDGET_MEBIBYTES = 2000

# A full run holds about 1.2 GiB a worker. All runs on the laptop share 20 GiB (README:
# Development): five workers leave room for two full runs and a run of single files at once.
MOST_WORKERS = 5

peaks_of_workers = pytest.StashKey[dict[str, float]]()


def pytest_xdist_auto_num_workers(config) -> int:
    """How many processes `-n auto`, the default (pyproject.toml), means: `MOST_WORKERS`, or one
    less than the cores of a small machine; for named files at most one each, and for one file this
    process alone, which has no workers to start."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    workers = min(MOST_WORKERS, cores - 1)
    named = {argument.split("::")[0] for argument in config.args}
    if all(name.endswith(".py") for name in named):
        workers = min(workers, len(named))
    return workers if workers > 1 else 0


def peak_memory_mebibytes() -> float:
    """The largest resident set size this process has had (`ru_maxrss`: KiB on Linux, bytes
    on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def pytest_configure(config):
    config.stash[peaks_of_workers] = {}


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """In the process that started the workers: keep the peak a worker reports as it ends."""
    output = getattr(node, "workeroutput", {})  # a worker that crashed has none
    if "peak_memory" in output:
        node.config.stash[peaks_of_workers][node.gateway.id] = output["peak_memory"]


def peak_of_each_process(config) -> dict[str, float]:
    """The peak of every process that ran tests, by its name."""
    return config.stash[peaks_of_workers] or {"this process": peak_memory_mebibytes()}


def pytest_sessionfinish(session):
    """Fail a run in which a process went over its memory budget, even if every test passed."""
    if hasattr(session.config, "workeroutput"):  # a worker: the starting process judges
        session.config.workeroutput["peak_memory"] = peak_memory_mebibytes()
        return
    peak = max(peak_of_each_process(session.config).values())
    if peak > PEAK_MEMORY_BUDGET_MEBIBYTES and session.exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter, config):
    peaks = peak_of_each_process(config)
    highest = max(peaks, key=peaks.get)
    usage = (
        f"peak memory {peaks[highest]:.0f} MiB in {highest} (budget "
        f"{PEAK_MEMORY_BUDGET_MEBIBYTES} MiB a process), the peaks of all {len(peaks)} together "
        f"{sum(peaks.values()):.0f} MiB"
    )
    if peaks[highest] <= PEAK_MEMORY_BUDGET_MEBIBYTES:
        terminalreporter.write_line(usage)
        return
    terminalreporter.write_sep("=", "memory budget exceeded", red=True, bold=True)
    terminalreporter.write_line(
        f"{usage}: the run fails. Something holds memory it used to share or release: look "
        "for a Kiwi model, a lexicon or a dictionary table loaded once per test or per reader "
        "(tests/conftest.py, README: Development).",
        red=True,
    )


@pytest.fixture(scope="session")
def analyser() -> Analyser:
    return shared_analyser()


@pytest.fixture(scope="session")
def lexicon_path(tmp_path_factory) -> Path:
    """A lexicon built only from files committed to the repo (TOPIK), so tests do not
    depend on whether the private data checkout is present."""
    from leveler.cli import build_lexicon

    out = tmp_path_factory.mktemp("lex") / "lexicon.csv"
    build_lexicon(
        out,
        priority="topik",
        only="topik",
    )
    return out


@pytest.fixture(scope="session")
def lexicon(lexicon_path) -> Lexicon:
    return Lexicon.load(lexicon_path)


def first_appearance(probability):
    """A word probability for the scorer from a per-spelling model without repeat readouts:
    every appearance reads like the first, and the distinct word the scorer asks about is read
    as its spelling (the test lexicons have no dictionary, so every word is a spelled one; a
    dictionary word raises). A name has no probability."""
    no_dictionary = WordIndex()
    return lambda word, unit_word, appearance: (
        None if is_own(word) else probability(no_dictionary.headword(word))
    )


def cutoff_model(lexicon: Lexicon, rank: int) -> LearnerModel:
    """A learner model that knows (P about 1) words ranked up to `rank` and not the rest."""
    steepness = 100.0
    return parametric_model(
        WordFeatureSource(lexicon, {}), steepness * math.log(rank + 0.5), -steepness
    )


@pytest.fixture(scope="session")
def learner_args(lexicon, tmp_path_factory) -> list[str]:
    """Command-line arguments that make the CLI fit a learner model from a synthetic answer log:
    every 20th ranked lemma of the small test lexicon is "known" if its rank is at most 3000."""
    from leveler.learner.observations import FollowUp, Observation, append_records

    directory = tmp_path_factory.mktemp("learner")

    def row(identifier, word, answer, real=True):
        return Observation(
            id=identifier,
            time="2026-01-01T00:00:00+00:00",
            source="synthetic",
            kind="vocabulary_answer",
            word=word,
            part_of_speech=None,
            is_real_word=real,
            answer_scale="know_familiar_new",
            answer=answer,
            response_ms=None,
            purpose="general",
            selection=None,
            follow_up=FollowUp.none(),
            screen_times=None,
        )

    ranked = sorted((min(e.rank for e in es if e.rank), w) for w, es in lexicon.by_lemma.items()
                    if any(e.rank for e in es))  # fmt: skip
    rows = [
        row(f"r{i}", word, "know" if rank <= 3000 else "new")
        for i, (rank, word) in enumerate(ranked[::20])
    ]
    rows += [row(f"m{i}", f"fake{i}", "new", real=False) for i in range(40)]
    log = directory / "observations.jsonl"
    append_records(log, rows)
    facts = directory / "facts.json"
    facts.write_text("{}", encoding="utf-8")
    return [
        "--observations", str(log), "--facts", str(facts), "--cache-dir", str(directory / "cache")
    ]  # fmt: skip


@pytest.fixture(scope="session")
def joint_learner_args(learner_args, tmp_path_factory) -> list[str]:
    """A simulated learner with both reading outcomes and verified quiz responses."""
    from dataclasses import replace
    from datetime import UTC, datetime
    from uuid import uuid4

    from leveler.learner.observations import FollowUp, append_records, read_observations
    from leveler.learner.reading_events import ReadingEvent
    from private_repo import current_format_repo

    private = current_format_repo(tmp_path_factory.mktemp("joint"))
    log = private / "learner" / "observations.jsonl"
    observations = read_observations(Path(learner_args[1]))
    words = [row for row in observations if row.is_real_word]
    append_records(
        log,
        (
            replace(
                row,
                follow_up=FollowUp(
                    "self_test",
                    1.0,
                    True,
                    None,
                    "match" if row.answer == "know" else "unrecognized",
                    "conditioned",
                ),
            )
            for row in words
        ),
    )
    path = private / "reader" / "events.jsonl"
    path.parent.mkdir()
    measured = {f"0:{index}": row for index, row in enumerate(words)}
    page = dict(
        visit=uuid4(),
        page_view=uuid4(),
        book="synthetic",
        chapter=0,
        version="d" * 16,
        time=datetime(2026, 1, 1, tzinfo=UTC),
        start=0,
        end=len(measured),
    )
    with path.open("w", encoding="utf-8") as file:

        def append(kind, elapsed, **fields):
            event = ReadingEvent(id=uuid4(), kind=kind, elapsed_ms=elapsed, **page, **fields)
            file.write(event.model_dump_json(exclude_none=True) + "\n")

        append(
            "shown",
            0,
            baseline=dict.fromkeys(measured),
            **page_snapshot_fields({key: row.word for key, row in measured.items()}),
        )
        # two seconds on screen for each word: read, not flipped past
        for index, (key, row) in enumerate(measured.items(), start=1):
            if row.answer != "know":
                append("tap", 2000 * index, word=key)
        append("advance", 2000 * (len(measured) + 1))

    return [
        "--observations",
        str(log),
        "--facts",
        learner_args[3],
        "--cache-dir",
        str(private / "cache"),
    ]


@pytest.fixture
def coarse_new_card_forecasts(monkeypatch):
    """The review load of a new card forecast from few courses. In a short log every answer moves
    the recall correction, so the forecast is made again after each. The process keeps forecasts
    without their number of courses: the coarse ones are dropped after the test."""
    from leveler.study import review_load

    monkeypatch.setattr(review_load, "_NEW_CARD_PATHS", 40)
    review_load._new_card_showings.cache_clear()
    yield
    review_load._new_card_showings.cache_clear()


@pytest.fixture
def no_recall_correction(monkeypatch):
    """Forecasts of the review load that go by FSRS's recall as it is, so that an answer changes
    the forecast of its own card alone: for tests of many blocks that are not about the load."""
    from leveler.study.recall_correction import RecallCorrection

    monkeypatch.setattr(
        RecallCorrection, "from_cards", classmethod(lambda correction, cards, steps: correction())
    )


@pytest.fixture(autouse=True)
def reader_pages_are_built_by_each_test(monkeypatch, tmp_path):
    """Apps made with the default cache folder would find the pages built in the tests before."""
    from leveler.app.reader import Reader
    from leveler.learner.current import DEFAULT_CACHE_DIR

    page_file = Reader.page_file

    def test_page_file(reader, book: str, chapter: int) -> Path:
        if reader.settings.cache_dir == DEFAULT_CACHE_DIR:
            return tmp_path / "reader-pages" / f"{book}-{chapter}.json"
        return page_file(reader, book, chapter)

    monkeypatch.setattr(Reader, "page_file", test_page_file)


@pytest.fixture
def no_results_computed(monkeypatch):
    """For tests that start the whole app and do not look at the results page. Starting it starts
    the page's computation, half a minute of model fits in a thread."""
    monkeypatch.setattr("leveler.app.main.compute_results", lambda settings: None)


# The server's threads that work for long: the preparation (app/preparer.py) and the computation
# of the results page (app/computing.py).
THREADS_THAT_END_WITH_THEIR_TEST = ("preparation", "results")


@pytest.fixture(autouse=True)
def no_server_thread_outlives_its_test(request):
    """A test that starts one of these threads stops it or waits for it. A preparation left looking
    would run the probes of the tests after it (their patched methods), and model fits left running
    make the tests after them many times slower."""
    before = set(threading.enumerate())
    yield
    left = [
        thread
        for thread in threading.enumerate()
        if thread.name in THREADS_THAT_END_WITH_THEIR_TEST and thread not in before
    ]
    for thread in left:
        thread.join(timeout=1)  # one that has done its work may still be ending
    alive = sorted(thread.name for thread in left if thread.is_alive())
    assert not alive, f"{request.node.nodeid} left threads running: {', '.join(alive)}"
