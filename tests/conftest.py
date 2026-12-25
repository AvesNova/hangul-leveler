import math
import resource
import sys
from pathlib import Path

import pytest

from leveler.learner.features import WordFeatureSource
from leveler.learner.model import LearnerModel
from leveler.text.analyser import Analyser, shared_analyser
from leveler.text.lexicon.table import Lexicon
from leveler.text.lexicon.words import WordIndex
from occasion_simulation import parametric_model
from reading_snapshots import page_snapshot_fields

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"

# The most resident memory the test process may ever hold, in MiB. A full run peaks near
# 1500 MiB, most of it the two Kiwi models (the default one and the reader's), which
# are loaded once each. A run above the budget fails: before the models and lexicons were shared
# a full run held 6.7 GiB, and several runs at once exhausted the machine's memory.
PEAK_MEMORY_BUDGET_MEBIBYTES = 2300


def peak_memory_mebibytes() -> float:
    """The largest resident set size this process has had (`ru_maxrss`: KiB on Linux, bytes
    on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def pytest_sessionfinish(session):
    """Fail a run whose process went over the memory budget, even if every test passed."""
    if peak_memory_mebibytes() > PEAK_MEMORY_BUDGET_MEBIBYTES and session.exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter):
    peak = peak_memory_mebibytes()
    usage = f"peak memory {peak:.0f} MiB (budget {PEAK_MEMORY_BUDGET_MEBIBYTES} MiB)"
    if peak <= PEAK_MEMORY_BUDGET_MEBIBYTES:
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
    dictionary word raises)."""
    no_dictionary = WordIndex()
    return lambda word, appearance: probability(no_dictionary.headword(word))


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


@pytest.fixture(autouse=True)
def reader_pages_stay_out_of_the_real_cache(monkeypatch, tmp_path):
    """Apps made with the default cache folder would save their built pages among the owner's."""
    from leveler.app.reader import Reader
    from leveler.learner.current import DEFAULT_CACHE_DIR

    page_file = Reader.page_file

    def test_page_file(reader, book: str, chapter: int) -> Path:
        if reader.settings.cache_dir == DEFAULT_CACHE_DIR:
            return tmp_path / "reader-pages" / f"{book}-{chapter}.json"
        return page_file(reader, book, chapter)

    monkeypatch.setattr(Reader, "page_file", test_page_file)


@pytest.fixture(autouse=True)
def no_preparation_thread_outlives_its_test(request):
    """A test that starts the server's preparation thread (app/preparer.py) stops it: a thread
    left looking would run the probes of the tests after it (their patched methods)."""
    import threading

    before = {thread for thread in threading.enumerate() if thread.name == "preparation"}
    yield
    left = [
        thread
        for thread in threading.enumerate()
        if thread.name == "preparation" and thread not in before and thread.is_alive()
    ]  # `Preparer.stop` joins its thread: one alive now was not stopped
    assert not left, f"{request.node.nodeid} left the preparation thread running"
