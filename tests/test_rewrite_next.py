"""`rewrite next` with a scripted fake model: the next section prepared beside the retelling."""

import argparse
import json
import threading
from collections import Counter
from types import SimpleNamespace

import pytest

from leveler.books.blocks import reader_chapters, text_version
from leveler.books.glossary import rewrite_view
from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.books.glossary.calls import CostCeilingReached
from leveler.books.rewritten import REWRITE_FILE
from leveler.books.word_record import RECORDS_DIR, SectionRecord, save_record
from leveler.preparation.outcomes import MADE_WITHOUT_MODEL, last_failures, last_outcomes
from leveler.preparation.states import RECORD_WITHOUT_MODEL, book_status, ready_prefix
from leveler.rewrite import ahead, cli, meanings, roles
from leveler.rewrite import library as library_module
from leveler.rewrite.breaks import has_ratings, save_ratings
from leveler.rewrite.meanings import DEFAULT_LANGUAGES
from leveler.rewrite.plan import SectionPlan
from leveler.rewrite.planned import PlanArm
from leveler.rewrite.prepared import PREPARED_DIR, fingerprint, load_preparation
from leveler.rewrite.prompts import FACTS_SYSTEM, PLAN_DRAFT_FORMAT
from leveler.rewrite.providers import FakeProvider, content_text
from leveler.rewrite.roles import Calls, roles_with
from leveler.rewrite.run import SECTIONS_FILE, read_records, rewrite_sections, write_book
from test_rewrite_loop import BUDGET, WAIT_SECONDS, _model, _scorer

BOOK = "story"
SIZES = "20,10,40"  # eojeol: a chapter of four paragraphs of ten is two sections of two
NAMES = ("민지",)


def _paragraph(number: int, words: int = 10) -> str:
    return " ".join([f"문단{number}", *(f"말{number}{index:02d}" for index in range(words - 1))])


def _book_text() -> str:
    first = "\n\n".join(_paragraph(n) for n in range(4))  # chapter 0: sections of 0-1 and 2-3
    second = "\n\n".join(_paragraph(n) for n in (4, 5))  # chapter 1: one section
    return f"# 첫째\n\n{first}\n\n# 둘째\n\n{second}\n"


class Setup:
    """A private repo with a two-chapter book, a fake library and a fake model; `steps` lists
    the steps `rewrite next` ran, in order."""

    def __init__(self, tmp_path, monkeypatch):
        self.repo = tmp_path / "repo"
        (self.repo / "books" / BOOK).mkdir(parents=True)
        (self.repo / "books" / BOOK / "book.md").write_text(_book_text(), encoding="utf-8")
        self.run_dir = self.repo / "rewrites" / BOOK / "reading"
        self.steps: list[str] = []
        self.model_calls: list[tuple[str, str]] = []
        self.model = _model
        # (step, chapters) of every ambiguity and meanings step; `on_meanings` is called with
        # each before it writes anything
        self.meanings_steps: list[tuple[str, list[int]]] = []
        self.on_meanings = lambda step, chapters: None
        path = self.repo / "books" / BOOK / "book.md"
        books_dir = self.repo / "books"

        class FakeLibrary:
            def __init__(self, settings):
                self.settings = settings
                self.reader = SimpleNamespace(books_dir=books_dir)

            def book_path(self, slug):
                return books_dir / slug / "book.md" if slug != BOOK else path

            def names(self, glossary_book):
                return lambda chapter: NAMES

        monkeypatch.setattr(library_module, "Library", FakeLibrary)
        monkeypatch.setattr(
            roles,
            "make_provider",
            lambda name, model, **options: FakeProvider(model, fn=self._reply),
        )
        monkeypatch.setattr(cli, "_run_step", self._step)
        monkeypatch.setattr(rewrite_view, "source_run_id", lambda book_path: "source-run")

    def _reply(self, system: str, messages: list[dict]) -> str:
        text = content_text(messages[-1]["content"])
        self.model_calls.append((system, text))
        return self.model(system, messages)

    def arguments(self, *extra: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        cli.add_parser(parser.add_subparsers())
        args = parser.parse_args(
            ["rewrite", "next", BOOK, "--max-cost", "1", "--private-repo", str(self.repo), *extra]
        )
        args.section_sizes = SIZES
        return args

    def preparation_calls(self, marker: str) -> list[str]:
        """The fact-writer calls made for the section whose source holds `marker`."""
        return [
            text
            for system, text in self.model_calls
            if system.startswith(FACTS_SYSTEM[:40]) and marker in text
        ]

    def _step(self, args, *arguments: str) -> None:
        name = arguments[0]
        self.steps.append(" ".join(arguments[:4]) if name == "breaks" else name)
        if name == "breaks":
            path, chapters, _ = cli._chosen_chapters(args, library_module.Library(None))
            index = int(arguments[arguments.index("--chapter") + 1])
            save_ratings(path.parent, index, chapters[index].paragraphs, "fake", {})
        elif name == "run":
            self._run(args, arguments)
        elif name == "ambiguity" or name == "meanings":
            self._write_meanings(args, arguments)
        else:
            raise AssertionError(f"unexpected step {arguments}")

    def _run(self, args, arguments) -> None:
        library = library_module.Library(None)
        path, chapters, _ = cli._chosen_chapters(args, library)
        chosen = [int(arguments[i + 1]) for i, a in enumerate(arguments) if a == "--chapter"]
        finished = read_records(self.run_dir / SECTIONS_FILE)
        sections = cli._plan_sections(path, chapters, chosen, finished, cli._section_sizes(args))
        calls = Calls(roles_with({}), self.run_dir, SpendCeiling(None))
        books_dir = self.repo / "books"

        def publish(records):
            write_book(books_dir, BOOK, self.run_dir, records)

        rewrite_sections(
            sections,
            _scorer(),
            calls,
            BUDGET,
            path.parent.name,
            lambda chapter: NAMES,
            {
                s.id: PlanArm(SectionPlan(s, 0.0, 0.0, ()), "the reader", ("draft", "fix"))
                for s in sections
            },
            1,
            publish,
            lambda message: None,
            prepared_dir=self.run_dir / PREPARED_DIR if "--use-prepared" in arguments else None,
        )

    def _write_meanings(self, args, arguments) -> None:
        chapters = [int(arguments[i + 1]) for i, a in enumerate(arguments) if a == "--chapter"]
        self.meanings_steps.append((arguments[0], chapters))
        self.on_meanings(arguments[0], chapters)
        if arguments[0] == "meanings":  # the step writes each section's per-word record
            book = self.repo / "books" / f"{BOOK}-rewrite" / "book.md"
            texts = reader_chapters(book)
            for chapter in chapters:
                version = text_version(*texts[chapter])
                record = SectionRecord(version, DEFAULT_LANGUAGES, "fake/model", None, {})
                save_record(book, chapter, record, remake=True)

    def sections(self, finished: dict | None = None, sizes: str = SIZES) -> list:
        """The book's sections planned around `finished` records (all chapters)."""
        args = self.arguments()
        args.section_sizes = sizes
        library = library_module.Library(None)
        path, chapters, _ = cli._chosen_chapters(args, library)
        chosen = [  # the chapters whose breaks were rated so far
            index
            for index, c in enumerate(chapters)
            if has_ratings(path.parent, index, c.paragraphs)
        ]
        return cli._plan_sections(path, chapters, chosen, finished or {}, cli._section_sizes(args))

    def next(self, *extra: str, sizes: str = SIZES) -> int | None:
        """`_next_section`: the steps up to the published section."""
        args = self.arguments(*extra)
        args.section_sizes = sizes
        return cli._next_section(args)

    def command(self, *extra: str) -> None:
        """`leveler rewrite next` itself: the locks, the published section's meanings."""
        args = self.arguments(*extra)
        args.handler(args)

    def meanings_chapters(self) -> list[int]:
        """The sections of the retold book whose per-word record is written."""
        records = (self.repo / "books" / f"{BOOK}-rewrite").glob(f"{RECORDS_DIR}/*.json")
        return sorted(int(path.stem) for path in records)

    def records(self) -> dict[str, dict]:
        return read_records(self.run_dir / SECTIONS_FILE)

    def prepared(self) -> list[str]:
        directory = self.run_dir / PREPARED_DIR
        return sorted(p.name for p in directory.iterdir()) if directory.is_dir() else []


@pytest.fixture
def setup(tmp_path, monkeypatch):
    return Setup(tmp_path, monkeypatch)


def _without_time(record: dict) -> dict:
    return {key: value for key, value in record.items() if key != "finished"}


def _is_draft_of(marker: str):
    def is_it(system: str, text: str) -> bool:
        return text.endswith(PLAN_DRAFT_FORMAT) and marker in text

    return is_it


def _baseline(tmp_path, monkeypatch, nexts: int) -> list[dict]:
    """The records of `nexts` sections written with no preparation made ahead."""
    with monkeypatch.context() as context:
        context.setattr(cli, "_prepare_after", lambda *arguments: None)
        baseline = Setup(tmp_path / "baseline", context)
        for _ in range(nexts):
            baseline.next()
        return list(baseline.records().values())


def _same_record(record: dict, other: dict) -> None:
    assert record["cost_usd"] == pytest.approx(other["cost_usd"], abs=1e-4)
    assert _without_time({**record, "cost_usd": 0}) == _without_time({**other, "cost_usd": 0})


def _stored(setup: Setup, section) -> object:
    fingerprint_now = fingerprint(roles_with({}), NAMES)
    return load_preparation(setup.run_dir / PREPARED_DIR, section, fingerprint_now)


def test_the_next_section_is_prepared_while_this_one_is_retold(setup):
    started = threading.Event()
    model = setup.model

    def held(system, messages):
        text = content_text(messages[-1]["content"])
        if system.startswith(FACTS_SYSTEM[:40]) and "문단2" in text:  # the next section
            started.set()
        elif _is_draft_of("문단0")(system, text):  # the first section's retelling
            assert started.wait(WAIT_SECONDS), "the next section was not prepared meanwhile"
        return model(system, messages)

    setup.model = held
    assert setup.next() == 0
    first, following = setup.sections()[:2]
    assert list(setup.records()) == [first.id]
    assert setup.prepared() == [f"{following.id}.json"]
    stored = _stored(setup, following)
    assert stored is not None and stored.cost_usd > 0
    calls = [json.loads(line) for line in (setup.run_dir / "calls.jsonl").read_text().splitlines()]
    assert {c["section"] for c in calls} == {first.id, following.id}  # one log, both sections


def test_a_second_next_uses_the_stored_preparation_and_writes_the_same_records(
    setup, tmp_path, monkeypatch
):
    baseline = _baseline(tmp_path, monkeypatch, 2)
    setup.next()
    setup.model_calls.clear()
    setup.next()
    assert setup.preparation_calls("문단2") == []  # found, not made again
    records = list(setup.records().values())
    assert len(records) == 2
    for record, expected in zip(records, baseline, strict=True):
        _same_record(record, expected)  # the first one's cost is not changed by the thread beside


def test_a_stored_preparation_of_a_section_that_is_no_longer_planned_is_not_used(setup):
    setup.next()
    setup.model_calls.clear()
    # other sizes: the rest of the chapter is two sections of one paragraph, not one of two
    setup.next(sizes="10,5,15")
    assert len(setup.preparation_calls("문단2")) == 1
    second = list(setup.records().values())[1]
    assert second["source"] == [_paragraph(2)]


def test_a_stored_preparation_of_another_fingerprint_is_made_again_and_replaced(setup):
    setup.next()
    following = setup.sections()[1]
    path = setup.run_dir / PREPARED_DIR / f"{following.id}.json"
    stored = json.loads(path.read_text())
    stored["fingerprint"]["roles"]["checker"]["model"] = "an-older-model"
    path.write_text(json.dumps(stored))
    setup.model_calls.clear()
    setup.next()
    assert len(setup.preparation_calls("문단2")) == 1  # prepared by the writer itself
    # the writer of the section before it replaces the old file
    first = setup.sections()[0]
    setup.model_calls.clear()
    cli._prepare_after(
        setup.arguments(),
        library_module.Library(None),
        setup.run_dir,
        *_book_and_chapters(setup),
        {},
        first,
        cli._section_sizes(setup.arguments()),
    )
    assert _stored(setup, following) is not None and len(setup.preparation_calls("문단2")) == 1


def _book_and_chapters(setup):
    path, chapters, _ = cli._chosen_chapters(setup.arguments(), library_module.Library(None))
    return path, chapters


def test_a_malformed_stored_preparation_fails_the_writer_that_reads_it(setup):
    setup.next()
    following = setup.sections()[1]
    (setup.run_dir / PREPARED_DIR / f"{following.id}.json").write_text("{not json")
    with pytest.raises(Exception, match="malformed"):
        setup.next()


def test_a_failing_preparation_leaves_the_section_and_its_book_as_without_it(
    setup, tmp_path, monkeypatch, capsys
):
    baseline = _baseline(tmp_path, monkeypatch, 1)
    baseline_book = json.loads(
        (tmp_path / "baseline/repo/books/story-rewrite" / REWRITE_FILE).read_text()
    )
    model = setup.model

    def refusing(system, messages):
        if system.startswith(FACTS_SYSTEM[:40]) and "문단2" in content_text(
            messages[-1]["content"]
        ):
            raise roles_provider_error()
        return model(system, messages)

    setup.model = refusing
    assert setup.next() == 0
    following = setup.sections()[1]
    assert f"preparing {following.id} failed" in capsys.readouterr().err
    assert set(last_failures(setup.repo, BOOK)) == {("questions", following.id)}
    assert setup.prepared() == []
    (record,) = setup.records().values()
    _same_record(record, baseline[0])
    book = json.loads((setup.repo / "books/story-rewrite" / REWRITE_FILE).read_text())
    assert book["sections"] == baseline_book["sections"]
    setup.model = model
    setup.next()  # the writer of the next section prepares it itself
    assert len(setup.records()) == 2


def roles_provider_error():
    from leveler.rewrite.providers import ProviderError

    return ProviderError("refused", retryable=False)


def test_a_writer_stopped_midway_and_started_again_pays_for_nothing_twice(
    setup, tmp_path, monkeypatch
):
    with monkeypatch.context() as context:
        whole = Setup(tmp_path / "whole", context)  # the same section written in one go
        whole.command()
    model = setup.model
    stopped = []

    def stopping(system, messages):
        text = content_text(messages[-1]["content"])
        if _is_draft_of("문단0")(system, text) and not stopped:
            stopped.append((system, text))  # asked for, never answered
            raise RuntimeError("the process was stopped")
        return model(system, messages)

    setup.model = stopping
    with pytest.raises(RuntimeError, match="stopped"):
        setup.command()
    assert len(stopped) == 1 and setup.records() == {}
    assert len(setup.model_calls) > 1  # the section's facts and quiz, the next one's preparation

    setup.command()  # started again: every reply of the first process is reused
    # the two processes together asked exactly what one uninterrupted writer asks
    assert Counter(setup.model_calls) - Counter(stopped) == Counter(whole.model_calls)
    (record,) = setup.records().values()
    (expected,) = whole.records().values()
    _same_record(record, expected)  # the same section, and its cost counts the reused replies
    assert setup.meanings_chapters() == [0]


def test_the_first_section_of_the_next_chapter_is_prepared_with_its_breaks(setup):
    setup.next()
    setup.next()  # the second and last section of chapter 0
    assert "breaks story --chapter 1" in setup.steps
    sections = setup.sections({r["id"]: r for r in setup.records().values()})
    assert [s.chapter for s in sections] == [0, 0, 1]
    assert f"{sections[2].id}.json" in setup.prepared()
    path, chapters = _book_and_chapters(setup)
    assert has_ratings(path.parent, 1, chapters[1].paragraphs)
    setup.model_calls.clear()
    setup.next()
    assert setup.preparation_calls("문단4") == []  # used


def test_nothing_is_prepared_at_the_end_of_the_book(setup):
    for _ in range(3):
        setup.next()
    files = setup.prepared()
    assert len(files) == 2  # the second section and the next chapter's, nothing after the last
    setup.model_calls.clear()
    assert setup.next() is None  # every section is written
    assert setup.model_calls == [] and setup.prepared() == files


# --- the next writer starts while the meanings are written --------------------------------------


def test_the_writer_lock_is_free_while_the_meanings_are_written(setup):
    seen = []

    def check(step, chapters):
        seen.append(
            (
                ahead.a_writer_is_at_work(setup.run_dir),
                ahead.meanings_are_being_written(setup.run_dir),
            )
        )

    setup.on_meanings = check
    setup.command()
    assert setup.steps[-2:] == ["ambiguity", "meanings"]
    assert seen == [(False, True), (False, True)]
    assert not ahead.meanings_are_being_written(setup.run_dir)  # released at the end
    assert setup.meanings_steps == [("ambiguity", [0]), ("meanings", [0])]
    assert setup.meanings_chapters() == [0]


def test_a_second_writer_started_meanwhile_writes_the_next_section_not_the_first_ones_meanings(
    setup,
):
    def second_writer(step, chapters):
        if step == "ambiguity" and chapters == [0]:
            setup.command()  # the server starts it as soon as the writer lock is free

    setup.on_meanings = second_writer
    setup.command()
    assert len(setup.records()) == 2
    # the nested writer found the meanings lock held: it left its own section's meanings to the
    # next writer and wrote nothing of the first one's, which the first process wrote once
    assert setup.meanings_steps == [("ambiguity", [0]), ("meanings", [0])]
    assert setup.meanings_chapters() == [0]
    setup.command()  # the next writer writes the second section's missing meanings
    assert setup.meanings_chapters() == [0, 1, 2]
    assert ("meanings", [1]) in setup.meanings_steps


def test_an_error_in_the_meanings_fails_the_process_after_the_section_was_published(setup):
    def fail(step, chapters):
        raise RuntimeError("the meanings reply was refused")

    setup.on_meanings = fail
    with pytest.raises(RuntimeError, match="refused"):
        setup.command()
    assert len(setup.records()) == 1
    book = json.loads((setup.repo / "books/story-rewrite" / REWRITE_FILE).read_text())
    assert [s["id"] for s in book["sections"]] == list(setup.records())
    assert not ahead.meanings_are_being_written(setup.run_dir)  # both locks ended with it
    assert not ahead.a_writer_is_at_work(setup.run_dir)
    # the failure is a state of the section, not only a line of the process's log
    (section_id,) = setup.records()
    failures = last_failures(setup.repo, BOOK)
    assert set(failures) == {("ambiguity", section_id)}
    assert "the meanings reply was refused" in failures["ambiguity", section_id]["reason"]


def test_a_section_left_without_meanings_gets_them_from_the_next_writer(setup):
    setup.on_meanings = lambda step, chapters: (_ for _ in ()).throw(RuntimeError("stopped"))
    with pytest.raises(RuntimeError):
        setup.command()
    assert setup.meanings_chapters() == []
    setup.meanings_steps.clear()
    setup.on_meanings = lambda step, chapters: None
    setup.command()
    assert setup.meanings_chapters() == [0, 1]
    # the catch-up for section 0 (its ambiguity pass in one step for the chapters it covers),
    # then the new section's own
    assert setup.meanings_steps == [
        ("ambiguity", [0]),
        ("meanings", [0]),
        ("ambiguity", [1]),
        ("meanings", [1]),
    ]


def test_with_the_meanings_lock_held_elsewhere_nothing_is_caught_up_or_written(setup, capsys):
    setup.on_meanings = lambda step, chapters: (_ for _ in ()).throw(RuntimeError("stopped"))
    with pytest.raises(RuntimeError):
        setup.command()
    setup.on_meanings = lambda step, chapters: None
    with ahead.meanings_lock(setup.run_dir) as held:
        assert held
        setup.command()
    assert len(setup.records()) == 2  # the section was written all the same
    assert setup.meanings_chapters() == []
    assert "left to the next writer" in capsys.readouterr().err


def test_the_meanings_steps_are_made_in_batches_unless_told_to_call_directly(setup):
    seen = []
    setup.on_meanings = lambda step, chapters: seen.append(roles._direct_needed)
    setup.command()
    setup.command("--direct")
    assert seen[0] is not None and seen[1] is not None  # inside `calling_in_batches`
    assert seen[2] is None and seen[3] is None
    assert roles._direct_needed is None  # outside the command: direct again


def _stale_records(setup: Setup, chapters: list[int]) -> None:
    """Change the published text of `chapters`, as a mend does: their records are of the old
    text (stale), as a mend leaves them when their remaking fails."""
    records = list(setup.records().values())
    for chapter in chapters:
        records[chapter] = {**records[chapter], "paragraphs": [*records[chapter]["paragraphs"]]}
        records[chapter]["paragraphs"][0] += " 더"
    write_book(setup.repo / "books", BOOK, setup.run_dir, records)


def _ready(setup: Setup) -> int:
    book = setup.repo / "books" / f"{BOOK}-rewrite" / "book.md"
    return ready_prefix(book, reader_chapters(book))


def test_a_record_of_an_older_text_is_made_again_by_the_next_writer(setup):
    """A mended section keeps its old record when its remaking fails; the catch-up asks by the
    reader's own test (a record of the present text), not by whether a file exists."""
    setup.command()
    setup.command()
    assert _ready(setup) == 2
    _stale_records(setup, [0])
    assert _ready(setup) == 0
    setup.meanings_steps.clear()
    setup.command()
    assert ("meanings", [0]) in setup.meanings_steps and _ready(setup) == 3


def test_a_record_the_model_cannot_give_is_made_without_one_and_the_section_is_ready(
    setup, monkeypatch
):
    def ceiling(step, chapters):
        if step == "meanings":
            raise CostCeilingReached("the next call could pass $0.50")

    def without_model(reader, book, chapter):
        texts = reader_chapters(setup.repo / "books" / book / "book.md")
        return SectionRecord(text_version(*texts[chapter]), DEFAULT_LANGUAGES, None, None, {})

    monkeypatch.setattr(meanings, "record_without_model", without_model)
    setup.on_meanings = ceiling
    setup.command()  # the process does not fail: the section is readable
    (section_id,) = setup.records()
    assert _ready(setup) == 1
    (line,) = last_outcomes(setup.repo, BOOK, MADE_WITHOUT_MODEL).values()
    assert line["section"] == section_id and "could pass $0.50" in line["reason"]
    status = book_status(setup.repo, BOOK)
    assert status.sections[0].parts["record"].reason.startswith(RECORD_WITHOUT_MODEL)


def test_many_stale_records_at_once_are_not_paid_through(setup, monkeypatch, capsys):
    def without_model(reader, book, chapter):
        texts = reader_chapters(setup.repo / "books" / book / "book.md")
        return SectionRecord(text_version(*texts[chapter]), DEFAULT_LANGUAGES, None, None, {})

    monkeypatch.setattr(meanings, "record_without_model", without_model)
    for _ in range(3):
        setup.command()
    _stale_records(setup, [0, 1, 2])
    monkeypatch.setattr(cli, "CATCH_UP_CHAPTERS", 1)
    setup.meanings_steps.clear()
    cli._catch_up_meanings(setup.arguments(), library_module.Library(None), setup.run_dir)
    assert setup.meanings_steps == [("ambiguity", [0]), ("meanings", [0])]  # one paid
    assert _ready(setup) == 3
    made = last_outcomes(setup.repo, BOOK, MADE_WITHOUT_MODEL)
    assert {section for _, section in made} == set(list(setup.records())[1:])
    assert "get records made without a model" in capsys.readouterr().err
