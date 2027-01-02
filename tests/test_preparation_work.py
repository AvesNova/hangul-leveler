"""The preparation working by itself (preparation/work.py, preparation/cli.py, app/preparer.py):
each check starts what is due, each work item checks again when it ends. The steps are faked
(no model, no network), the questions are made by the real code with a scripted model; the
work items run one after another in this process, as the detached processes would."""

import json
import shutil
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from glossary_runs import (
    EMPTY,
    list_of_present_text,
    passage_of,
    recall_reply,
    write_active_run,
)
from leveler.app.preparer import Preparer
from leveler.app.settings import AppSettings
from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS
from leveler.books.blocks import reader_chapters, text_version
from leveler.books.glossary import store as store_module
from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.books.glossary.calls import SpendingStopped
from leveler.books.glossary.listing import activate, pipeline_terms_settings
from leveler.books.glossary.prompt import PROMPT_VERSION, SYSTEM_PROMPT
from leveler.books.glossary.reader import GlossaryRun, names_up_to
from leveler.books.glossary.recall_prompt import RECALL_SYSTEM_PROMPT
from leveler.books.glossary.rewrite_view import rewrite_ambiguity_path, source_run_id
from leveler.books.glossary.store import (
    RunStore,
    active_list,
    book_text_sha256,
    glossary_dir,
    list_of_another_text,
    replacements,
    set_active,
    sha256_text,
)
from leveler.books.glossary.terms import KIND_NAME, Term, TermList
from leveler.books.word_record import SectionRecord, save_record
from leveler.cli import load_lexicon, main
from leveler.preparation import work
from leveler.preparation.books import AS_WRITTEN, RETOLD, BookChoice, read_choice, write_choice
from leveler.preparation.ledger import ledger_path
from leveler.preparation.ledger import now as ledger_now
from leveler.preparation.outcomes import (
    FAILED,
    INCOMPLETE,
    NETWORK_BACK,
    NETWORK_DOWN,
    NOTHING_TO_ASK,
    note_outcome,
    read_outcomes,
)
from leveler.preparation.parts import (
    AMBIGUITY,
    BREAKS,
    CHAPTER_QUIZ,
    QUESTIONS,
    RECORD,
    RETELLING,
    TERM_LIST,
)
from leveler.preparation.retry import network_state
from leveler.preparation.settings import check_settings
from leveler.preparation.spending import spending
from leveler.preparation.states import (
    DONE,
    FAILED_STATE,
    NO_TEXT,
    ON_PAGE_VIEW,
    RECORD_WITHOUT_MODEL,
    SKIPPED,
    STOPPED,
    WAITING_FOR_NETWORK,
    book_status,
)
from leveler.rewrite import library as library_module
from leveler.rewrite import meanings, roles
from leveler.rewrite.attempt import AS_WRITTEN_ATTEMPT
from leveler.rewrite.breaks import ratings_path, save_ratings
from leveler.rewrite.chapter_quiz import QUIZ_ROLES, chapter_quiz_path, load_chapter_quiz
from leveler.rewrite.meanings import DEFAULT_LANGUAGES
from leveler.rewrite.mend import MEND_SYSTEM, note_lost_quotes
from leveler.rewrite.plan import SectionPlan
from leveler.rewrite.planned import PlanArm
from leveler.rewrite.prepared import PREPARED_DIR
from leveler.rewrite.prompts import ANSWER_BLIND_SYSTEM, PLAN_REWRITER_SYSTEM, QUIZ_SYSTEM
from leveler.rewrite.providers import (
    FREE,
    PERMANENT,
    POSSIBLY_PAID,
    Completion,
    FakeProvider,
    ProviderError,
)
from leveler.rewrite.retelling import AS_WRITTEN_PASSES
from leveler.rewrite.roles import DEFAULT_ROLES, Calls
from leveler.rewrite.run import (
    SECTIONS_FILE,
    published_text,
    read_records,
    rewrite_sections,
    write_book,
)
from leveler.rewrite.sections import SectionSizes, book_chapters, cut_sections
from leveler.stored import read_jsonl
from leveler.text.analyser import READER_MODEL, shared_analyser
from leveler.text.resolver import Resolver
from private_repo import answer_read_before, current_format_repo
from test_reading_log import shown_event
from test_rewrite_loop import MADE_BY, _model, _scorer

BOOK = "story"
READER_BOOK = f"{BOOK}-rewrite"
CHAPTERS = 14  # a section each: far shorter than a section
NAMES = ("민지",)
NEW_NAME = "하루"  # in the list made from the present text only


def _book_text() -> str:
    chapters = [
        f"# {number}장\n\n문단{number}가 시작했다. 민지가 왔다.\n\n문단{number}이 끝났다."
        for number in range(CHAPTERS)
    ]
    return "\n\n".join(chapters) + "\n"


class Pipeline:
    """A private repo with a book to retell (wanted, nothing made yet), the steps faked, and
    the work items it starts run in order by `run`."""

    def __init__(self, tmp_path, monkeypatch, lexicon_path):
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "temporary"))
        (tmp_path / "temporary").mkdir()
        self.repo = current_format_repo(tmp_path / "external")
        self.source = self.repo / "books" / BOOK / "book.md"
        self.source.parent.mkdir(parents=True)
        self.source.write_text(_book_text(), encoding="utf-8")
        write_choice(self.source.parent, BookChoice(RETOLD, wanted=True))
        answer_read_before(self.repo, BOOK)
        write_active_run(self.source, list(NAMES))
        self.run_dir = self.repo / "rewrites" / BOOK / "reading"
        self.queue: list[list[str]] = []
        self.steps: list[str] = []
        self.failures: dict[str, list] = {}  # step -> errors to raise, one per run of it
        self.nothing_to_ask: set[int] = set()  # sections whose ambiguity pass has no batch
        self.settings = AppSettings(
            private_repo=self.repo,
            lexicon=lexicon_path,
            observations=tmp_path / "observations.jsonl",
            facts=tmp_path / "facts.json",
            prepare_books=True,
        )
        self.inputs = Preparer(self.settings).inputs
        self.preparer = Preparer(self.settings, start=self._start, prober=self._probe)
        self.answers: list[bool] = []
        books_dir, source = self.repo / "books", self.source

        class FakeLibrary:
            def __init__(self, settings):
                self.settings = settings
                self.reader = SimpleNamespace(books_dir=books_dir)

            def book_path(self, slug):
                return books_dir / slug / "book.md" if slug != BOOK else source

            def names(self, glossary_book):  # the active list's, as the writer's
                listed = GlossaryRun.load(source)
                lexicon = self.settings.lexicon
                return names_up_to(
                    listed, lambda: Resolver(shared_analyser(READER_MODEL), load_lexicon(lexicon))
                )

        def without_model(reader, book, chapter):
            texts = reader_chapters(books_dir / book / "book.md")
            return SectionRecord(text_version(*texts[chapter]), DEFAULT_LANGUAGES, None, None, {})

        monkeypatch.setattr(library_module, "Library", FakeLibrary)
        monkeypatch.setattr(meanings, "record_without_model", without_model)
        monkeypatch.setattr(
            roles, "make_provider", lambda name, model, **o: FakeProvider(model, fn=_model)
        )
        monkeypatch.setattr(work, "_step", self._step)
        monkeypatch.setattr(work, "start_process", self._start)

    # --- the detached processes, run in order here ---

    def _start(self, command: list[str], log) -> None:
        self.queue.append(command[command.index("prepare") :])

    def run(self) -> list[str]:
        """Run the work started until nothing more starts; the work items, described."""
        done = []
        while self.queue:
            command = self.queue.pop(0)
            done.append(" ".join(command[2 : command.index("--route") + 2]))
            main(command)  # `prepare work`: the work, then the check after it
        return done

    def check(self, page_view: bool = False) -> list[str]:
        work.check(self.inputs, BOOK, page_view)
        return self.run()

    def _probe(self, provider: str):
        return self.answers.pop(0), None

    # --- the reader ---

    def show(self, chapter: int, minutes: int = 0) -> None:
        log = self.repo / "reader" / "events.jsonl"
        log.parent.mkdir(exist_ok=True)
        moment = datetime(2026, 12, 26, tzinfo=UTC) + timedelta(minutes=minutes)
        event = shown_event(book=READER_BOOK, chapter=chapter, time=moment)
        with log.open("a", encoding="utf-8") as file:
            file.write(event.model_dump_json(exclude_none=True) + "\n")

    def last_shown(self) -> dict:
        return {READER_BOOK: datetime(2026, 12, 26, tzinfo=UTC)}

    def trouble(self) -> list[str]:
        """What the home page shows once the thread has published."""
        self.preparer.publish(self.last_shown())
        return self.preparer.trouble()

    def page_view(self, chapter: int) -> list[str]:
        self.show(chapter)
        self.preparer.page_view(BOOK, self.last_shown())
        return self.run()

    # --- the faked steps ---

    def _step(self, inputs, *arguments: str) -> None:
        name = arguments[1]
        self.steps.append(name)
        failures = self.failures.get(name)
        if failures:
            raise failures.pop(0)
        chapters = [int(arguments[i + 1]) for i, a in enumerate(arguments) if a == "--chapter"]
        if name == "breaks":
            for chapter in chapters:
                paragraphs = book_chapters(self.source)[chapter].paragraphs
                save_ratings(self.source.parent, chapter, paragraphs, "fake", {})
        elif name == "run":
            self._retell(arguments, chapters)
        elif name == "ambiguity":
            path = rewrite_ambiguity_path(self.repo / "books" / READER_BOOK / "book.md")
            path.parent.mkdir(exist_ok=True)
            run_id = source_run_id(self.repo / "books" / READER_BOOK / "book.md")
            ids = self.published_ids()
            with path.open("a", encoding="utf-8") as file:
                for chapter in chapters:
                    if chapter in self.nothing_to_ask:  # as `rewrite ambiguity` notes it
                        note_outcome(
                            self.repo, BOOK, AMBIGUITY, NOTHING_TO_ASK, "nothing ambiguous",
                            section=ids[chapter], source_run=run_id,
                        )  # fmt: skip
                        continue
                    file.write(json.dumps({"section": ids[chapter], "source_run": run_id}) + "\n")
        elif name == "meanings":
            book = self.repo / "books" / READER_BOOK / "book.md"
            for chapter in chapters:
                version = text_version(*reader_chapters(book)[chapter])
                record = SectionRecord(version, DEFAULT_LANGUAGES, "fake/model", None, {})
                save_record(book, chapter, record, remake=True)
        elif name == "glossary":  # `books glossary run`: a run of the present text, accepted
            self._list()
        elif name == "nothing":
            pass
        else:
            raise AssertionError(f"unexpected step {arguments}")

    def _list(self) -> None:
        """What `books glossary run` does when no accepted run of the present text exists: a
        new run, made and accepted (its steps faked), then activated by the listing's rule."""
        directory = glossary_dir(self.source)
        store = RunStore(directory / "20260102-000000-present")
        text = book_text_sha256(self.source)
        settings = {
            **pipeline_terms_settings(self.source),
            "step_characters": DEFAULT_STEP_CHARACTERS,
        }
        made = {
            "prompt_version": PROMPT_VERSION,
            "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        }
        accepted = {"acceptance": {"passed": True}}
        store.create({"book_sha256": text, "settings": settings, **made, **accepted})
        names = [*NAMES, NEW_NAME]
        store.write_terms(TermList([Term(term, KIND_NAME, "a test term", 1, 0) for term in names]))
        through = len(book_chapters(self.source)) - 1
        assert activate(self.source, directory, store.run_id, through) is None

    def _retell(self, arguments, chosen: list[int]) -> None:
        chapters = book_chapters(self.source)
        finished = read_records(self.run_dir / SECTIONS_FILE)
        sections = cut_sections(self.source, chapters, chosen, finished, SectionSizes())
        calls = Calls(DEFAULT_ROLES, self.run_dir, SpendCeiling(None))
        books = self.repo / "books"
        # as `rewrite run --publish` chooses its recipe
        written = read_choice(self.source.parent).reading == AS_WRITTEN
        passes = AS_WRITTEN_PASSES if written else ("draft",)

        def publish(records: list[dict]) -> None:
            new = [record for record in records if record["id"] not in self.published_ids()]
            note_lost_quotes(self.repo, BOOK, new)
            write_book(books, BOOK, self.run_dir, records)

        rewrite_sections(
            sections,
            _scorer(),
            calls,
            MADE_BY,
            BOOK,
            lambda chapter: NAMES,
            {
                s.id: PlanArm(SectionPlan(s, 0.0, 0.0, (), 0.0), "the reader", passes)
                for s in sections
            },
            1,
            publish,
            lambda message: None,
            prepared_dir=self.run_dir / PREPARED_DIR,
        )

    # --- what is stored ---

    def status(self):
        return book_status(self.repo, BOOK, self.inputs.settings())

    def published_ids(self) -> list[str]:
        info = self.repo / "books" / READER_BOOK / "rewrite.json"
        return [s["id"] for s in json.loads(info.read_text())["sections"]] if info.is_file() else []

    def ready(self) -> int:
        return self.status().ready_sections


@pytest.fixture
def pipeline(tmp_path, monkeypatch, lexicon_path):
    return Pipeline(tmp_path, monkeypatch, lexicon_path)


def test_a_wanted_book_is_prepared_from_nothing_to_the_depth_and_follows_the_reader(pipeline):
    pipeline.preparer.started({})  # the server starts: the book was never shown
    pipeline.run()
    # never shown: the reader is before section 0, so 7 sections are ready (the old buffer),
    # the questions of the 8th are made, and the chapters of both are rated
    assert pipeline.ready() == 7 and len(pipeline.published_ids()) == 7
    status = pipeline.status()
    assert [s.parts[QUESTIONS].state for s in status.sections[7:8]] == [DONE]
    assert len(status.sections) == 8  # chapters 0 to 7 cut, no further
    assert pipeline.check() == []  # nothing more is due

    work_items = pipeline.page_view(3)  # the reader opens section 3
    assert pipeline.ready() == 11 and len(pipeline.published_ids()) == 11
    retold = [item for item in work_items if item.split()[1] == RETELLING]
    assert len(retold) == 4  # one at a time, each started once
    assert pipeline.ready() == 11 and pipeline.check() == []


def test_a_list_of_another_text_is_replaced_by_itself_and_published_sections_keep_theirs(
    pipeline,
):
    pipeline.preparer.started({})
    pipeline.run()  # 7 sections published, the questions of the 8th made
    old_run = source_run_id(pipeline.repo / "books" / READER_BOOK / "book.md")
    records = pipeline.repo / "books" / READER_BOOK / "words"
    before = {path.name: path.read_bytes() for path in sorted(records.glob("*.json"))}
    assert len(before) == 7
    text = pipeline.source.read_text(encoding="utf-8")  # cleaned again: a late chapter changed
    pipeline.source.write_text(text.replace("문단13이 끝났다.", "문단13이 끝났다!"), "utf-8")
    status = pipeline.status()
    assert status.term_list_replacing and status.ready_sections == 7
    assert status.sections[7].parts[QUESTIONS].state == DONE  # made from the source text alone
    assert any("waits: the active term list" in line for line in pipeline.trouble())

    work_items = pipeline.check()
    assert work_items[0].split()[1] == TERM_LIST  # the list first, then what waited for it
    assert list_of_another_text(pipeline.source) is None
    (line,) = [line for line in replacements(glossary_dir(pipeline.source)) if line["old_run"]]
    assert (line["old_run"], line["first_section"]) == (old_run, 7)
    assert "another text" in line["reason"]
    status = pipeline.status()
    # nothing already made is made again, neither the questions nor the quizzes
    assert not {QUESTIONS, CHAPTER_QUIZ} & {item.split()[1] for item in work_items}

    pipeline.page_view(3)  # sections 7 to 10 are prepared with the new list
    assert pipeline.ready() == 11
    new_run = source_run_id(pipeline.repo / "books" / READER_BOOK / "book.md")
    answered = read_jsonl(rewrite_ambiguity_path(pipeline.repo / "books" / READER_BOOK / "book.md"))
    assert {r["source_run"] for r in answered if r["section"] in pipeline.published_ids()[7:]} == {
        new_run
    }
    after = {path.name: path.read_bytes() for path in sorted(records.glob("*.json"))}
    assert {name: after[name] for name in before} == before  # published: frozen
    assert not (records / "replaced").exists()


def failed_list(pipeline, monkeypatch, reached: int, name_uses: int = 1):
    """The book's list reaches chapter `reached`; its run failed acceptance through the next one
    with an earlier prompt, under earlier code. The term-list steps run the real command from
    here on, with a scripted model that lists 민지 when the passage holds her name no more than
    once. Returns the chapters asked for (`--through-chapter`) and the terms pass's requests."""
    text = pipeline.source.read_text(encoding="utf-8")
    pipeline.source.write_text(text.replace("민지가 왔다.", "민지가 왔다. " * name_uses), "utf-8")
    directory = glossary_dir(pipeline.source)
    (directory / "active").unlink()
    shutil.rmtree(directory / "20260101-000000-test")
    store = write_active_run(pipeline.source, list(NAMES), through_chapter=reached)
    earlier = {
        "settings": pipeline_terms_settings(pipeline.source),
        "prompt_version": "glossary-earlier",
        "system_prompt_sha256": "sha256:earlier",
    }
    settings = {**earlier["settings"], "step_characters": DEFAULT_STEP_CHARACTERS}
    acceptance = {"through_chapter": reached + 1, "passed": False}
    store.update_run(**{**earlier, "settings": settings}, acceptance=acceptance)
    for number in range(1, reached + 3):
        store.append({"step": number, "chapter": number - 1, "status": "ok", "accepted": [],
                      **earlier})  # fmt: skip
    note_outcome(
        pipeline.repo, BOOK, TERM_LIST, FAILED, "RunNotAccepted", chapter=reached + 1,
        kind=PERMANENT, code="earlier code", time="2026-12-01T00:00:00Z",
    )  # fmt: skip
    asked: list[int] = []
    requests: list[str] = []

    def model(system, messages):
        if system == RECALL_SYSTEM_PROMPT:
            return recall_reply(messages[0]["content"], {})
        if system != SYSTEM_PROMPT:
            return _model(system, messages)
        requests.append(messages[0]["content"])
        listed = name_uses == 1 and "민지" in passage_of(messages)
        names = [{"term": "민지", "description": "a visitor"}] if listed else []
        return json.dumps({**EMPTY, "names": names}, ensure_ascii=False)

    def step(inputs, *arguments: str) -> None:
        if arguments[:3] != ("books", "glossary", "run"):
            return pipeline._step(inputs, *arguments)
        asked.append(int(arguments[arguments.index("--through-chapter") + 1]))
        ceiling = inputs.settings().ceilings(RETOLD)[TERM_LIST]
        assert float(arguments[arguments.index("--max-cost") + 1]) <= ceiling
        main([*arguments, "--books-dir", str(inputs.private_repo / "books"),
              "--lexicon", str(inputs.lexicon)])  # fmt: skip

    monkeypatch.setattr(roles, "make_provider", lambda name, m, **o: FakeProvider(m, fn=model))
    monkeypatch.setattr(work, "_step", step)
    return store, asked, requests


def runs_of(pipeline) -> list[str]:
    return sorted(path.parent.name for path in glossary_dir(pipeline.source).glob("*/run.json"))


def test_a_list_whose_run_failed_is_made_again_by_itself_a_chapter_a_piece(pipeline, monkeypatch):
    old, asked, requests = failed_list(pipeline, monkeypatch, reached=2)
    assert pipeline.status().term_list_through == 2  # the old list stays usable meanwhile
    work_items = pipeline.check()
    # chapters 0 to 2 a piece each, then the new list is active and extended as any list
    assert asked[:3] == [0, 1, 2] and asked[3:] == sorted(asked[3:])
    assert [item.split()[1] for item in work_items].count(TERM_LIST) == len(asked)
    _, new = runs_of(pipeline)  # one new run
    active = active_list(glossary_dir(pipeline.source))
    assert active.run_id == new and active.through_chapter == asked[-1] > 2
    assert len(requests) == active.through_chapter + 1  # each chapter asked once
    (line,) = replacements(glossary_dir(pipeline.source))
    assert (line["old_run"], line["new_run"]) == (old.run_id, new)
    noted = [line for line in read_outcomes(pipeline.repo, BOOK) if line["outcome"] == FAILED]
    assert [line["code"] for line in noted] == ["earlier code"]  # no piece failed
    assert pipeline.ready() == 7 and pipeline.check() == []


def test_a_replacement_that_keeps_failing_its_check_does_not_loop(pipeline, monkeypatch):
    old, asked, requests = failed_list(pipeline, monkeypatch, reached=2, name_uses=40)
    pipeline.check()
    assert asked == [0] and len(requests) == 1  # it failed at its first chapter, and stopped
    assert pipeline.status().chapter_states[TERM_LIST][3].state == STOPPED
    assert len(runs_of(pipeline)) == 2
    assert pipeline.check() == [] and pipeline.check(page_view=True) == [] and asked == [0]
    for commit in ("later code", "still later code"):  # judged again, nothing asked, no new run
        monkeypatch.setattr(store_module, "code_version", lambda c=commit: {"commit": c})
        before = len(asked)
        pipeline.check()
        assert asked[before:] == [0] and pipeline.check() == []
    assert len(requests) == 1 and len(runs_of(pipeline)) == 2
    assert active_list(glossary_dir(pipeline.source)).run_id == old.run_id


def test_a_lost_call_holds_a_replacement_only_until_its_step_is_done(pipeline, monkeypatch):
    _, asked, _ = failed_list(pipeline, monkeypatch, reached=2)
    real, lost = work._step, []

    def step(inputs, *arguments: str) -> None:
        if arguments[1] == "glossary" and asked == [0] and not lost:
            lost.append(arguments)
            raise ProviderError("lost", POSSIBLY_PAID)
        real(inputs, *arguments)

    monkeypatch.setattr(work, "_step", step)
    pipeline.check()
    assert lost and asked == [0] and pipeline.check() == []  # it waits for a page view
    pipeline.check(page_view=True)  # one is enough for that chapter and all that follow
    assert asked[:3] == [0, 1, 2] and len(asked) > 3
    assert pipeline.ready() == 7


def test_a_replacement_piece_that_gets_no_further_stops(pipeline, monkeypatch):
    failed_list(pipeline, monkeypatch, reached=2)
    started = []

    def step(inputs, *arguments: str) -> None:
        if arguments[1] != "glossary":
            return pipeline._step(inputs, *arguments)
        started.append(arguments)
        if len(started) > 3:
            raise RuntimeError("started again and again")

    monkeypatch.setattr(work, "_step", step)
    pipeline.check()
    assert len(started) == 1
    state = pipeline.status().chapter_states[TERM_LIST][3]
    assert state.state == STOPPED and "without its artefact" in state.reason


def test_a_replacement_accepted_beyond_the_chapter_due_lists_no_later_chapter(
    pipeline, monkeypatch
):
    """The new run is accepted through chapter 9 but the pointer still names the old one (a
    process stopped between the two): it is made active with nothing asked."""
    old, asked, requests = failed_list(pipeline, monkeypatch, reached=2)
    work._step(pipeline.inputs, "books", "glossary", "run", BOOK, "--through-chapter", "9",
               "--max-cost", "0.1")  # fmt: skip
    directory = glossary_dir(pipeline.source)
    new = active_list(directory).run_id
    assert new != old.run_id and len(requests) == 10
    set_active(directory, old.run_id, 2)
    pipeline.check()
    assert len(asked) == 2 and asked[1] < 9 and len(requests) == 10
    active = active_list(directory)
    assert (active.run_id, active.through_chapter) == (new, 9)


def test_a_book_read_as_written_is_prepared_alike_with_its_text_as_it_is(pipeline, monkeypatch):
    text = pipeline.source.read_text(encoding="utf-8")  # a source with literal braces stays so
    pipeline.source.write_text(text.replace("민지가 왔다.", "민지가 {조용히} 왔다.", 1), "utf-8")
    list_of_present_text(pipeline.source)
    write_choice(pipeline.source.parent, BookChoice(AS_WRITTEN, wanted=True))
    asked: list[str] = []

    def model(system, messages):
        asked.append(system)
        return _model(system, messages)

    monkeypatch.setattr(roles, "make_provider", lambda name, m, **o: FakeProvider(m, fn=model))
    pipeline.preparer.started({})
    pipeline.run()
    status = pipeline.status()
    assert (status.reader_book, status.reading) == (READER_BOOK, AS_WRITTEN)
    assert pipeline.ready() == 7 and len(pipeline.published_ids()) == 7  # as a retold book
    assert asked and not [s for s in asked if s.startswith(PLAN_REWRITER_SYSTEM[:40])]
    # word for word: each section is its chapter's paragraphs, in order (a chapter a section)
    source = [chapter.paragraphs for chapter in book_chapters(pipeline.source)]
    published = reader_chapters(pipeline.repo / "books" / READER_BOOK / "book.md")
    shown = [body.strip().split("\n\n") for _, body in published]
    assert shown == source[: len(shown)] and "{조용히}" in shown[0][0]
    for chapter in range(7):  # its chapters have their quizzes, as a retold book's
        assert load_chapter_quiz(pipeline.source.parent, chapter)["questions"]


def test_a_section_read_as_written_is_published_only_as_its_source():
    from types import SimpleNamespace as Fields

    section = Fields(id="ch00-s01-x", paragraphs=("하나.", "{둘}."))
    exact = Fields(
        section=section, final=Fields(kind=AS_WRITTEN_ATTEMPT, paragraphs=["하나.", "{둘}."])
    )
    assert published_text(exact) == ["하나.", "{둘}."]
    for wrong in (["하나."], ["하나.", "둘."], ["하나.", "{둘}.", "{둘}."], ["{둘}.", "하나."]):
        result = Fields(section=section, final=Fields(kind=AS_WRITTEN_ATTEMPT, paragraphs=wrong))
        with pytest.raises(ValueError, match="read as written, but the text to publish is not"):
            published_text(result)
    retold = Fields(section=section, final=Fields(kind="draft", paragraphs=["셋이다."]))
    assert published_text(retold) == ["셋이다."]


@pytest.mark.parametrize("reading", [RETOLD, AS_WRITTEN])
def test_a_new_book_gets_through_its_first_sections_under_the_settings(pipeline, reading):
    """Its chapter's parts and first questions already cost what they cost at median (paid
    before the retelling): the first retelling still fits in the book's base, of either
    reading. With the service's old $1 retelling ceiling it never started."""
    write_choice(pipeline.source.parent, BookChoice(reading, wanted=True))
    settings = pipeline.inputs.settings()
    before = sum(settings.parts[part].direct_usd for part in (TERM_LIST, BREAKS, QUESTIONS))
    ledger = ledger_path(pipeline.repo, BOOK)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    line = {"part": QUESTIONS, "label": "earlier/fact_writer", "started": ledger_now(),
            "cost_usd": before}  # fmt: skip
    ledger.write_text(json.dumps(line) + "\n", encoding="utf-8")
    assert pipeline.status().money_left == pytest.approx(settings.book_base_usd - before)
    pipeline.preparer.started({})
    pipeline.run()
    assert pipeline.ready() == 7


def test_a_young_book_whose_first_retelling_never_fits_says_only_the_settings_free_it(pipeline):
    """Its early pieces cost several times their medians ($0.65 before its first retelling):
    the $0.40 retelling no longer fits in the $1 base, and it is the piece that would prepare
    the first section, so only the settings can let it go on."""
    paragraphs = book_chapters(pipeline.source)[0].paragraphs
    save_ratings(pipeline.source.parent, 0, paragraphs, "fake", {})  # its chapter's breaks: paid
    ledger = ledger_path(pipeline.repo, BOOK)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    line = {"part": QUESTIONS, "label": "earlier/fact_writer", "started": ledger_now(),
            "cost_usd": 0.65}  # fmt: skip
    ledger.write_text(json.dumps(line) + "\n", encoding="utf-8")
    pipeline.preparer.started({})
    pipeline.run()
    assert pipeline.ready() == 0
    retelling = pipeline.status().sections[0].parts[RETELLING]
    assert retelling.held and "goes on only when `book_base_usd` or" in retelling.reason
    assert "preparation/settings.py" in retelling.reason and "server restarted" in retelling.reason
    assert "a section is prepared" not in retelling.reason


def test_settings_that_would_keep_a_new_book_waiting_are_refused(pipeline, monkeypatch):
    from dataclasses import replace

    from leveler.preparation import settings as settings_module

    base = settings_module.PreparationSettings()
    check_settings(base)  # the settings as they are
    old = replace(base, ceilings_usd={**base.ceilings_usd, RETELLING: 1.0})  # the old service's
    with pytest.raises(ValueError, match=r"book_base_usd \$1.00 is less than a first section"):
        check_settings(old)
    with pytest.raises(ValueError, match=r"book_usd_per_section \$0.10 is less than"):
        check_settings(replace(base, book_usd_per_section=0.10))
    with pytest.raises(ValueError, match=r"more than the reader's \$0.30 per 24 hours"):
        check_settings(replace(base, reader_usd_per_window=0.30))
    monkeypatch.setattr(settings_module, "PreparationSettings", lambda: old)
    with pytest.raises(ValueError, match="would keep a new book waiting for ever"):
        Preparer(pipeline.settings)  # the server does not start with them


@pytest.mark.parametrize("reading", [RETOLD, AS_WRITTEN])
def test_a_chapter_with_no_text_makes_no_section_and_blocks_nothing(pipeline, reading, capsys):
    """A title page first and an empty chapter in the middle: neither is a section."""
    chapters = _book_text().split("\n\n# ")
    chapters[0] = "# 표지"  # chapter 0: a title alone
    chapters[3] = "빈 장"  # chapter 3: a title alone
    pipeline.source.write_text("\n\n# ".join(chapters), encoding="utf-8")
    list_of_present_text(pipeline.source)
    write_choice(pipeline.source.parent, BookChoice(reading, wanted=True))
    save_ratings(pipeline.source.parent, 3, [], "fake", {})  # rated once, as an older run did
    pipeline.preparer.started({})
    pipeline.run()
    status = pipeline.status()
    assert pipeline.ready() == 7 and status.empty_chapters == [0, 3]
    assert {section.source_chapter for section in status.sections}.isdisjoint({0, 3})
    for part in (TERM_LIST, BREAKS):
        assert status.chapter_states[part][0].state in (DONE, SKIPPED)
    assert status.chapter_states[BREAKS][0].reason == NO_TEXT
    assert not ratings_path(pipeline.source.parent, 0).is_file()  # never asked for
    main(["prepare", "status", BOOK, "--private-repo", str(pipeline.repo)])
    assert "source chapters with no text to read, so no section: 0, 3" in capsys.readouterr().out


def test_each_piece_calls_by_the_route_its_own_distance_gives(pipeline, monkeypatch):
    questions, routes = work._questions, {}

    def routed(inputs, status, section_id, max_cost):
        number = next(s.number for s in status.sections if s.section_id == section_id)
        routes[number] = "direct" if roles._direct_needed.get() is None else "batch"
        questions(inputs, status, section_id, max_cost)

    monkeypatch.setattr(work, "_questions", routed)
    pipeline.check()
    # the reader is before section 0: the questions are direct within 3 sections, then batched
    assert routes == {n: "direct" if n < 3 else "batch" for n in range(len(routes))}
    assert len(routes) == 8


def test_a_network_failure_waits_for_the_provider_and_goes_on_when_it_answers(pipeline):
    pipeline.failures["run"] = [ProviderError("connection refused", FREE)]
    pipeline.check()
    status = pipeline.status()
    row = next(s for s in status.sections if not s.published)
    assert row.parts[RETELLING].state == WAITING_FOR_NETWORK and row.parts[RETELLING].tries == 0
    assert status.network and status.network[0]["provider"] == "anthropic"
    book_lines = [line for line in read_outcomes(pipeline.repo, BOOK) if "part" not in line]
    assert [line["outcome"] for line in book_lines] == [NETWORK_DOWN]
    assert pipeline.check(page_view=False) == []  # nothing is due while the network is down
    messages = pipeline.trouble()
    assert any("waits for the network of anthropic" in message for message in messages)

    pipeline.answers = [True]
    pipeline.preparer.page_view(BOOK, pipeline.last_shown())  # a page view probes at once
    pipeline.run()
    assert network_state(pipeline.repo, "anthropic") is None
    back = [line for line in read_outcomes(pipeline.repo, BOOK) if "part" not in line][-1]
    assert (back["outcome"], back["tries"]) == (NETWORK_BACK, 1)
    assert pipeline.ready() == 7


def test_a_permanent_failure_stops_its_piece_and_the_section_is_read_without_it(pipeline):
    pipeline.failures["ambiguity"] = [KeyError("a fault of the code")]
    pipeline.check()
    status = pipeline.status()
    stopped = [s for s in status.sections if s.parts[AMBIGUITY].state == STOPPED]
    assert len(stopped) == 1 and "a fault of the code" in stopped[0].parts[AMBIGUITY].reason
    # the record went on without the answers (the ambiguity pass is tolerated)
    assert pipeline.ready() == 7
    assert pipeline.check(page_view=True) == []  # not tried again by itself


def test_a_section_with_nothing_ambiguous_has_its_ambiguity_done_without_answers(pipeline):
    pipeline.nothing_to_ask = set(range(7))
    pipeline.check()
    status = pipeline.status()
    assert {s.parts[AMBIGUITY].state for s in status.sections[:7]} == {DONE}
    assert pipeline.ready() == 7
    assert [line for line in read_outcomes(pipeline.repo, BOOK) if line["outcome"] == FAILED] == []


def test_an_incomplete_record_is_told_of_and_its_section_can_be_read(pipeline, caplog, capsys):
    pipeline.check()
    section_id = pipeline.published_ids()[2]
    reason = "0 words and 1 grammar pieces have no explanation from the model"
    note_outcome(pipeline.repo, BOOK, RECORD, INCOMPLETE, reason, section=section_id)
    assert pipeline.ready() == 7 and pipeline.check() == []  # done: nothing is made again
    (message,) = [m for m in pipeline.trouble() if "is incomplete" in m]
    assert reason in message and section_id in message
    assert any(reason in m for m in pipeline.trouble())  # it stays, and is logged once
    errors = [r for r in caplog.records if r.levelname == "ERROR" and reason in r.getMessage()]
    assert len(errors) == 1
    main(["prepare", "status", BOOK, "--private-repo", str(pipeline.repo)])
    printed = capsys.readouterr().out
    assert reason in printed and f"{RECORD_WITHOUT_MODEL}:" not in printed
    main(["prepare", "retry", BOOK, "--private-repo", str(pipeline.repo)])
    assert not any("is incomplete" in m for m in pipeline.trouble())


@pytest.mark.parametrize(
    ("case", "mend_calls", "message"),
    [
        ("repaired", 1, None),
        ("not repaired", 2, "lack quotation marks"),
        ("another number of paragraphs", 0, "cannot be compared"),
    ],
)
def test_a_retelling_that_lost_a_mark_is_repaired_or_published_with_a_message(
    pipeline, monkeypatch, case, mend_calls, message
):
    text = pipeline.source.read_text(encoding="utf-8")
    spoken = text.replace("문단0가 시작했다.", "\u201c문단0가 시작했다.\u201d")
    pipeline.source.write_text(spoken, encoding="utf-8")
    list_of_present_text(pipeline.source)
    asked = []

    def model(system, messages):
        if system == MEND_SYSTEM:
            asked.append(messages)
            content = messages[0]["content"]
            told = content.split("<retelling>\n")[1].split("\n</retelling>")[0]
            mended = f"\u201c{told}\u201d" if case == "repaired" else told
            return json.dumps({"paragraphs": [{"paragraph": 1, "text": mended}]})
        reply = json.loads(_model(system, messages))
        if case == "another number of paragraphs" and reply.get("note") == "draft":
            reply["changes"].append({"paragraph": 3, "text": "민지는 잤다"})
        return json.dumps(reply)

    monkeypatch.setattr(roles, "make_provider", lambda name, m, **o: FakeProvider(m, fn=model))
    pipeline.preparer.started({})
    pipeline.run()
    assert pipeline.ready() == 7 and len(asked) == mend_calls  # published and read either way
    book = (pipeline.repo / "books" / READER_BOOK / "book.md").read_text(encoding="utf-8")
    assert ("\u201c" in book) == (case == "repaired")
    told = [m for m in pipeline.trouble() if f"The {RETELLING} of section 0" in m]
    if message is None:
        assert not any("is incomplete" in m for m in pipeline.trouble())
    else:
        assert len(told) == 1 and message in told[0]


def test_a_stopped_piece_is_tried_again_when_the_owner_asks(pipeline, monkeypatch):
    questions = work._questions
    failing = []

    def refused(inputs, status, section_id, max_cost):
        if section_id.startswith("ch03") and not failing:
            failing.append(section_id)
            raise ProviderError("HTTP 400: bad request", PERMANENT, 400)
        questions(inputs, status, section_id, max_cost)

    monkeypatch.setattr(work, "_questions", refused)
    pipeline.check()
    assert pipeline.ready() == 3  # the retelling waits for the questions of section 3
    status = pipeline.status()
    assert status.sections[3].parts[QUESTIONS].state == STOPPED
    messages = pipeline.trouble()
    assert any("the questions of 1 pieces stopped" in m and "HTTP 400" in m for m in messages)
    main(["prepare", "retry", BOOK, "--private-repo", str(pipeline.repo)])
    pipeline.check()
    assert pipeline.ready() == 7


def test_a_possibly_paid_failure_is_counted_and_tried_again_on_a_page_view(pipeline):
    pipeline.failures["run"] = [ProviderError("read timeout", POSSIBLY_PAID)]
    pipeline.check()
    status = pipeline.status()
    row = next(s for s in status.sections if not s.published)
    state = row.parts[RETELLING]
    assert (state.state, state.retry) == (FAILED_STATE, ON_PAGE_VIEW)
    (line,) = [line for line in read_outcomes(pipeline.repo, BOOK) if line.get("part")]
    assert line["charged_usd"] == pipeline.inputs.settings().parts[RETELLING].direct_usd
    assert status.spent >= line["charged_usd"]
    assert pipeline.check() == []
    pipeline.page_view(0)
    assert pipeline.ready() == 8  # the reader is at 0: one more is due


def test_a_direct_call_left_behind_by_a_process_that_is_gone_counts_as_possibly_paid(pipeline):
    import subprocess
    import sys

    from leveler.preparation.ledger import IN_FLIGHT_DIR

    pipeline.check()
    row = next(s for s in pipeline.status().sections if not s.published)
    gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)  # fmt: skip
    in_flight = pipeline.repo / "rewrites" / BOOK / IN_FLIGHT_DIR
    in_flight.mkdir(parents=True, exist_ok=True)
    note = {"part": RETELLING, "label": f"{row.section_id}/rewriter", "log": "x",
            "pid": int(gone.stdout), "started": "2026-12-26T00:00:00+00:00"}  # fmt: skip
    (in_flight / "left.json").write_text(json.dumps(note))
    pipeline.check()  # the retelling is not started at once: it may have been paid for
    state = next(s for s in pipeline.status().sections if s.section_id == row.section_id)
    assert (state.parts[RETELLING].state, state.parts[RETELLING].retry) == (
        FAILED_STATE, ON_PAGE_VIEW,
    )  # fmt: skip
    (line,) = [line for line in read_outcomes(pipeline.repo, BOOK) if line.get("part")]
    assert line["kind"] == POSSIBLY_PAID and "gone during a direct call" in line["reason"]
    assert line["charged_usd"] == pipeline.inputs.settings().parts[RETELLING].direct_usd
    assert list(in_flight.glob("*.json")) == []


def test_a_ceiling_reached_is_a_stop_with_its_reason_and_a_record_is_made_without_a_model(
    pipeline,
):
    pipeline.failures["meanings"] = [SpendingStopped("the next call could pass $0.25")]
    pipeline.check()
    status = pipeline.status()
    record = status.sections[0].parts[RECORD]
    assert record.state == DONE and record.reason.startswith(RECORD_WITHOUT_MODEL)
    assert pipeline.ready() == 7  # the reader is never kept from a section whose text exists

    stop = SpendingStopped("the next call could pass $0.75")
    pipeline.failures["run"] = [stop]
    pipeline.page_view(2)
    status = pipeline.status()
    row = next(s for s in status.sections if not s.published)
    assert row.parts[RETELLING].state == STOPPED and "cost limit" in row.parts[RETELLING].reason
    assert pipeline.check(page_view=True) == []  # a stop is not tried again
    messages = pipeline.trouble()
    (message,) = [m for m in messages if f"the {RETELLING} of 1 pieces stopped" in m]
    assert "ceilings_usd['retelling']" in message  # what helps, and not `prepare retry`


def test_work_that_ends_without_its_artefact_is_not_started_again_and_again(pipeline, monkeypatch):
    monkeypatch.setattr(work, "_retelling", lambda *arguments: None)  # does nothing, no error
    pipeline.check()
    status = pipeline.status()
    row = next(s for s in status.sections if not s.published)
    assert row.parts[RETELLING].state == STOPPED
    assert "ended without its artefact" in row.parts[RETELLING].reason
    assert pipeline.check(page_view=True) == []
    failures = [line for line in read_outcomes(pipeline.repo, BOOK) if line["part"] == RETELLING]
    assert len(failures) == 1 and failures[0]["kind"] == PERMANENT


def test_only_wanted_books_are_prepared(pipeline):
    write_choice(pipeline.source.parent, BookChoice(RETOLD, wanted=False))
    pipeline.preparer.started({})
    pipeline.preparer.page_view(BOOK, {})
    assert pipeline.queue == [] and pipeline.preparer.chosen({}) == []
    quiet = Preparer(AppSettings(private_repo=pipeline.repo))  # no ceiling: nothing at all
    assert quiet.inputs is None and quiet.trouble() == []


def test_a_work_process_that_ends_starts_nothing_for_a_book_no_longer_chosen(pipeline):
    work.check(pipeline.inputs, BOOK, False, pipeline._start)  # what the server starts
    started = len(pipeline.queue)
    assert started
    write_choice(pipeline.source.parent, BookChoice(RETOLD, wanted=False))  # un-wanted midway
    assert len(pipeline.run()) == started  # what was started ends; its checks start nothing
    assert pipeline.ready() < 7
    # wanted again, but another wanted book was shown since: with one book at a time, the
    # check a work process runs as it ends (from the reader's event log) starts nothing either
    write_choice(pipeline.source.parent, BookChoice(RETOLD, wanted=True))
    other = pipeline.repo / "books" / "omega"
    other.mkdir()
    write_choice(other, BookChoice(RETOLD, wanted=True))
    pipeline.show(0)
    log = pipeline.repo / "reader" / "events.jsonl"
    later = shown_event(book="omega-rewrite", chapter=0, time=datetime(2026, 12, 27, tzinfo=UTC))
    with log.open("a", encoding="utf-8") as file:
        file.write(later.model_dump_json(exclude_none=True) + "\n")
    assert work.check(pipeline.inputs, BOOK, False, pipeline._start) == []
    assert pipeline.queue == []


def test_a_fault_of_the_code_after_a_request_went_is_charged_once_and_stops_its_piece(pipeline):
    from leveler.rewrite.providers import FaultAfterSending

    pipeline.failures["run"] = [FaultAfterSending("KeyError: 'content'")]
    pipeline.check()
    row = next(s for s in pipeline.status().sections if not s.published)
    state = row.parts[RETELLING]
    assert state.state == STOPPED and "failed for good" in state.reason
    (line,) = [line for line in read_outcomes(pipeline.repo, BOOK) if line.get("part")]
    assert line["kind"] == PERMANENT
    assert line["charged_usd"] == pipeline.inputs.settings().parts[RETELLING].direct_usd
    assert pipeline.check(page_view=True) == []  # not tried again on a page view
    (message,) = [m for m in pipeline.trouble() if f"the {RETELLING} of" in m]
    assert "`leveler prepare retry story` tries again" in message


def test_the_books_prepared_at_once_are_the_wanted_ones_shown_last(pipeline):
    for slug in ("alpha", "omega"):
        directory = pipeline.repo / "books" / slug
        directory.mkdir()
        write_choice(directory, BookChoice(RETOLD, wanted=True))
    moment = datetime(2026, 12, 26, tzinfo=UTC)
    shown = {"omega-rewrite": moment, BOOK: moment - timedelta(days=1)}
    assert pipeline.preparer.chosen(shown) == ["omega"]  # books_at_once: 1
    assert pipeline.preparer.chosen({}) == ["alpha"]  # never shown: by slug


def test_a_work_being_started_is_at_work_until_it_holds_its_lock(pipeline, monkeypatch):
    from leveler.preparation import locks

    locks.mark_starting(pipeline.repo, BOOK, RETELLING, ["s1"])
    assert locks.at_work(pipeline.repo, BOOK, RETELLING) == ["s1"]
    with locks.working_on(pipeline.repo, BOOK, RETELLING, ["s1"]) as held:
        assert held and locks.at_work(pipeline.repo, BOOK, RETELLING) == ["s1"]
    assert locks.at_work(pipeline.repo, BOOK, RETELLING) is None
    locks.mark_starting(pipeline.repo, BOOK, RETELLING, ["s2"])
    monkeypatch.setattr(locks, "STARTING_SECONDS", 0.0)  # one that never got there
    assert locks.at_work(pipeline.repo, BOOK, RETELLING) is None


# --- the quizzes of the chapters ---


def quiz_work(items: list[str]) -> list[str]:
    return [item for item in items if item.split()[1] == CHAPTER_QUIZ]


def test_every_chapter_has_its_quiz_before_its_last_section_is_published(pipeline, monkeypatch):
    retell, seen = pipeline._retell, []

    def watched(arguments, chosen):
        for chapter in chosen:  # a section to a chapter: each is its chapter's last
            seen.append(chapter_quiz_path(pipeline.source.parent, chapter).is_file())
        retell(arguments, chosen)

    monkeypatch.setattr(pipeline, "_retell", watched)
    pipeline.check()
    assert pipeline.ready() == 7 and seen and all(seen)
    lines = read_jsonl(ledger_path(pipeline.repo, BOOK))
    booked = {line["label"].split("/")[0] for line in lines if line["part"] == CHAPTER_QUIZ}
    assert booked == {f"ch{chapter:02d}-quiz" for chapter in range(8)}
    assert spending(pipeline.repo, BOOK, [], None).of(CHAPTER_QUIZ, 3) > 0


def test_the_quizzes_missing_of_an_already_prepared_book_are_made_and_nothing_is_retold(
    pipeline,
):
    """As after an update from a code that made a quiz with each section: the sections are
    published, the reader is in the middle of them, and no chapter has a quiz."""
    pipeline.check()
    pipeline.page_view(3)
    assert pipeline.ready() == 11
    shutil.rmtree(pipeline.source.parent / "chapter_quizzes")
    text = (pipeline.repo / "books" / READER_BOOK / "book.md").read_bytes()
    pipeline.preparer.started(pipeline.last_shown())  # the server starts
    done = pipeline.run()
    assert done and quiz_work(done) == done  # quizzes alone
    quizzes = sorted((pipeline.source.parent / "chapter_quizzes").iterdir())
    # from the chapter being read to the last one within depth; the finished ones get none
    assert [path.name for path in quizzes] == [f"ch{chapter:02d}.json" for chapter in range(3, 12)]
    assert (pipeline.repo / "books" / READER_BOOK / "book.md").read_bytes() == text
    assert pipeline.check() == []  # once


def test_a_quiz_is_not_made_again_when_its_roles_change(pipeline):
    pipeline.check()
    settings = {f"{role}.model": "claude-opus-5-5" for role in QUIZ_ROLES}
    path = pipeline.repo / "reader" / "step_settings.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(settings), encoding="utf-8")
    assert pipeline.check() == []


def test_a_quiz_that_reaches_its_ceiling_stops_loudly_and_the_reading_goes_on(
    pipeline, monkeypatch
):
    """Each call is checked against the quiz's own ceiling before it is sent."""
    from dataclasses import replace

    from leveler.app import preparer as preparer_module
    from leveler.preparation.settings import PreparationSettings

    asked = []
    usual = PreparationSettings()
    small = replace(usual, ceilings_usd={**usual.ceilings_usd, CHAPTER_QUIZ: 0.002})
    for module in (work, preparer_module):
        monkeypatch.setattr(module, "preparation_settings", lambda: small)

    def model(system, messages):
        asked.append(system)
        reply = _model(system, messages)
        return Completion(reply, DEFAULT_ROLES["quiz_writer"].model, "end_turn", usage)

    usage = {"input_tokens": 1000, "output_tokens": 2000}  # $0.0011 a call
    monkeypatch.setattr(roles, "make_provider", lambda name, m, **o: FakeProvider(m, fn=model))
    pipeline.check()
    written = [system for system in asked if system.startswith(QUIZ_SYSTEM[:40])]
    assert len(written) == 8 and ANSWER_BLIND_SYSTEM not in asked  # no call after the first
    status = pipeline.status()
    assert {state.state for state in status.chapter_states[CHAPTER_QUIZ][:8]} == {STOPPED}
    assert pipeline.ready() == 7  # the last sections are not held by it
    told = pipeline.trouble()
    assert any(f"ceilings_usd[{CHAPTER_QUIZ!r}]" in message for message in told)
    assert pipeline.check(page_view=True) == []  # not tried again by itself
