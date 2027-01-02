"""The model and settings of every model step (rewrite/step_settings.py): the file of the private
repository is what the server's preparation and the typed commands call with."""

import json
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import get_args, get_type_hints

import pytest

import leveler
from glossary_runs import EMPTY, recall_reply, write_active_run
from leveler.app.preparer import Preparer
from leveler.books.glossary import attempts
from leveler.books.glossary.calls import Budget, Prices
from leveler.books.glossary.listing import pipeline_recall_settings, pipeline_terms_settings
from leveler.books.glossary.recall_prompt import RECALL_SYSTEM_PROMPT
from leveler.books.glossary.store import active_list, glossary_dir
from leveler.books.word_record import stored_record
from leveler.cli import main
from leveler.errors import Refusal
from leveler.learner.current_strength import MODEL_VERSION
from leveler.paths import git_commit
from leveler.preparation import work
from leveler.preparation.decide import Work
from leveler.preparation.depth import route
from leveler.preparation.outcomes import FAILED, MADE_WITHOUT_MODEL, read_outcomes
from leveler.preparation.parts import (
    AMBIGUITY,
    BREAKS,
    CHAPTER_QUIZ,
    PARTS,
    QUESTIONS,
    RECORD,
    RETELLING,
    TERM_LIST,
)
from leveler.preparation.settings import ALWAYS, BATCH, DIRECT, NEVER, PreparationSettings
from leveler.preparation.states import DONE, STOPPED
from leveler.rewrite import library, plan, roles
from leveler.rewrite.breaks import save_ratings
from leveler.rewrite.difficulty import Budget as RetellingBudget
from leveler.rewrite.paid import CallLog
from leveler.rewrite.plan import SectionPlan
from leveler.rewrite.prompts import FACTS_SYSTEM, PROMPT_VERSION
from leveler.rewrite.providers import (
    PERMANENT,
    Completion,
    FakeProvider,
    FaultAfterSending,
    NoListedPrice,
    ProviderError,
)
from leveler.rewrite.roles import DEFAULT_ROLES, LOOP_ROLES, Calls, RoleSettings
from leveler.rewrite.run import SECTIONS_FILE
from leveler.rewrite.sections import SectionSizes, book_chapters
from leveler.rewrite.step_settings import (
    EFFORTS,
    PART_ROLES,
    StepSettings,
    settings_for_book,
    step_settings,
    step_settings_path,
)
from leveler.stored import read_jsonl
from test_preparation_work import BOOK, Pipeline
from test_rewrite_loop import _model, _scorer

REAL_STEP = work._step  # a step as its own command, which `Pipeline` replaces
OTHER_MODEL = "claude-opus-5-5"  # listed, and no role's default
UNPRICED_MODEL = "claude-fable-5-2"


def set_steps(private_repo: Path, **values) -> None:
    """The file with these lines; `rewriter__model` stands for `rewriter.model`."""
    path = step_settings_path(private_repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = {name.replace("__", "."): value for name, value in values.items()}
    path.write_text(json.dumps(lines, indent=2), encoding="utf-8")


@pytest.fixture
def pipeline(tmp_path, monkeypatch, lexicon_path):
    return Pipeline(tmp_path, monkeypatch, lexicon_path)


# --- the file ---


def test_the_file_holds_only_what_was_changed_beside_the_study_settings(tmp_path):
    assert step_settings(tmp_path) == StepSettings()
    assert StepSettings().roles == DEFAULT_ROLES and set(StepSettings().batching) == set(PARTS)
    set_steps(tmp_path, terms__effort=None, retelling__batching="never", checker__thinking=True)
    assert step_settings_path(tmp_path) == tmp_path / "reader" / "step_settings.json"
    settings = step_settings(tmp_path)
    changed = {role for role in DEFAULT_ROLES if settings.roles[role] != DEFAULT_ROLES[role]}
    assert changed == {"terms", "checker"}
    assert settings.roles["terms"].effort is None and settings.roles["checker"].thinking is True
    assert {part for part, how in settings.batching.items() if how != "auto"} == {RETELLING}


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("rewriters.model", OTHER_MODEL),
        ("rewriter.modle", OTHER_MODEL),
        ("rewriter", OTHER_MODEL),
        ("rewriter.batching", "never"),  # batching is of a part, not of a role
        ("retelling.model", OTHER_MODEL),
        ("rewriter.max_tokens", "64000"),
        ("rewriter.max_tokens", True),
        ("rewriter.thinking", "yes"),
        ("rewriter.provider", "nobody"),
        ("rewriter.provider", "fake"),
        ("rewriter.effort", "hihg"),
        ("rewriter.effort", ""),
        ("rewriter.model", None),
        ("retelling.batching", "sometimes"),
        ("rewriter.model", UNPRICED_MODEL),
    ],
)
def test_a_name_or_value_that_cannot_be_raises_and_is_named(tmp_path, name, value):
    set_steps(tmp_path, **{name.replace(".", "__"): value})
    with pytest.raises(Refusal, match=re.escape(name)):
        step_settings(tmp_path)


def test_a_file_that_cannot_be_read_raises_and_is_named(tmp_path):
    path = step_settings_path(tmp_path)
    path.parent.mkdir()
    for content in (b"[]", b"{", b'{"rewriter.model": "\xff"}'):  # the last is not UTF-8
        path.write_bytes(content)
        with pytest.raises(Refusal, match="step_settings.json"):
            step_settings(tmp_path)
    path.unlink()
    path.mkdir()
    with pytest.raises(Refusal, match="step_settings.json"):
        step_settings(tmp_path)


def test_the_efforts_are_those_the_sdk_allows(tmp_path):
    types = pytest.importorskip("anthropic.types.output_config_param")
    hint = get_type_hints(types.OutputConfigParam)["effort"]
    (allowed,) = (get_args(choice) for choice in get_args(hint) if get_args(choice))
    assert EFFORTS == allowed
    for effort in allowed:
        set_steps(tmp_path, rewriter__effort=effort)
        assert step_settings(tmp_path).roles["rewriter"].effort == effort


def test_a_provider_without_batches_needs_its_parts_never_batched(tmp_path):
    line = {"glosser__provider": "openrouter", "glosser__model": "vendor/model"}
    set_steps(tmp_path, **line)
    with pytest.raises(Refusal, match="record.batching"):
        step_settings(tmp_path)
    set_steps(tmp_path, **line, record__batching="never")
    assert step_settings(tmp_path).roles["glosser"].provider == "openrouter"


def test_no_model_is_named_outside_the_table_and_the_price_list():
    package = Path(leveler.__file__).parent
    named = {
        str(path.relative_to(package))
        for path in package.rglob("*.py")
        if re.search(r"claude-[a-z0-9]", path.read_text(encoding="utf-8"))
    }
    assert named == {"rewrite/roles.py", "rewrite/providers.py"}


# --- what the preparation calls with ---


class Stopped(RuntimeError):
    """The step has made its providers: far enough."""


def models_of(pipeline, monkeypatch, part: str) -> list[str]:
    """The models the preparation's work on `part` makes its providers with, by the real step
    commands, stopped before a call. A step that calls through `Calls` makes that of each role
    of the part."""
    made: list[str] = []

    def make(name, model, **options):
        made.append(model)
        return FakeProvider(model, fn=_stop)

    class StoppedCalls(Calls):
        def __init__(self, *arguments, **options):
            super().__init__(*arguments, **options)
            for role in PART_ROLES[part]:
                self._provider(role)
            raise Stopped

    status = pipeline.status()
    planned = next(s.section_id for s in status.sections if not s.published)
    piece = {TERM_LIST: 0, BREAKS: 13, CHAPTER_QUIZ: 0, QUESTIONS: planned, RETELLING: planned}.get(
        part, status.sections[0].section_id
    )
    with monkeypatch.context() as patch:
        patch.setattr(work, "_step", REAL_STEP)
        patch.setattr(roles, "make_provider", make)
        patch.setattr(roles, "Calls", StoppedCalls)
        patch.setattr(library.Library, "scorer", lambda *_: _scorer(), raising=False)
        patch.setattr(library.Library, "learner_fingerprint", lambda _: "a fit", raising=False)
        item = Work(part, (piece,), (DIRECT,))
        settings = pipeline.inputs.settings()
        work._run_part(pipeline.inputs, settings, status, item, lambda pieces, error: None)
    return made


def _stop(system, messages):
    raise Stopped


@pytest.mark.parametrize("part", PARTS)
def test_a_line_of_the_file_changes_the_model_the_preparation_uses(pipeline, monkeypatch, part):
    pipeline.check()  # sections published, one planned
    defaults = [DEFAULT_ROLES[role].model for role in PART_ROLES[part]]
    assert models_of(pipeline, monkeypatch, part) == defaults
    for number, role in enumerate(PART_ROLES[part]):
        set_steps(pipeline.repo, **{f"{role}__model": OTHER_MODEL})
        expected = [*defaults[:number], OTHER_MODEL, *defaults[number + 1 :]]
        assert models_of(pipeline, monkeypatch, part) == expected, role


def test_every_role_but_the_phrase_translator_is_of_a_part():
    of_parts = {role for names in PART_ROLES.values() for role in names}
    # that one is called by a command alone (`leveler study translate-phrases`)
    assert of_parts == set(DEFAULT_ROLES) - {roles.PHRASE_TRANSLATOR}


def test_a_commands_role_option_goes_over_the_file(pipeline, monkeypatch):
    set_steps(pipeline.repo, segmenter__model=OTHER_MODEL, segmenter__effort="low")
    seen = []

    class Seen(Calls):
        def __init__(self, chosen, *arguments, **options):
            seen.append(chosen)
            raise Stopped

    monkeypatch.setattr(roles, "Calls", Seen)
    step = ("rewrite", "breaks", BOOK, "--chapter", "0", "--max-cost", "1")
    other = ("--role", "segmenter.model=claude-haiku-5-5", "--role", "segmenter.effort=max")
    for extra in ((), other, ()):  # the last: nothing of the option is left in the process
        with pytest.raises(Stopped):
            REAL_STEP(pipeline.inputs, *step, *extra)
    step_settings_path(pipeline.repo).unlink()
    with pytest.raises(Stopped):
        REAL_STEP(pipeline.inputs, *step)
    assert [(r["segmenter"].model, r["segmenter"].effort) for r in seen] == [
        (OTHER_MODEL, "low"), ("claude-haiku-5-5", "max"), (OTHER_MODEL, "low"),
        ("claude-sonnet-5-5", None),
    ]  # fmt: skip


def rewrite_run(pipeline, monkeypatch, run_dir, *extra: str) -> None:
    """The real `rewrite run`, as an experiment."""
    paragraphs = book_chapters(pipeline.source)[0].paragraphs
    save_ratings(pipeline.source.parent, 0, paragraphs, "fake", {})
    monkeypatch.setattr(library.Library, "scorer", lambda *_: _scorer(), raising=False)
    monkeypatch.setattr(library.Library, "learner_fingerprint", lambda _: "a fit", raising=False)
    REAL_STEP(pipeline.inputs, "rewrite", "run", BOOK, "--chapter", "0", "--max-cost", "1",
              "--run-dir", str(run_dir), *extra)  # fmt: skip


def written_sections(run_dir) -> list[dict]:
    return read_jsonl(run_dir / SECTIONS_FILE)


def retell_with_fakes(pipeline, monkeypatch, run_dir, *extra: str) -> None:
    """`rewrite_run` to its end, with a fake plan; the pipeline's models are fakes too."""

    def plan_sections(scorer, book_words, sections, *arguments):
        return [SectionPlan(section, 0.0, 0.0, (), 0.0) for section in sections]

    monkeypatch.setattr(plan, "plan_sections", plan_sections)
    monkeypatch.setattr(library.Library, "reader_level", lambda *_: "the reader", raising=False)
    rewrite_run(pipeline, monkeypatch, run_dir, *extra)


def test_a_section_the_command_writes_says_what_made_it(pipeline, monkeypatch, tmp_path):
    set_steps(pipeline.repo, editor__model=OTHER_MODEL)
    retell_with_fakes(pipeline, monkeypatch, tmp_path / "run", "--passes", "draft,fix",
                      "--free-tap", "0.25")  # fmt: skip
    (record,) = written_sections(tmp_path / "run")
    made_by = record["made_by"]
    assert set(made_by) == {
        "book", "learner_model", "code_commit", "prompt_version", "roles", "section_sizes",
        "budget", "plan", "retelling",
    }  # fmt: skip
    assert made_by["book"] == BOOK
    assert made_by["learner_model"] == {"version": MODEL_VERSION, "fingerprint": "a fit"}
    assert made_by["code_commit"] == git_commit()
    assert made_by["prompt_version"] == PROMPT_VERSION
    assert set(made_by["roles"]) == set(LOOP_ROLES)
    assert made_by["roles"]["editor"]["model"] == OTHER_MODEL
    assert made_by["section_sizes"]["target"] == SectionSizes().target
    assert made_by["budget"]["target"]["high"] == RetellingBudget().target.high
    assert made_by["plan"]["free_tap"] == 0.25
    assert made_by["retelling"]["passes"] == ["draft", "fix"] == record["plan"]["passes"]
    # the record is the one place that says it
    assert not list((tmp_path / "run").glob("config*"))


def test_an_experiments_run_refuses_other_settings_and_a_reading_run_carries_on(
    pipeline, monkeypatch, tmp_path
):
    run_dir = tmp_path / "run"
    retell_with_fakes(pipeline, monkeypatch, run_dir, "--passes", "draft")
    retell_with_fakes(pipeline, monkeypatch, run_dir, "--passes", "draft")  # the same: resumes
    with pytest.raises(SystemExit, match="different retelling; use a new run"):
        retell_with_fakes(pipeline, monkeypatch, run_dir, "--passes", "draft,fix")
    retell_with_fakes(
        pipeline, monkeypatch, run_dir, "--passes", "draft,fix", "--settings-may-change"
    )
    assert len(written_sections(run_dir)) == 1  # a finished section is not written again


@pytest.mark.parametrize("role", ["editor", "rewriter", "fact_writer"])
def test_a_run_with_a_model_without_a_price_makes_no_call_at_all(
    pipeline, monkeypatch, tmp_path, role
):
    monkeypatch.setattr(roles, "make_provider", lambda *a, **o: pytest.fail("a provider was made"))
    with pytest.raises(SystemExit, match=UNPRICED_MODEL):
        option = f"{role}.model={UNPRICED_MODEL}"
        rewrite_run(pipeline, monkeypatch, tmp_path / "run", "--role", option)
    assert not (tmp_path / "run").exists()


def test_a_question_role_changed_makes_the_questions_of_unread_sections_again(pipeline):
    pipeline.check()
    assert pipeline.status().sections[7].parts[QUESTIONS].state == DONE and pipeline.check() == []
    set_steps(pipeline.repo, rewriter__model=OTHER_MODEL)  # it makes no questions
    assert pipeline.check() == []
    set_steps(pipeline.repo, fact_writer__model=OTHER_MODEL)
    assert [item.split()[1] for item in pipeline.check()] == [QUESTIONS]
    stored = pipeline.run_dir / "prepared" / f"{pipeline.status().sections[7].section_id}.json"
    made_by = json.loads(stored.read_text())["fingerprint"]["roles"]
    assert made_by["fact_writer"]["model"] == OTHER_MODEL
    assert pipeline.check() == []  # once


def test_the_term_list_is_judged_against_the_settings_of_the_books_repository(tmp_path):
    book = tmp_path / "books" / "story" / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text("# 장\n\n민지가 왔다.\n", encoding="utf-8")
    write_active_run(book, ["민지"])
    set_steps(tmp_path, terms__effort="high", recall__model=OTHER_MODEL)
    assert pipeline_terms_settings(book)["effort"] == "high"
    assert pipeline_recall_settings(book)["model"] == OTHER_MODEL
    assert settings_for_book(tmp_path / "text.md") == StepSettings()  # in no repository's books


def test_a_piece_that_stopped_for_good_waits_for_the_owner_after_a_change(pipeline, monkeypatch):
    questions, refused = work._questions, []

    def refusing(inputs, status, section_id, max_cost):
        if section_id.startswith("ch03") and not refused:
            refused.append(section_id)
            raise ProviderError("HTTP 404: no such model", PERMANENT, 404)
        questions(inputs, status, section_id, max_cost)

    monkeypatch.setattr(work, "_questions", refusing)
    pipeline.check()
    set_steps(pipeline.repo, rewriter__model=OTHER_MODEL)
    assert pipeline.check() == []
    assert pipeline.status().sections[3].parts[QUESTIONS].state == STOPPED
    main(["prepare", "retry", BOOK, "--private-repo", str(pipeline.repo)])
    pipeline.check()
    assert pipeline.ready() == 7


def test_a_file_that_cannot_be_starts_nothing_and_notes_no_failure(pipeline):
    set_steps(pipeline.repo, nobody__model=OTHER_MODEL)
    with pytest.raises(Refusal, match="nobody.model"):
        Preparer(pipeline.settings)  # the server does not start with it
    with pytest.raises(Refusal, match="nobody.model"):
        work.check(pipeline.inputs, BOOK, False)  # nor does a check of a running one
    assert pipeline.queue == []
    assert [line for line in read_outcomes(pipeline.repo, BOOK) if line["outcome"] == FAILED] == []
    assert pipeline.preparer.chosen({}) == [BOOK]  # what its thread asks outside a guard


# --- the file changed while work is under way ---


def failures_of(pipeline) -> list[dict]:
    lines = read_outcomes(pipeline.repo, BOOK)
    return [line for line in lines if line["outcome"] in (FAILED, MADE_WITHOUT_MODEL)]


def test_questions_made_while_their_role_was_changed_are_done_then_made_again(
    pipeline, monkeypatch
):
    changed = []

    def model(system, messages):
        if not changed and system.startswith(FACTS_SYSTEM[:40]):
            changed.append(True)
            set_steps(pipeline.repo, fact_writer__model=OTHER_MODEL)
        return _model(system, messages)

    monkeypatch.setattr(roles, "make_provider", lambda name, m, **o: FakeProvider(m, fn=model))
    for chapter in (0, 1):  # so that the questions of two sections are one piece of work
        paragraphs = book_chapters(pipeline.source)[chapter].paragraphs
        save_ratings(pipeline.source.parent, chapter, paragraphs, "fake", {})
    done = pipeline.check()
    assert changed and failures_of(pipeline) == []
    # out of date at the next check, and made again as any
    assert sum(item.startswith(f"{BOOK} {QUESTIONS} --piece ch00-") for item in done) == 2
    assert pipeline.ready() == 7 and pipeline.check() == []


@pytest.fixture
def first_list(pipeline, monkeypatch):
    """The pipeline's book with no term list yet, the real commands and a model that finds
    nothing; the file changes `terms` and `recall` at its first call."""
    shutil.rmtree(glossary_dir(pipeline.source))
    asked = []

    def model(system, messages):
        if not asked:
            set_steps(pipeline.repo, terms__effort="high", recall__effort="low")
        asked.append(system)
        if system == RECALL_SYSTEM_PROMPT:
            return recall_reply(messages[0]["content"], {})
        return json.dumps(EMPTY)

    monkeypatch.setattr(roles, "make_provider", lambda name, m, **o: FakeProvider(m, fn=model))
    monkeypatch.setattr(work, "_step", REAL_STEP)
    pipeline.asked = asked
    return pipeline


def test_a_first_list_made_while_its_roles_were_changed_is_the_active_one(first_list):
    step = ("books", "glossary", "run", BOOK, "--max-cost", "1", "--through-chapter")
    REAL_STEP(first_list.inputs, *step, "1")
    active = active_list(glossary_dir(first_list.source))
    assert active is not None and active.through_chapter == 1
    asked = len(first_list.asked)
    REAL_STEP(first_list.inputs, *step, "2")  # extended, with nothing asked again
    assert active_list(glossary_dir(first_list.source)) == replace(active, through_chapter=2)
    assert len(first_list.asked) == asked + 1


def test_the_preparations_first_list_is_judged_by_the_settings_it_started_with(first_list):
    work.do_work(first_list.inputs, BOOK, Work(TERM_LIST, (1,), (DIRECT,)))
    assert failures_of(first_list) == []
    assert first_list.status().term_list_through == 1


def test_a_list_is_activated_by_the_file_and_not_by_the_defaults(first_list):
    set_steps(first_list.repo, terms__effort="high", recall__effort="low")
    step = ("books", "glossary", "run", BOOK, "--max-cost", "1", "--through-chapter", "1")
    # an experiment: its settings are the code's defaults, not the file's
    defaults = ("--role", "terms.effort=xhigh", "--role", "recall.effort=high")
    REAL_STEP(first_list.inputs, *step, *defaults)
    assert active_list(glossary_dir(first_list.source)) is None
    REAL_STEP(first_list.inputs, *step)
    assert active_list(glossary_dir(first_list.source)).through_chapter == 1


def test_a_file_broken_while_a_record_is_made_leaves_no_mark(pipeline, monkeypatch):
    faked = work._step

    def step(inputs, *arguments: str) -> None:
        if arguments[1] == "meanings":
            step_settings_path(pipeline.repo).parent.mkdir(exist_ok=True)
            step_settings_path(pipeline.repo).write_text("{", encoding="utf-8")
            step_settings(inputs.private_repo)  # as the command reads them
        faked(inputs, *arguments)

    monkeypatch.setattr(work, "_step", step)
    with pytest.raises(SystemExit, match="step_settings.json"):  # the check after the work
        pipeline.check()
    assert failures_of(pipeline) == []
    book = pipeline.repo / "books" / f"{BOOK}-rewrite" / "book.md"
    assert stored_record(book, 0).model == "fake/model"
    with pytest.raises(Refusal, match="step_settings.json"):  # a work started now: nothing at all
        work.do_work(pipeline.inputs, BOOK, Work(RECORD, ("any",), (DIRECT,)))
    assert failures_of(pipeline) == []


# --- batching ---


def test_a_part_goes_always_or_never_in_batches_when_set_so(pipeline):
    usual = PreparationSettings()
    ways = {how: PreparationSettings(batching={**usual.batching, RETELLING: how})
            for how in (ALWAYS, NEVER)}  # fmt: skip
    for distance in range(0, 12):
        assert route(RETELLING, distance, ways[ALWAYS]) == BATCH
        assert route(RETELLING, distance, ways[NEVER]) == DIRECT
        for how in ways:
            assert route(QUESTIONS, distance, ways[how]) == route(QUESTIONS, distance, usual)
    set_steps(pipeline.repo, ambiguity__batching="always")
    assert pipeline.inputs.settings().batching == {**usual.batching, AMBIGUITY: ALWAYS}


# --- prices ---


def asked_of(provider, tmp_path, prices=None):
    return attempts.ask("first", "SYSTEM", "text", provider, Budget(1.0), prices, json.loads, None,
                        log=CallLog(tmp_path), label="step-1", role="terms")  # fmt: skip


class Named(FakeProvider):
    """A fake with another provider's name, so with its rule for prices."""

    def __init__(self, name: str, model: str, reply: Completion):
        super().__init__(model, script=[reply])
        self.name = name


def test_a_model_without_a_price_raises_before_a_call(tmp_path):
    reply = Completion("{}", UNPRICED_MODEL, "end_turn", {"input_tokens": 1e6})
    for name in ("anthropic", "openai-compatible"):
        provider = Named(name, UNPRICED_MODEL, reply)
        with pytest.raises(NoListedPrice, match=UNPRICED_MODEL):
            asked_of(provider, tmp_path)
        chosen = {"checker": RoleSettings(provider=name, model=UNPRICED_MODEL)}
        calls = Calls(chosen, tmp_path, Budget(1.0), lambda settings, p=provider: p)
        with pytest.raises(NoListedPrice, match=UNPRICED_MODEL):
            calls.text("checker", "SYSTEM", [{"role": "user", "content": "x"}], "s1")
        assert provider.calls == []
        # a price of its own given for the pass: it is used
        assert asked_of(provider, tmp_path, Prices(2.0, 0.0))["cost_usd"] == 2.0


def test_a_command_with_a_model_without_a_price_starts_no_run(pipeline, monkeypatch):
    runs = sorted((pipeline.source.parent / "glossary").iterdir())
    monkeypatch.setattr(roles, "make_provider", lambda *a, **o: pytest.fail("a provider was made"))
    step = ("books", "glossary", "run", BOOK, "--new-run")
    with pytest.raises(SystemExit, match=UNPRICED_MODEL):
        REAL_STEP(pipeline.inputs, *step, "--role", f"terms.model={UNPRICED_MODEL}")
    with pytest.raises(SystemExit, match="both --price-input and --price-output"):
        REAL_STEP(pipeline.inputs, *step, "--price-input", "1")
    assert sorted((pipeline.source.parent / "glossary").iterdir()) == runs


def test_a_reply_named_otherwise_costs_the_model_asked(tmp_path):
    dated = Completion("{}", "claude-haiku-5-5-20260901", "end_turn", {"output_tokens": 1e6})
    provider = Named("anthropic", "claude-haiku-5-5", dated)
    assert asked_of(provider, tmp_path)["cost_usd"] == pytest.approx(0.50)


def test_a_billed_reply_without_its_cost_is_a_fault_that_may_have_been_paid(tmp_path):
    provider = Named("openrouter", "vendor/model", Completion("{}", "vendor/model", "stop", {}))
    with pytest.raises(FaultAfterSending, match="vendor/model"):
        asked_of(provider, tmp_path)
    assert len(provider.calls) == 1
