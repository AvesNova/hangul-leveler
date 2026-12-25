"""The recall check of a term list (docs/glossary.md section 3.1, "Recall check").

The terms pass reads each passage and the model decides what to notice; what it does not notice
is lost silently, and differs from run to run. After the terms pass has covered the whole book,
code lists every written form that recurs in the book (`RECURRING_USES` uses or more) and that
neither the dictionary nor the list explains (`acceptance.walk_unexplained`, with the run's whole
list as names). The model is asked only about those forms, `BATCH_FORMS` a call, each with
`EXAMPLES_PER_FORM` sentences of the book, and gives each a verdict: name, invented, word or
form. Forms judged a name or an invented word are added to the list, at the step and chapter of
their first use; the others are only recorded. The questions are the same on every run because
code computes them; only the narrow answers are sampled.

A round asks about every form without a verdict. Adding a name can change how the text around it
is read, so the next round recomputes the questions; a run has at most `MAX_ROUNDS` rounds in all,
counting those of earlier calls. Forms left without a verdict then fail acceptance.

A batch gets `ATTEMPTS_PER_BATCH` tries, kinds `first` and `retry`. If both fail, its record is
written as failed (paid attempts kept) and each half is asked, with kinds prefixed `half 1 ` and
`half 2 ` (nested: `half 1 half 2 first`), down to one form. A single form that fails both tries
stops the check with `RecallFailed`. Every successful batch or half is its own record in
`recall.jsonl`; a call that continues asks only the forms without a verdict. The cost ceiling is
checked before every call; when it is reached the check stops and the records so far stay.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from leveler.books.annotation.steps import (
    DEFAULT_STEP_CHARACTERS,
    Step,
    book_steps,
    text_sentence_spans,
)
from leveler.books.glossary.acceptance import RECURRING_USES, UnexplainedUse, walk_unexplained
from leveler.books.glossary.attempts import ask
from leveler.books.glossary.calls import Budget, CostCeilingReached, Prices
from leveler.books.glossary.recall_prompt import (
    RECALL_PROMPT_VERSION,
    RECALL_SYSTEM_PROMPT,
    VERDICT_INVENTED,
    VERDICT_NAME,
    parse_recall_reply,
    recall_user_message,
)
from leveler.books.glossary.reply import check_proposals
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import ResumeRefused, existing_run_store, last_reason
from leveler.books.glossary.store import (
    RunStore,
    code_version,
    now,
    recall_verdicts,
    sha256_text,
)
from leveler.books.glossary.terms import KIND_INVENTED, KIND_NAME, Proposal, TermList
from leveler.rewrite.providers import Provider
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

BATCH_FORMS = 20  # forms in one call
EXAMPLES_PER_FORM = 3  # sentences of the book sent with a form
EXAMPLE_CHARACTERS = 300  # longest sentence sent whole; longer ones are cut to a window
MAX_ROUNDS = 3  # in all, over the calls of a run
ATTEMPTS_PER_BATCH = 2  # the first call and one retry
_WHITESPACE = re.compile(r"\s+")


class RecallFailed(RuntimeError):
    """A single form could not be judged in two tries; the check is stopped (its failed record
    is in `recall.jsonl`)."""


@dataclass(frozen=True)
class Question:
    """A form to judge: how often the book writes it, where it first stands, and sentences."""

    form: str
    uses: int
    first_step: int
    first_chapter: int
    examples: tuple[str, ...]

    def to_json(self) -> dict:
        return {
            "form": self.form,
            "uses": self.uses,
            "first_step": self.first_step,
            "first_chapter": self.first_chapter,
            "examples": list(self.examples),
        }


@dataclass
class RecallRequest:
    book_path: Path
    model: str
    settings: dict = field(default_factory=dict)  # the role settings; stored with every record
    params: dict = field(default_factory=dict)  # per-call settings of the provider
    prices: Prices = field(default_factory=Prices)
    max_cost: float | None = None
    run: str | None = None  # run id (default: the active run)
    directory: Path | None = None  # default: glossary/ next to the book


@dataclass
class RecallOutcome:
    run_id: str
    rounds: int = 0  # rounds asked in this call
    forms_judged: int = 0  # in this call
    terms_added: int = 0  # in this call
    stopped: str | None = None  # why the check stopped early (cost ceiling)
    spent: float = 0.0  # US dollars, in this call


def sentence_around(use: UnexplainedUse) -> str:
    """The sentence of the use, whitespace collapsed; one longer than `EXAMPLE_CHARACTERS` is
    cut to a window of that many characters holding the form, with `…` at a cut end."""
    text = use.step.pieces[use.piece].text
    start, end = next(
        (start, end) for start, end in text_sentence_spans(text) if start <= use.start < end
    )
    sentence = text[start : start + len(text[start:end].rstrip())]
    first, last = use.start - start, use.end - start
    cut_start, cut_end = 0, len(sentence)
    if len(sentence) > EXAMPLE_CHARACTERS:
        cut_start = max(0, first - (EXAMPLE_CHARACTERS - (last - first)) // 2)
        cut_end = min(len(sentence), cut_start + EXAMPLE_CHARACTERS)
        cut_start = max(0, cut_end - EXAMPLE_CHARACTERS)
    window = _WHITESPACE.sub(" ", sentence[cut_start:cut_end]).strip()
    return ("…" if cut_start > 0 else "") + window + ("…" if cut_end < len(sentence) else "")


def example_sentences(uses: list[UnexplainedUse]) -> tuple[str, ...]:
    """The sentences of the first, the middle (`len // 2`) and the last use, in that order,
    without repeats, at most `EXAMPLES_PER_FORM`."""
    chosen = (uses[0], uses[len(uses) // 2], uses[-1])
    sentences = dict.fromkeys(sentence_around(use) for use in chosen)
    return tuple(sentences)[:EXAMPLES_PER_FORM]


def recall_questions(
    steps: list[Step], terms: TermList, base: Resolver, judged: set[str]
) -> list[Question]:
    """The recurring unexplained forms (`RECURRING_USES` uses or more, `terms` as the names) not
    in `judged`, ordered by first step, then form."""
    uses, _ = walk_unexplained(steps, terms, base)
    by_form: dict[str, list[UnexplainedUse]] = {}
    for use in uses:
        by_form.setdefault(use.word, []).append(use)
    questions = [
        Question(
            form,
            len(found),
            found[0].step.number,
            found[0].step.chapter,
            example_sentences(found),
        )
        for form, found in by_form.items()
        if len(found) >= RECURRING_USES and form not in judged
    ]
    return sorted(questions, key=lambda question: (question.first_step, question.form))


def verdict_proposal(verdict: dict) -> Proposal | None:
    """The term a verdict adds to the list, or None for a word or a piece of a word."""
    if verdict["is"] == VERDICT_NAME:
        return Proposal(KIND_NAME, verdict["form"], verdict["description"])
    if verdict["is"] == VERDICT_INVENTED:
        return Proposal(KIND_INVENTED, verdict["form"], verdict["description"], verdict["gloss"])
    return None


class _Check:
    """One call of the recall check: the store, the running list and what has been spent."""

    def __init__(
        self,
        request: RecallRequest,
        store: RunStore,
        terms: TermList,
        provider: Provider,
        sleep: Callable[[float], None],
        progress: Callable[[str], None],
    ):
        self.request, self.store, self.terms = request, store, terms
        self.provider, self.sleep, self.progress = provider, sleep, progress
        self.budget = Budget(request.max_cost)
        self.outcome = RecallOutcome(store.run_id)
        self.round = 0
        self.batch = 0  # records written in the round
        self.unjudged = 0  # forms of the round still without a verdict

    def run_round(self, questions: list[Question]) -> None:
        self.batch = sum(record["round"] == self.round for record in self.store.recall_records())
        self.unjudged = len(questions)
        for first in range(0, len(questions), BATCH_FORMS):
            self.judge(questions[first : first + BATCH_FORMS], "")

    def judge(self, questions: list[Question], prefix: str) -> None:
        """Ask about `questions` (two tries), then in halves if both fail; one record each."""
        forms = [question.form for question in questions]
        user = recall_user_message(questions)
        attempts: list[dict] = []
        try:
            for kind in ("first", "retry"):
                self.budget.check()
                attempts.append(
                    ask(
                        prefix + kind,
                        RECALL_SYSTEM_PROMPT,
                        user,
                        self.provider,
                        self.budget,
                        self.request.prices,
                        self.sleep,
                        parse_recall_reply(forms),
                        self.request.params,
                    )
                )
                if attempts[-1]["status"] == "ok":
                    return self._record_verdicts(questions, attempts)
        except CostCeilingReached as stop:
            if attempts:  # paid attempts are kept; the batch is asked again on a later call
                self._record_failure(questions, attempts, f"stopped by the cost ceiling: {stop}")
            raise
        reason = last_reason(attempts)
        if len(questions) == 1:
            self._record_failure(questions, attempts, f"failed twice ({reason})")
            raise RecallFailed(
                f"round {self.round}: {forms[0]} could not be judged ({reason}); "
                f"{self.unjudged} forms left unjudged"
            )
        self._record_failure(questions, attempts, f"failed twice ({reason}); asked in halves")
        middle = -(-len(questions) // 2)
        self.judge(questions[:middle], prefix + "half 1 ")
        self.judge(questions[middle:], prefix + "half 2 ")

    def _record(self, questions: list[Question], attempts: list[dict], **fields) -> dict:
        self.batch += 1
        for attempt in attempts:
            attempt.pop("parsed", None)
        record = {
            "round": self.round,
            "batch": self.batch,
            "model": self.request.model,
            "settings": self.request.settings,
            "prompt_version": RECALL_PROMPT_VERSION,
            "system_prompt_sha256": sha256_text(RECALL_SYSTEM_PROMPT),
            "time": now(),
            "questions": [question.to_json() for question in questions],
            "verdicts": [],
            "accepted": [],
            "problems": [],
            **fields,
            "attempts": attempts,
        }
        self.store.append_recall_record(record)
        return record

    def _record_failure(self, questions: list[Question], attempts: list[dict], why: str) -> None:
        self._record(questions, attempts, status="failed", failure=why)

    def _record_verdicts(self, questions: list[Question], attempts: list[dict]) -> None:
        verdicts = attempts[-1]["parsed"]
        proposals = [
            proposal for verdict in verdicts if (proposal := verdict_proposal(verdict)) is not None
        ]
        checked = check_proposals(
            proposals, self.terms, frozenset(proposal.term for proposal in proposals)
        )
        where = {question.form: question for question in questions}
        accepted = []
        for proposal in checked.accepted:
            question = where[proposal.term]
            self.terms.fold([proposal], question.first_step, question.first_chapter)
            accepted.append(
                {
                    "proposal": proposal.to_json(),
                    "step": question.first_step,
                    "chapter": question.first_chapter,
                }
            )
        self._record(
            questions,
            attempts,
            status="ok",
            verdicts=verdicts,
            accepted=accepted,
            problems=checked.problems,
        )
        self.store.write_terms(self.terms)
        self.unjudged -= len(questions)
        self.outcome.forms_judged += len(questions)
        self.outcome.terms_added += len(accepted)
        self.progress(
            f"recall round {self.round}: {len(questions)} forms judged, "
            f"{len(accepted)} terms added, {self.unjudged} left"
        )


def _started_with(request: RecallRequest, markdown: str, step_characters: int) -> dict:
    """What run.json keeps of the check's first call. A later call may use another model,
    settings or prompt: every record names its own."""
    return {
        "started": now(),
        "book_sha256": sha256_text(markdown),
        "model": request.model,
        "settings": {
            **request.settings,
            "step_characters": step_characters,
            "batch_forms": BATCH_FORMS,
            "examples_per_form": EXAMPLES_PER_FORM,
            "example_characters": EXAMPLE_CHARACTERS,
            "recurring_uses": RECURRING_USES,
        },
        "prompt_version": RECALL_PROMPT_VERSION,
        "system_prompt_sha256": sha256_text(RECALL_SYSTEM_PROMPT),
        "prices": [request.prices.input_per_million, request.prices.output_per_million],
        "max_cost": request.max_cost,
        "code": code_version(),
    }


def _next_round(store: RunStore) -> int:
    """The round to ask: the one a stopped call left open, else the one after the last recorded."""
    open_round = store.run().get("recall", {}).get("open_round")
    if open_round is not None:
        return open_round
    return max((record["round"] for record in store.recall_records()), default=0) + 1


def run_recall_check(
    request: RecallRequest,
    base: Resolver,
    provider: Provider,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = print,
) -> RecallOutcome:
    """Run (or continue) the recall check on a run whose terms pass covers the book; see the
    module docstring. Raises ResumeRefused, RecallFailed, and the errors of a refused request."""
    store = existing_run_store(request.book_path, request.run, request.directory)
    run = store.run()
    markdown = normalise(request.book_path.read_text(encoding="utf-8"))
    if run["book_sha256"] != sha256_text(markdown):
        raise ResumeRefused(f"{store.run_id} was made from another text of the book")
    step_characters = run.get("settings", {}).get("step_characters") or DEFAULT_STEP_CHARACTERS
    steps = book_steps(markdown, step_characters)
    done = {record["step"] for record in store.records() if record["status"] == "ok"}
    if any(step.number not in done for step in steps):
        raise ResumeRefused(f"{store.run_id}: the terms pass has not covered the book")
    if "recall" not in run:
        store.update_run(recall=_started_with(request, markdown, step_characters))
    _forget_judgement(store)
    check = _Check(request, store, store.replay(), provider, sleep, progress)
    failure: RecallFailed | None = None
    try:
        check.round = _next_round(store)
        while check.round <= MAX_ROUNDS:
            questions = recall_questions(steps, check.terms, base, set(recall_verdicts(store)))
            if not questions:
                break
            _set_recall(store, open_round=check.round)
            check.run_round(questions)
            check.outcome.rounds += 1
            check.round += 1
        _set_recall(store, open_round=None)
    except CostCeilingReached as stop:
        check.outcome.stopped = str(stop)
    except RecallFailed as failed:
        failure = failed
    check.outcome.spent = check.budget.spent
    _set_recall(store, updated=now(), stopped=str(failure) if failure else check.outcome.stopped)
    store.report_path.write_text(format_report(store) + "\n", encoding="utf-8")
    if failure:
        raise failure
    return check.outcome


def _forget_judgement(store: RunStore) -> None:
    """Drop the run's stored acceptance: the check may change the list, so a judgement made
    before it no longer describes the run (the caller judges again afterwards)."""
    run = store.run()
    if run.pop("acceptance", None) is not None:
        store.write_run(run)


def _set_recall(store: RunStore, **fields) -> None:
    store.update_run(recall={**store.run()["recall"], **fields})
