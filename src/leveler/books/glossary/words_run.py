"""The words pass over a run's book (docs/glossary.md section 3.4).

Each step of the terms pass is cut into pieces of about 1,500 characters at block boundaries.
A piece is checked on its own, with the terms listed up to its step: its sentences are sent
numbered, each followed by its reader line, and the reply lists the written words the reader
shows wrongly and answers the homograph question for every term that is also a word. Pieces
are independent: they run in a thread pool in any order and the pass resumes at the pieces
without a record. A reply that is cut off, does not parse or fails gets one more try; then the
piece is marked failed and the run goes on. The records are in the run's `words.jsonl`, every
request and reply whole, and the decisions are what `reader.py` applies.

A piece that contains a flagged homograph term goes to `homograph_provider` when one is given
(the same model with some reasoning): without reasoning the model judged a man called 하늘 as the
sky in six of eight sentences of the stress story, with low reasoning in none. Other pieces need
no reasoning, and most pieces have no flagged term, so the extra cost stays small.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path

from leveler.books.annotation.steps import (
    DEFAULT_STEP_CHARACTERS,
    Step,
    book_steps,
    sentence_spans,
    step_pieces,
)
from leveler.books.glossary.attempts import ask
from leveler.books.glossary.calls import Budget, CostCeilingReached, Prices
from leveler.books.glossary.reader import GlossaryRun, reader_step
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import ResumeRefused
from leveler.books.glossary.store import (
    RunStore,
    active_run,
    code_version,
    glossary_dir,
    identity_differences,
    now,
    sha256_text,
)
from leveler.books.glossary.words_prompt import (
    WORDS_PROMPT_VERSION,
    WORDS_SYSTEM_PROMPT,
    words_user_message,
)
from leveler.books.glossary.words_reply import (
    SentenceView,
    check_words_reply,
    parse_words_reply,
)
from leveler.rewrite.providers import Provider
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

PIECE_CHARACTERS = 1_500
ATTEMPTS_PER_PIECE = 2  # the first call and one retry
DEFAULT_CONCURRENCY = 8
HOMOGRAPH, NAME, CONTENT = "homograph", "name", ""


@dataclass
class WordsRequest:
    book_path: Path
    model: str
    settings: dict = field(default_factory=dict)  # sent with every call; part of the identity
    piece_characters: int = PIECE_CHARACTERS
    concurrency: int = DEFAULT_CONCURRENCY
    prices: Prices = field(default_factory=Prices)
    max_cost: float | None = None
    steps: tuple[int, int] | None = None  # first and last step number to run
    run: str | None = None  # run id whose terms are used (default: the active run)
    directory: Path | None = None  # default: glossary/ next to the book


@dataclass
class WordsOutcome:
    run_id: str
    pieces_done: int = 0  # recorded in this call, failed ones included
    failed_pieces: list[tuple[int, int]] = field(default_factory=list)  # (step, piece)
    stopped: str | None = None  # why the pass stopped early (cost ceiling)


@dataclass(frozen=True)
class Piece:
    step: Step  # the piece as a step of its own (same number and chapter)
    index: int  # in its step, from 1
    sentences: tuple[SentenceView, ...]

    @property
    def has_homograph(self) -> bool:
        """A flagged homograph term occurs in the piece."""
        return any(unit.homograph for view in self.sentences for unit in view.units)

    @property
    def message(self) -> str:
        return words_user_message(
            [
                (view.text, [(unit.lemma, _mark(unit)) for unit in view.units])
                for view in self.sentences
            ]
        )


def _mark(unit) -> str:
    if unit.homograph:
        return HOMOGRAPH
    return CONTENT if unit.kind == "content" else NAME


def piece_sentences(piece: Step, glossary: GlossaryRun, base: Resolver) -> tuple[SentenceView, ...]:
    """The piece's sentences, each with the reader units that start in it."""
    units = reader_step(piece, glossary, base)
    views = []
    for start, end in sentence_spans(piece):
        inside = tuple(
            replace(unit, start=unit.start - start, end=unit.end - start)
            for unit in units
            if start <= unit.start < end
        )
        views.append(SentenceView(piece.text[start:end], inside))
    return tuple(views)


def pieces_of(
    steps: list[Step],
    piece_characters: int,
    glossary: GlossaryRun,
    base: Resolver,
    done: set[tuple[int, int]],
) -> list[Piece]:
    """The pieces of the steps without a record (`done`: their (step, piece) numbers)."""
    return [
        Piece(piece, index, piece_sentences(piece, glossary, base))
        for step in steps
        for index, piece in enumerate(step_pieces(step, piece_characters), start=1)
        if (step.number, index) not in done
    ]


def run_piece(
    piece: Piece,
    provider: Provider,
    budget: Budget,
    prices: Prices,
    sleep: Callable[[float], None],
    is_word: Callable[[str], bool],
) -> dict:
    """The record of one piece: its attempts and, when one succeeded, what was accepted and
    dropped. Raises CostCeilingReached before the first call when the ceiling could be passed."""
    budget.check()
    user = piece.message
    attempts: list[dict] = []
    for number in range(ATTEMPTS_PER_PIECE):
        attempt = ask(
            "first" if number == 0 else "retry",
            WORDS_SYSTEM_PROMPT,
            user,
            provider,
            budget,
            prices,
            sleep,
            parse_words_reply,
        )
        attempts.append(attempt)
        if attempt["status"] == "ok":
            break
    record = {
        "step": piece.step.number,
        "piece": piece.index,
        "chapter": piece.step.chapter,
        "characters": piece.step.characters,
        "sentences": len(piece.sentences),
        "has_homograph": piece.has_homograph,
        "prompt_version": WORDS_PROMPT_VERSION,
        "time": now(),
        "status": "failed",
        "accepted": [],
        "problems": [],
        "warnings": {},
        "flagged": 0,
        "unanswered": 0,
    }
    last = attempts[-1]
    if last["status"] == "ok":
        words, terms = last.pop("parsed")
        checked = check_words_reply(words, terms, list(piece.sentences), is_word)
        record.update(
            status="ok",
            accepted=checked.accepted,
            problems=checked.problems,
            warnings=checked.warnings,
            flagged=checked.flagged,
            unanswered=checked.unanswered,
        )
    for attempt in attempts:
        attempt.pop("parsed", None)
    return {**record, "attempts": attempts}


def _identity(request: WordsRequest, markdown: str, step_characters: int) -> dict:
    return {
        "book_sha256": sha256_text(markdown),
        "model": request.model,
        "settings": {
            **request.settings,
            "step_characters": step_characters,
            "piece_characters": request.piece_characters,
        },
        "prompt_version": WORDS_PROMPT_VERSION,
        "system_prompt_sha256": sha256_text(WORDS_SYSTEM_PROMPT),
        "prices": [request.prices.input_per_million, request.prices.output_per_million],
        "max_cost": request.max_cost,
        "code": code_version(),
    }


def _store(request: WordsRequest) -> RunStore:
    directory = request.directory or glossary_dir(request.book_path)
    run_id = request.run or active_run(directory)
    if run_id is None:
        raise ResumeRefused(f"no --run given and no active run in {directory}")
    store = RunStore(directory / run_id)
    if not store.exists() or not store.terms_path.is_file():
        raise ResumeRefused(f"no run with a terms list at {store.directory}")
    return store


def run_words_pass(
    request: WordsRequest,
    base: Resolver,
    provider: Provider,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = print,
    homograph_provider: Provider | None = None,
) -> WordsOutcome:
    """Run (or continue) the words pass over the selected steps of a run; see the module
    docstring. The pieces are cut with the step size the run's terms pass used."""
    store = _store(request)
    run = store.run()
    step_characters = run.get("settings", {}).get("step_characters") or DEFAULT_STEP_CHARACTERS
    markdown = normalise(request.book_path.read_text(encoding="utf-8"))
    identity = _identity(request, markdown, step_characters)
    if "words" in run:
        differences = identity_differences(run["words"], identity)
        if differences:
            raise ResumeRefused(
                f"{store.run_id} words were made with other {', '.join(differences)}"
            )
    else:
        store.update_run(words={"started": now(), **identity})
    first, last = request.steps or (1, 10**9)
    steps = [s for s in book_steps(markdown, step_characters) if first <= s.number <= last]
    done = {(record["step"], record["piece"]) for record in store.word_records()}
    glossary = GlossaryRun(store.terms())
    pieces = pieces_of(steps, request.piece_characters, glossary, base, done)
    budget = Budget(request.max_cost)
    outcome = WordsOutcome(store.run_id)
    with ThreadPoolExecutor(max_workers=max(request.concurrency, 1)) as pool:
        futures = {
            pool.submit(
                run_piece,
                piece,
                homograph_provider if homograph_provider and piece.has_homograph else provider,
                budget,
                request.prices,
                sleep,
                base.lexicon.is_word,
            ): piece
            for piece in pieces
        }
        for future in as_completed(futures):
            try:
                record = future.result()
            except CostCeilingReached as stop:
                outcome.stopped = str(stop)
                continue
            store.append_word_record(record)
            outcome.pieces_done += 1
            if record["status"] == "failed":
                outcome.failed_pieces.append((record["step"], record["piece"]))
            progress(
                f"step {record['step']} piece {record['piece']}: {record['status']}, "
                f"{len(record['accepted'])} decisions"
            )
    store.update_run(words={**store.run()["words"], "updated": now(), "stopped": outcome.stopped})
    store.report_path.write_text(format_report(store) + "\n", encoding="utf-8")
    return outcome
