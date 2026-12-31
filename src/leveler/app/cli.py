"""`leveler app` and `leveler study`. Registered from leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from leveler.app.settings import DEFAULT_PORT, HOST, AppSettings
from leveler.books.glossary.calls import SpendingStopped
from leveler.errors import Refusal
from leveler.learner.cli import model_arguments
from leveler.paths import DATA_DIR
from leveler.rewrite.roles import PHRASE_TRANSLATOR, role_argument

if TYPE_CHECKING:
    from leveler.app.phrase_translation import Outcome, PhraseTranslation, Work
    from leveler.app.reader import Reader


def tailscale_command(port: int) -> list[str]:
    """Puts the local server on the tailnet over HTTPS (reachable from the phone)."""
    return ["tailscale", "serve", "--bg", str(port)]


def _run(args: argparse.Namespace) -> None:
    import uvicorn

    from leveler.app.main import create_app

    settings = AppSettings(
        lexicon=args.lexicon,
        observations=args.observations,
        facts=args.facts,
        cache_dir=args.cache_dir,
        private_repo=args.private_repo,
        bootstrap_repetitions=args.bootstrap,
        backup_on_shutdown=not args.no_backup_on_shutdown,
        prepare_books=args.prepare,
    )
    command = " ".join(tailscale_command(args.port))
    if args.tailscale:
        subprocess.run(tailscale_command(args.port), check=True)
    else:
        print(f"To open it on your phone, run once:  {command}   (or pass --tailscale)")
    print(f"Serving on http://{HOST}:{args.port}")
    uvicorn.run(create_app(settings), host=HOST, port=args.port)


def _checks(args: argparse.Namespace) -> None:
    from leveler.app.study_report import print_checks

    print_checks()


def _fronts(args: argparse.Namespace) -> None:
    from leveler.app.study_report import print_fronts

    print_fronts()


def _replay(args: argparse.Namespace) -> None:
    from leveler.app.study_report import print_replay

    print_replay(args.block)


def _dollars(text: str) -> float:
    """A ceiling: a finite number above 0 (nothing is more than `nan`, so it would stop nothing)."""
    amount = float(text)
    if not 0 < amount < math.inf:
        raise ValueError
    return amount


def _count(text: str) -> int:
    if (count := int(text)) < 1:
        raise ValueError
    return count


def _translate_phrases(args: argparse.Namespace) -> None:
    from leveler.app.phrase_translation import PhraseTranslation
    from leveler.app.reader import Reader
    from leveler.app.word_fronts import WordFronts
    from leveler.data_format import check_data_format_or_exit
    from leveler.preparation.locks import working_on
    from leveler.rewrite.roles import role_overrides, roles_with
    from leveler.rewrite.step_settings import step_settings

    if not (args.cards or args.seen or args.most_frequent or args.book):
        raise Refusal("name the words: --cards, --seen, --most-frequent N or --book BOOK")
    reader = Reader(AppSettings())
    private_repo = reader.settings.private_repo
    check_data_format_or_exit(private_repo)
    of_role = {PHRASE_TRANSLATOR: step_settings(private_repo).roles[PHRASE_TRANSLATOR]}
    settings = roles_with(role_overrides(args.role), of_role)[PHRASE_TRANSLATOR]
    words = _chosen_words(args, reader)
    today = datetime.now(UTC).date().isoformat()
    translation = PhraseTranslation(WordFronts(reader), settings, today)
    if args.dry_run:
        _tell_work(translation, translation.work(words))
        return
    with working_on(private_repo, "glosses", "phrase-english", []) as held:
        if not held:
            raise Refusal("another process is translating phrases")
        work = translation.work(words)
        _tell_work(translation, work)
        outcome = translation.run(work, args.max_cost, lambda line: print(line, flush=True))
    _tell_outcome(outcome)
    if outcome.stopped:
        raise SpendingStopped(f"{outcome.stopped}. Run the command again to go on")


def _chosen_words(args: argparse.Namespace, reader: Reader) -> set[str]:
    from leveler.app import word_sets

    words = set()
    if args.cards:
        words |= word_sets.words_with_a_card(reader)
    if args.seen:
        words |= word_sets.words_with_a_seen_answer(reader, datetime.now(UTC))
    if args.most_frequent:
        words |= word_sets.most_frequent_words(reader, args.most_frequent)
    for book in args.book:
        words |= word_sets.words_of_book(reader, book)
    return words


def _tell_work(translation: PhraseTranslation, work: Work) -> None:
    print(f"words: {work.words}, of which {work.words_with_phrases} have a phrase")
    print(f"phrases already translated: {work.translated}")
    if work.answered:
        print(f"phrases answered in the call log and not stored yet: {len(work.answered)} (free)")
    print(f"phrases to translate: {work.to_translate}, in {len(work.calls)} calls")
    print(
        f"estimated cost: ${translation.estimated_cost(work):.3f} with "
        f"{translation.settings.model} (tokens as measured with Haiku 5.5 at high effort; second "
        f"asks not counted); one call can cost at most "
        f"${translation.most_a_call_can_cost(work):.4f}"
    )


def _tell_outcome(outcome: Outcome) -> None:
    print(
        f"stored: the English of {len(outcome.english)} phrases, {outcome.from_log} of them from "
        f"earlier calls; {outcome.replies} replies, ${outcome.spent:.4f} spent"
    )
    print(
        f"of these, with a bracket: {outcome.with_bracket}; "
        f"with a final full stop: {outcome.with_full_stop}"
    )
    print(f"calls that needed a second ask: {len(outcome.second_asks)}")
    for again in outcome.second_asks:
        print(f"  {again}")
    print(f"asked and without an answer: {len(outcome.unanswered)}; not asked: {outcome.not_asked}")
    for asked in outcome.unanswered:
        print(f"  {asked.word}  {asked.line}")


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("app", help=f"Run the web app on http://{HOST}:{DEFAULT_PORT}")
    model_arguments(p)
    p.add_argument("--lexicon", type=Path, default=DATA_DIR / "lexicon.csv")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--tailscale", action="store_true", help="also run `tailscale serve`")
    p.add_argument(
        "--prepare",
        action="store_true",
        help="Prepare the wanted books ahead of the reader (model calls; needs the model key in "
        "the environment), within the ceilings of preparation/settings.py",
    )
    p.add_argument(
        "--private-repo",
        type=Path,
        default=DATA_DIR / "external",
        help="git checkout of the private data repository (backup target)",
    )
    p.add_argument("--bootstrap", type=int, default=50, help="Bootstrap repetitions for the range")
    p.add_argument(
        "--no-backup-on-shutdown",
        action="store_true",
        help="do not commit and push learner logs when the server stops",
    )
    p.set_defaults(handler=_run)

    study = sub.add_parser("study", help="Check the study blocks against their forecasts")
    study_sub = study.add_subparsers(dest="study_command", required=True)
    p = study_sub.add_parser("checks", help="What was forecast for the blocks and what came")
    p.set_defaults(handler=_checks)
    p = study_sub.add_parser("fronts", help="Seconds and share passed, bare fronts and phrases")
    p.set_defaults(handler=_fronts)
    p = study_sub.add_parser("replay", help="Make the choices of a logged block again")
    p.add_argument("block", help="the block's id in study_blocks.jsonl")
    p.set_defaults(handler=_replay)
    p = study_sub.add_parser(
        "translate-phrases",
        help="Write the English of the phrases that cards of these words can show (model calls)",
    )
    p.add_argument("--cards", action="store_true", help="the words that have a card")
    p.add_argument("--seen", action="store_true", help="the words whose answer the reader has seen")
    p.add_argument("--most-frequent", type=_count, metavar="N", help="the N most frequent words")
    p.add_argument("--book", action="append", default=[], help="the words of a book (repeatable)")
    spending = p.add_mutually_exclusive_group(required=True)
    spending.add_argument(
        "--max-cost", type=_dollars, metavar="USD", help="Hard stop in US dollars, for this run"
    )
    spending.add_argument(
        "--dry-run", action="store_true", help="say what there is to do and what it would cost"
    )
    role_argument(p, PHRASE_TRANSLATOR)
    p.set_defaults(handler=_translate_phrases)
