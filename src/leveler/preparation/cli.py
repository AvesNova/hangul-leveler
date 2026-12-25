"""`leveler prepare status|check|work|retry BOOK`: a book's preparation (docs/preparation.md).

status  the state of every part of the book's sections (states.py), no model call
check   start the work due now (work.check), each as a detached `prepare work`
work    do one work item (work.do_work), then check: what is due after it starts
retry   try again what stopped for a permanent failure (a line "cleared" in the outcomes)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from leveler.preparation.parts import CHAPTER_PARTS, PARTS, RECORD
from leveler.preparation.states import (
    DONE,
    FAILED_STATE,
    NOT_STARTED,
    RECORD_WITHOUT_MODEL,
    RUNNING,
    SKIPPED,
    STOPPED,
    WAITING,
    WAITING_FOR_NETWORK,
    BookStatus,
    book_status,
    source_book_of,
)

# One character per state in the table of sections.
MARKS = {
    DONE: "+",
    RUNNING: "~",
    FAILED_STATE: "!",
    WAITING_FOR_NETWORK: "?",
    STOPPED: "x",
    SKIPPED: "-",
    WAITING: ".",
    NOT_STARTED: "_",
}


def format_status(status: BookStatus) -> str:
    """The status as plain text: the book's lines, counts per part and state, then one line per
    section with the reasons of what failed or stopped."""
    if not status.retold:
        return (
            f"{status.book} is read as written: its {len(status.sections)} chapters are offered "
            f"as they are ({status.ready_sections} of them); the preparation pipeline does not "
            "prepare this book"
        )
    through = status.term_list_through
    at_work = "; ".join(f"{part} of {pieces}" for part, pieces in status.at_work.items())
    lines = [
        f"{status.book} (retold, read as {status.reader_book}): "
        f"{status.ready_sections} of {len(status.sections)} sections ready",
        "term list through source chapter " + ("none" if through is None else str(through)),
        f"at work: {at_work or 'nothing'}",
        f"spent ${status.spent:.3f} on this book in all; the reader ${status.spent_window:.3f} "
        f"in the ceiling's window, ${status.money_left:.3f} left for new work",
    ]
    if status.stop:
        lines.append(f"stopped: {status.stop}")
    for waiting in status.network:
        lines.append(
            f"waiting for the network of {waiting['provider']} since {waiting['since']} "
            f"(UTC), {waiting['tries']} probes tried"
        )
    lines.append("")
    for part, states in status.counts().items():
        unit = "chapters" if part in CHAPTER_PARTS else "sections"
        counted = ", ".join(f"{state} {count}" for state, count in states.items()) or "none"
        lines.append(f"  {part:<10} {unit:<9} {counted}")
    without_model = sum(
        section.parts[RECORD].reason is not None and section.parts[RECORD].state == DONE
        for section in status.sections
    )
    if without_model:
        lines.append(f"  {RECORD_WITHOUT_MODEL}: {without_model} sections")
    for part in CHAPTER_PARTS:
        for chapter, state in enumerate(status.chapter_states[part]):
            if state.reason:
                lines.append(f"  {part} of chapter {chapter} {state.state}: {state.reason}")
    legend = ", ".join(f"{mark} {state}" for state, mark in MARKS.items())
    lines += ["", f"sections ({legend}; parts in the order {', '.join(PARTS)}):"]
    for section in status.sections:
        marks = "".join(MARKS[section.parts[part].state] for part in PARTS)
        ready = "ready" if section.ready else ""
        lines.append(f"  {section.number:>4} [{marks}] {section.section_id} {ready}".rstrip())
        for part in PARTS:
            state = section.parts[part]
            if state.reason and part not in CHAPTER_PARTS:
                lines.append(f"         {part} {state.state}: {state.reason}")
    return "\n".join(lines)


def _private_repo(args: argparse.Namespace) -> Path:
    from leveler.app.settings import AppSettings
    from leveler.data_format import check_data_format_or_exit

    private_repo = args.private_repo or AppSettings().private_repo
    check_data_format_or_exit(private_repo)
    return private_repo


def _status(args: argparse.Namespace) -> None:
    from dataclasses import replace

    from leveler.preparation.parts import RETELLING
    from leveler.preparation.settings import PreparationSettings

    private_repo = _private_repo(args)
    base = PreparationSettings()
    settings = replace(base, ceilings_usd={**base.ceilings_usd, RETELLING: args.retelling_ceiling})
    try:
        status = book_status(private_repo, args.book, settings)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if args.json:
        print(json.dumps(status.to_json(), ensure_ascii=False, indent=2))
    else:
        print(format_status(status))


def _inputs(args: argparse.Namespace):
    from leveler.preparation.work import Inputs

    return Inputs(
        _private_repo(args), args.lexicon, args.observations, args.facts, args.retelling_ceiling
    )


def _check(args: argparse.Namespace) -> None:
    from leveler.preparation.work import check

    started = check(_inputs(args), args.book, args.page_view)
    print("\n".join(f"started {work.describe()}" for work in started) or "nothing is due")


def _work(args: argparse.Namespace) -> None:
    from leveler.preparation.decide import Work
    from leveler.preparation.work import LOG_FILE, append_log, check, do_work

    inputs = _inputs(args)
    pieces = tuple(int(p) if args.part in CHAPTER_PARTS else p for p in args.piece)
    if len(args.route) != len(pieces):
        raise SystemExit("give one --route after each --piece")
    routes = tuple(args.route)
    work = Work(args.part, pieces, routes, page_view=args.page_view)
    do_work(inputs, args.book, work)
    log = inputs.private_repo / "rewrites" / args.book / LOG_FILE
    append_log(log, f"ended {work.describe()}")  # the server's thread sees the change
    check(inputs, args.book, page_view=False)  # what is due now that this work ended


def _retry(args: argparse.Namespace) -> None:
    from leveler.preparation.outcomes import CLEARED, note_book
    from leveler.preparation.retry import stop_waiting

    private_repo = _private_repo(args)
    source = source_book_of(private_repo, args.book)
    note_book(private_repo, source, CLEARED)
    stop_waiting(private_repo, source)
    print(f"{source}: what stopped for a failure is tried again at the next check")


def add_parser(sub) -> None:
    from leveler.cli import DATA_DIR, DEFAULT_LEXICON
    from leveler.learner.cli import model_arguments
    from leveler.preparation.decide import WITHOUT_MODEL
    from leveler.preparation.parts import RETELLING
    from leveler.preparation.settings import BATCH, DIRECT, PreparationSettings

    prepare = sub.add_parser("prepare", help="A book's preparation for its reader")
    prepare_sub = prepare.add_subparsers(dest="prepare_command", required=True, metavar="<action>")

    def book_argument(p: argparse.ArgumentParser) -> None:
        p.add_argument("book", help="A book slug: the source book or its rewritten copy")
        p.add_argument("--private-repo", type=Path, help="Default: the private data checkout")

    def ceiling_argument(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--retelling-ceiling",
            type=float,
            default=PreparationSettings().ceilings_usd[RETELLING],
            help="US dollars one section's retelling may cost (the server's --write-ahead)",
        )

    def work_arguments(p: argparse.ArgumentParser) -> None:
        p.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON)
        model_arguments(p)
        ceiling_argument(p)

    p = prepare_sub.add_parser(
        "status", help="The state of every part of every section of a book (no model call)"
    )
    book_argument(p)
    ceiling_argument(p)
    p.add_argument("--json", action="store_true", help="The status as the server sends it")
    p.set_defaults(handler=_status)

    p = prepare_sub.add_parser("check", help="Start the work due now for a book (model calls)")
    book_argument(p)
    work_arguments(p)
    p.add_argument(
        "--page-view", action="store_true", help="As a page view: retry possibly paid failures"
    )
    p.set_defaults(handler=_check)

    p = prepare_sub.add_parser(
        "work", help="Do one work item of a book's preparation, then check (model calls)"
    )
    p.add_argument("book", help="The source book's slug")
    p.add_argument("part", choices=PARTS)
    p.add_argument("--piece", action="append", required=True, help="Section id or chapter")
    p.add_argument(
        "--route",
        action="append",
        choices=(BATCH, DIRECT, WITHOUT_MODEL),
        required=True,
        help="The route of the piece before it",
    )
    p.add_argument("--page-view", action="store_true", help="Decided at a page view of the book")
    p.add_argument("--private-repo", type=Path, default=DATA_DIR / "external")
    work_arguments(p)
    p.set_defaults(handler=_work)

    p = prepare_sub.add_parser(
        "retry", help="Try again what stopped for a permanent failure (no model call)"
    )
    book_argument(p)
    p.set_defaults(handler=_retry)
