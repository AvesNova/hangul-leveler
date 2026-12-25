"""`leveler prepare status BOOK`: the state of every part of a book's sections (states.py), with
no model call."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from leveler.preparation.parts import CHAPTER_PARTS, PARTS, RECORD
from leveler.preparation.states import (
    DONE,
    FAILED,
    NOT_STARTED,
    RECORD_WITHOUT_MODEL,
    RUNNING,
    SKIPPED,
    WAITING,
    BookStatus,
    book_status,
)

# One character per state in the table of sections.
MARKS = {DONE: "+", RUNNING: "~", FAILED: "!", SKIPPED: "-", WAITING: ".", NOT_STARTED: "_"}


def format_status(status: BookStatus) -> str:
    """The status as plain text: counts per part and state, then one line per section."""
    if not status.retold:
        return (
            f"{status.book} is read as written: its {len(status.sections)} chapters are offered "
            f"as they are ({status.ready_sections} of them); the preparation pipeline does not "
            "prepare this book"
        )
    through = status.term_list_through
    lines = [
        f"{status.book} (retold, read as {status.reader_book}): "
        f"{status.ready_sections} of {len(status.sections)} sections ready",
        "term list through source chapter "
        + ("none" if through is None else str(through))
        + f"; writer at work: {'yes' if status.writer_at_work else 'no'}"
        + f"; meanings at work: {'yes' if status.meanings_at_work else 'no'}",
        "",
    ]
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
    legend = ", ".join(f"{mark} {state}" for state, mark in MARKS.items())
    lines += ["", f"sections ({legend}; parts in the order {', '.join(PARTS)}):"]
    for section in status.sections:
        marks = "".join(MARKS[section.parts[part].state] for part in PARTS)
        number = "-" if section.number is None else str(section.number)
        ready = "ready" if section.ready else ""
        lines.append(f"  {number:>4} [{marks}] {section.section_id} {ready}".rstrip())
        for part in PARTS:
            state = section.parts[part]
            if state.reason and state.state == FAILED:
                lines.append(f"         {part} failed: {state.reason}")
            elif state.reason:
                lines.append(f"         {part}: {state.reason}")
    return "\n".join(lines)


def _status(args: argparse.Namespace) -> None:
    from leveler.app.settings import AppSettings
    from leveler.data_format import check_data_format_or_exit

    private_repo = args.private_repo or AppSettings().private_repo
    check_data_format_or_exit(private_repo)
    try:
        status = book_status(private_repo, args.book)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if args.json:
        print(json.dumps(status.to_json(), ensure_ascii=False, indent=2))
    else:
        print(format_status(status))


def add_parser(sub) -> None:
    prepare = sub.add_parser("prepare", help="A book's preparation for its reader")
    prepare_sub = prepare.add_subparsers(dest="prepare_command", required=True, metavar="<action>")
    p = prepare_sub.add_parser(
        "status", help="The state of every part of every section of a book (no model call)"
    )
    p.add_argument("book", help="A book slug: the source book or its rewritten copy")
    p.add_argument("--private-repo", type=Path, help="Default: the private data checkout")
    p.add_argument("--json", action="store_true", help="The status as the server sends it")
    p.set_defaults(handler=_status)
