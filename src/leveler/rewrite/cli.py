"""`leveler rewrite sections|run`. Registered from leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from .roles import DEFAULT_ROLES
from .sections import DEFAULT_SECTION_EOJEOL


def _base():
    from .. import cli

    return cli


def library_settings(args: argparse.Namespace):
    from leveler.app.settings import AppSettings

    return AppSettings(
        lexicon=args.lexicon,
        observations=args.observations,
        facts=args.facts,
        cache_dir=args.cache_dir,
        private_repo=args.private_repo,
    )


def _book_sections(args: argparse.Namespace, library):
    from .sections import book_chapters, chapter_sections

    path = library.book_path(args.book)
    chapters = book_chapters(path)
    chosen = args.chapter if args.chapter else list(range(len(chapters)))
    for index in chosen:
        if not 0 <= index < len(chapters):
            raise SystemExit(f"{args.book} has chapters 0 to {len(chapters) - 1}")
    sections = [
        section
        for index in chosen
        for section in chapter_sections(index, *chapters[index], args.section_eojeol)
    ]
    return path, chosen, sections


# --- sections ----------------------------------------------------------------


def _sections(args: argparse.Namespace) -> None:
    from .difficulty import Budget
    from .library import Library

    library = Library(library_settings(args))
    path, _, sections = _book_sections(args, library)
    scorer = library.scorer(path)
    budget = Budget()
    print(
        f"target: {budget.target.low:g}-{budget.target.high:g} expected taps per 100 eojeol; "
        + ", ".join(f"at most {c.taps:g} in any {c.eojeol} eojeol" for c in budget.target.caps)
    )
    for section in sections:
        if section.number == 1:
            total = sum(s.eojeol for s in sections if s.chapter == section.chapter)
            print(
                f"\n[{section.chapter}] {section.chapter_title}: {total} eojeol, "
                f"{section.count} sections"
            )
        difficulty = scorer.difficulty(section.paragraphs)
        windows = ", ".join(
            f"max {difficulty.window_max(c.eojeol):.2f}/{c.eojeol} "
            f"({len(difficulty.dense_spots(c))} over)"
            for c in budget.accept.caps
        )
        print(
            f"  {section.id}: {section.eojeol} eojeol, {len(section.paragraphs)} paragraphs, "
            f"{difficulty.expected_taps:.1f} expected taps = {difficulty.rate:.2f}/100; " + windows
        )
        hardest = ", ".join(
            f"{lemma} {taps:.1f}" + (f"x{n}" if n > 1 else "")
            for lemma, taps, n in difficulty.hardest(args.top)
        )
        print(f"    hardest: {hardest}")


# --- run ---------------------------------------------------------------------


def _role_overrides(items: list[str]) -> dict[str, dict]:
    """`role.setting=value` items, e.g. rewriter.model=claude-sonnet-5-5, checker.effort=low."""
    overrides: dict[str, dict] = {}
    for item in items:
        key, _, value = item.partition("=")
        role, _, setting = key.partition(".")
        if not value or setting not in ("provider", "model", "effort", "thinking", "max_tokens"):
            raise SystemExit(f"--role {item!r}: expected role.setting=value")
        parsed: object = value
        if setting == "thinking":
            parsed = value.lower() in ("1", "true", "yes", "on")
        elif setting == "max_tokens":
            parsed = int(value)
        overrides.setdefault(role, {})[setting] = parsed
    return overrides


def _run(args: argparse.Namespace) -> None:
    from leveler.books.glossary.calls import Budget as SpendCeiling
    from leveler.books.glossary.calls import CostCeilingReached

    from .difficulty import Budget
    from .library import Library
    from .roles import Calls, roles_with
    from .run import continue_run, rewrite_sections, run_config, start_run, write_book

    library = Library(library_settings(args))
    path, chapters, sections = _book_sections(args, library)
    roles = roles_with(_role_overrides(args.role))
    budget = Budget()
    scorer = library.scorer(path)
    run_dir = args.run_dir or (
        library.settings.private_repo
        / "rewrites"
        / args.book
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    config = run_config(
        args.book,
        chapters,
        args.section_eojeol,
        budget,
        roles,
        args.rounds,
        library.learner_fingerprint(),
    )
    start_run(run_dir, config)
    print(f"run directory: {run_dir}", file=sys.stderr)
    if args.continue_from:
        copied = continue_run(run_dir, args.continue_from)
        print(f"  continued {copied} finished sections from {args.continue_from}", file=sys.stderr)
    calls = Calls(roles, run_dir, SpendCeiling(args.max_cost))

    def publish(records: list[dict]) -> None:
        book = write_book(library.reader.books_dir, args.book, run_dir, records)
        print(f"  rewritten book: {book} ({len(records)} sections)", file=sys.stderr)

    try:
        records = rewrite_sections(
            sections,
            scorer,
            calls,
            budget,
            path.parent.name,
            library.names(path),
            args.rounds,
            args.limit,
            publish,
        )
    except CostCeilingReached as error:
        raise SystemExit(f"stopped: {error}") from None
    accepted = sum(record["accepted"] for record in records)
    print(
        f"{len(records)}/{len(sections)} sections done, {accepted} accepted; "
        f"spent ${calls.budget.spent:.2f} in this invocation"
    )


def _meanings(args: argparse.Namespace) -> None:
    from dataclasses import replace

    from leveler.books.glossary.calls import Budget as SpendCeiling

    from .library import Library
    from .meanings import (
        DEFAULT_GLOSSER,
        GLOSSER,
        GRAMMAR,
        WORDS,
        save_meanings,
        write_grammar,
        write_meanings,
    )
    from .roles import Calls

    library = Library(library_settings(args))
    path = library.book_path(args.book)
    chapter = library.reader.rendered_chapter(args.book, args.chapter)
    if chapter is None:
        raise SystemExit(f"{args.book} has no chapter {args.chapter}")
    settings = replace(DEFAULT_GLOSSER, model=args.model or DEFAULT_GLOSSER.model)
    out = args.out or path.parent / "meanings"
    calls = Calls({GLOSSER: settings}, out / "calls", SpendCeiling(args.max_cost))
    (out / "calls").mkdir(parents=True, exist_ok=True)
    writers = {WORDS: write_meanings, GRAMMAR: write_grammar}
    for kind in args.kind:
        meanings = writers[kind](
            calls,
            chapter["layout"].paragraph_texts,
            chapter["units"],
            f"{args.book}/{args.chapter}/{kind}",
        )
        saved = save_meanings(out, args.chapter, kind, chapter["version"], settings.model, meanings)
        print(f"{kind}: {len(meanings)} meanings -> {saved}")
    print(f"spent ${calls.budget.spent:.3f}")


# --- parser ------------------------------------------------------------------


def add_parser(sub) -> None:
    from leveler.learner.cli import model_arguments

    base = _base()
    rewrite = sub.add_parser("rewrite", help="Rewrite a book to the learner's level")
    rewrite_sub = rewrite.add_subparsers(dest="rewrite_command", required=True, metavar="<action>")

    def book_arguments(p: argparse.ArgumentParser) -> None:
        p.add_argument("book", help="Book slug under the private repo's books/")
        p.add_argument("--chapter", type=int, action="append", help="Chapter index (repeatable)")
        p.add_argument("--section-eojeol", type=int, default=DEFAULT_SECTION_EOJEOL)
        p.add_argument("--lexicon", type=Path, default=base.DEFAULT_LEXICON)
        model_arguments(p)
        p.add_argument("--private-repo", type=Path, default=base.DATA_DIR / "external")

    p = rewrite_sub.add_parser(
        "sections", help="Split chapters into sections and score them against the budget"
    )
    book_arguments(p)
    p.add_argument("--top", type=int, default=12, help="Hardest words shown per section")
    p.set_defaults(handler=_sections)

    p = rewrite_sub.add_parser(
        "meanings", help="Write the popup meanings of a chapter's words and grammar (model calls)"
    )
    p.add_argument("book", help="Book slug under the private repo's books/")
    p.add_argument("--chapter", type=int, required=True, help="Chapter index")
    p.add_argument(
        "--kind", choices=("words", "grammar"), action="append", required=True, help="Repeatable"
    )
    p.add_argument("--model", help="The glosser's model (default: Haiku)")
    p.add_argument("--out", type=Path, help="Directory for the meanings (default: the book's)")
    p.add_argument("--max-cost", type=float, required=True, help="US dollars")
    p.add_argument("--lexicon", type=Path, default=base.DEFAULT_LEXICON)
    model_arguments(p)
    p.add_argument("--private-repo", type=Path, default=base.DATA_DIR / "external")
    p.set_defaults(handler=_meanings)

    p = rewrite_sub.add_parser("run", help="Rewrite chapters section by section (model calls)")
    book_arguments(p)
    p.add_argument(
        "--max-cost", type=float, required=True, help="Stop before spending more (US dollars)"
    )
    p.add_argument("--rounds", type=int, default=3, help="Repairs after the draft")
    p.add_argument("--limit", type=int, help="Only rewrite this many not-yet-done sections")
    p.add_argument("--run-dir", type=Path, help="Exact run directory; reuse one to resume")
    p.add_argument(
        "--continue-from",
        type=Path,
        help="An earlier run whose finished sections a new run starts from, unchanged",
    )
    p.add_argument(
        "--role",
        action="append",
        default=[],
        metavar="ROLE.SETTING=VALUE",
        help=f"Change a role's model settings; roles: {', '.join(DEFAULT_ROLES)}",
    )
    p.set_defaults(handler=_run)
