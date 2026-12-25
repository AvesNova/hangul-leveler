"""`leveler books add`, `status` and `glossary`. Registered from leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
from pathlib import Path


def _books_dir(args: argparse.Namespace) -> Path:
    if args.books_dir is not None:
        return args.books_dir
    from leveler.app.settings import AppSettings
    from leveler.data_format import check_data_format_or_exit

    private_repo = AppSettings().private_repo
    check_data_format_or_exit(private_repo)
    return private_repo / "books"


def _add(args: argparse.Namespace) -> None:
    """A thin command over `intake.add_book`: everything it does, the function does."""
    from leveler.app.settings import AppSettings
    from leveler.books.intake import BookRefused, Languages, add_book, format_status
    from leveler.cli import load_lexicon

    settings = AppSettings()
    books_dir = _books_dir(args)
    languages = Languages(args.book_language, args.reading_language, args.explaining_language)
    lexicon = load_lexicon(args.lexicon or settings.lexicon, args.data_dir or settings.data_dir)
    try:
        added = add_book(args.source, books_dir, languages, lexicon, args.slug, args.separate_copy)
    except BookRefused as refused:
        raise SystemExit(f"not added ({refused.reason}): {refused}") from None
    print(f"added -> {added.path}")
    print(format_status(added.slug, added.record))


def _status(args: argparse.Namespace) -> None:
    from leveler.books.annotation.steps import last_chapter
    from leveler.books.glossary.store import active_list, glossary_dir
    from leveler.books.intake import format_status, read_book_record
    from leveler.text.names import normalise

    path = _books_dir(args) / args.book / "book.md"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist")
    try:
        record = read_book_record(path.parent)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print(format_status(args.book, record))
    active = active_list(glossary_dir(path))
    last = last_chapter(normalise(path.read_text(encoding="utf-8")))
    if active is None:
        print("  term list: none yet")
    else:
        print(
            f"  term list: run {active.run_id}, accepted through chapter "
            f"{active.through_chapter} of chapters 0 to {last}"
        )


def lexicon_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lexicon", type=Path, help="Default: the app's lexicon table")
    parser.add_argument("--data-dir", type=Path, help="Default: the app's data directory (KRDict)")


def add_parser(sub) -> None:
    books = sub.add_parser("books", help="Manage the books in the private data checkout")
    books_sub = books.add_subparsers(dest="books_command", required=True, metavar="<action>")
    p = books_sub.add_parser(
        "add",
        help="Add a book from an epub or a Markdown file: its text, chapters, quality check "
        "and record, with no model call",
    )
    p.add_argument("source", type=Path, help="An .epub, or a .md with # chapter headings")
    p.add_argument("--book-language", required=True, help="The language the book is in (ko)")
    p.add_argument("--reading-language", required=True, help="The language it is read in (ko)")
    p.add_argument(
        "--explaining-language", required=True, help="The language words are explained in (en)"
    )
    p.add_argument(
        "--slug",
        help="Folder name (lowercase ASCII, hyphens). Default: made from the file's name",
    )
    p.add_argument(
        "--separate-copy",
        action="store_true",
        help="Add the book although another book already holds the same text",
    )
    p.add_argument("--books-dir", type=Path, help="Default: the private checkout's books/")
    lexicon_options(p)
    p.set_defaults(handler=_add)
    p = books_sub.add_parser(
        "status", help="What intake recorded about a book, and how far its term list reaches"
    )
    p.add_argument("book", help="A book slug")
    p.add_argument("--books-dir", type=Path, help="Default: the private checkout's books/")
    p.set_defaults(handler=_status)
    from leveler.books.glossary.cli import add_parser as add_glossary_parser

    add_glossary_parser(books_sub)
