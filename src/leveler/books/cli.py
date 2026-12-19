"""`leveler books import`, `check` and `glossary`. Registered from leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from leveler.books.blocks import clean_markdown, is_image_block, split_chapters
from leveler.books.epub import EpubError, notes_markdown, read_epub, to_markdown
from leveler.books.slug import is_valid_slug

_LISTED_CHAPTERS = 40


def _books_dir(args: argparse.Namespace) -> Path:
    if args.books_dir is not None:
        return args.books_dir
    from leveler.app.settings import AppSettings
    from leveler.data_format import check_data_format_or_exit

    private_repo = AppSettings().private_repo
    check_data_format_or_exit(private_repo)
    return private_repo / "books"


def _slug(args: argparse.Namespace, books_dir: Path) -> str:
    """The --slug, else the source's own folder name when it already sits in `books_dir`."""
    source_folder = args.source.resolve().parent
    slug = args.slug or (
        source_folder.name if source_folder.parent == books_dir.resolve() else None
    )
    if slug is None:
        raise SystemExit("the source is not inside a book folder: pass --slug")
    if not is_valid_slug(slug):
        raise SystemExit(f"slug {slug!r} must be lowercase ASCII words joined by hyphens")
    return slug


def _report(args: argparse.Namespace, markdown_path: Path) -> None:
    """Print the intake report of `markdown_path`; exit non-zero if it fails the thresholds."""
    from leveler.app.settings import AppSettings
    from leveler.books.glossary.occurrences import resolver_with_terms, unmatched_words
    from leveler.books.glossary.store import book_term_set
    from leveler.books.intake_report import build_report
    from leveler.cli import load_lexicon
    from leveler.text import names as names_mod
    from leveler.text.analyser import shared_analyser
    from leveler.text.resolver import Resolver

    settings = AppSettings()
    lexicon = load_lexicon(args.lexicon or settings.lexicon, args.data_dir or settings.data_dir)
    plain = Resolver(shared_analyser(), lexicon, frozenset())
    resolver = resolver_with_terms(plain, book_term_set(markdown_path, unmatched_words(plain)))
    markdown = names_mod.normalise(markdown_path.read_text(encoding="utf-8"))
    report = build_report(markdown_path.parent.name, markdown, resolver)
    print(report.format())
    if report.problems:
        raise SystemExit(f"{markdown_path.parent.name}: intake report failed")


def _check(args: argparse.Namespace) -> None:
    path = args.book if args.book.suffix == ".md" else _books_dir(args) / args.book / "book.md"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist")
    _report(args, path)


def _import_markdown(args: argparse.Namespace, markdown_path: Path) -> None:
    """Clean an existing book.md (same cleaning as epub import) into `markdown_path`."""
    markdown = clean_markdown(args.source.read_text(encoding="utf-8")) + "\n"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown, encoding="utf-8")
    chapters = split_chapters(markdown, markdown_path.parent.name)
    images = sum(is_image_block(paragraph) for paragraph in markdown.split("\n\n"))
    print(f"{len(chapters)} chapters, {len(markdown)} characters, {images} image blocks "
          f"-> {markdown_path}")  # fmt: skip
    _report(args, markdown_path)


def _import(args: argparse.Namespace) -> None:
    books_dir = _books_dir(args)
    slug = _slug(args, books_dir)
    target = books_dir / slug
    markdown_path = target / "book.md"
    if markdown_path.exists() and not args.force:
        raise SystemExit(f"{markdown_path} exists: pass --force to replace it")
    if args.source.suffix.lower() == ".md":
        return _import_markdown(args, markdown_path)
    try:
        book = read_epub(args.source)
    except EpubError as error:
        raise SystemExit(str(error)) from None

    target.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(to_markdown(book), encoding="utf-8")
    notes = notes_markdown(book)
    notes_path = target / "notes.md"
    if notes:
        notes_path.write_text(notes, encoding="utf-8")
        count = sum(len(chapter.notes) for chapter in book.chapters)
        print(f"{count} footnotes taken out of the text -> {notes_path}")
    else:
        notes_path.unlink(missing_ok=True)
    epub_copy = target / "book.epub"
    if not epub_copy.exists() or not epub_copy.samefile(args.source):
        shutil.copy2(args.source, epub_copy)  # keep the original: the conversion rules may change

    total = sum(chapter.characters for chapter in book.chapters)
    print(f"{book.title}: {len(book.chapters)} chapters, {total} characters -> {markdown_path}")
    for chapter in book.chapters[:_LISTED_CHAPTERS]:
        print(f"  {chapter.characters:>7}  {chapter.title}")
    if len(book.chapters) > _LISTED_CHAPTERS:
        print(f"  ... {len(book.chapters) - _LISTED_CHAPTERS} more chapters")
    if book.textless_documents:
        print(f"skipped {len(book.textless_documents)} documents with no text (covers, images)")
    print("check the shortest chapters: copyright pages and adverts are converted like the rest")
    _report(args, markdown_path)


def _report_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lexicon", type=Path, help="Default: the app's lexicon table")
    parser.add_argument("--data-dir", type=Path, help="Default: the app's data directory (KRDict)")


def add_parser(sub) -> None:
    books = sub.add_parser("books", help="Manage the books in the private data checkout")
    books_sub = books.add_subparsers(dest="books_command", required=True, metavar="<action>")
    p = books_sub.add_parser(
        "import", help="Convert an epub, or clean an existing book.md, into books/<slug>/book.md"
    )
    p.add_argument("source", type=Path, help="An .epub, or a book.md to clean")
    p.add_argument(
        "--slug",
        help="Folder name (lowercase ASCII, hyphens). Default: the source's folder, if it is "
        "already inside the books directory",
    )
    p.add_argument("--books-dir", type=Path, help="Default: the private checkout's books/")
    p.add_argument("--force", action="store_true", help="Replace an existing book.md")
    _report_options(p)
    p.set_defaults(handler=_import)
    p = books_sub.add_parser(
        "check", help="Intake quality report for an existing book (exits 1 if it fails)"
    )
    p.add_argument("book", type=Path, help="A book slug, or the path of a book.md")
    p.add_argument("--books-dir", type=Path, help="Default: the private checkout's books/")
    _report_options(p)
    p.set_defaults(handler=_check)
    from leveler.books.glossary.cli import add_parser as add_glossary_parser

    add_glossary_parser(books_sub)
