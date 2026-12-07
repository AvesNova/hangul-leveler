"""`leveler books import`. Registered from leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from leveler.books.epub import EpubError, read_epub, to_markdown
from leveler.books.slug import is_valid_slug

_LISTED_CHAPTERS = 40


def _books_dir(args: argparse.Namespace) -> Path:
    if args.books_dir is not None:
        return args.books_dir
    from leveler.app.settings import AppSettings

    return AppSettings().private_repo / "books"


def _slug(args: argparse.Namespace, books_dir: Path) -> str:
    """The --slug, else the epub's own folder name when it already sits in `books_dir`."""
    epub_folder = args.epub.resolve().parent
    slug = args.slug or (epub_folder.name if epub_folder.parent == books_dir.resolve() else None)
    if slug is None:
        raise SystemExit("the epub is not inside a book folder: pass --slug")
    if not is_valid_slug(slug):
        raise SystemExit(f"slug {slug!r} must be lowercase ASCII words joined by hyphens")
    return slug


def _import(args: argparse.Namespace) -> None:
    books_dir = _books_dir(args)
    slug = _slug(args, books_dir)
    target = books_dir / slug
    markdown_path = target / "book.md"
    if markdown_path.exists() and not args.force:
        raise SystemExit(f"{markdown_path} exists: pass --force to replace it")
    try:
        book = read_epub(args.epub)
    except EpubError as error:
        raise SystemExit(str(error)) from None

    target.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(to_markdown(book), encoding="utf-8")
    epub_copy = target / "book.epub"
    if not epub_copy.exists() or not epub_copy.samefile(args.epub):
        shutil.copy2(args.epub, epub_copy)  # keep the original: the conversion rules may change

    total = sum(chapter.characters for chapter in book.chapters)
    print(f"{book.title}: {len(book.chapters)} chapters, {total} characters -> {markdown_path}")
    for chapter in book.chapters[:_LISTED_CHAPTERS]:
        print(f"  {chapter.characters:>7}  {chapter.title}")
    if len(book.chapters) > _LISTED_CHAPTERS:
        print(f"  ... {len(book.chapters) - _LISTED_CHAPTERS} more chapters")
    if book.textless_documents:
        print(f"skipped {len(book.textless_documents)} documents with no text (covers, images)")
    print("check the shortest chapters: copyright pages and adverts are converted like the rest")


def add_parser(sub) -> None:
    books = sub.add_parser("books", help="Manage the books in the private data checkout")
    books_sub = books.add_subparsers(dest="books_command", required=True, metavar="<action>")
    p = books_sub.add_parser("import", help="Convert an epub to books/<slug>/book.md")
    p.add_argument("epub", type=Path)
    p.add_argument(
        "--slug",
        help="Folder name (lowercase ASCII, hyphens). Default: the epub's folder, if it is "
        "already inside the books directory",
    )
    p.add_argument("--books-dir", type=Path, help="Default: the private checkout's books/")
    p.add_argument("--force", action="store_true", help="Replace an existing book.md")
    p.set_defaults(handler=_import)
