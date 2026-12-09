"""Test helper: write a book's active glossary run with the given terms (invented ones)."""

from pathlib import Path

from leveler.books.glossary.store import RunStore, glossary_dir, set_active
from leveler.books.glossary.terms import KIND_NAME, Term, TermList


def write_active_run(book_path: Path, terms: list[str], kind: str = KIND_NAME) -> RunStore:
    """A run directory next to `book_path` whose terms.json lists `terms`, made active."""
    directory = glossary_dir(book_path)
    store = RunStore(directory / "20260101-000000-test")
    store.create({"run_id": store.run_id})
    store.write_terms(TermList([Term(term, kind, "a test term", 1, 0) for term in terms]))
    set_active(directory, store.run_id)
    return store
