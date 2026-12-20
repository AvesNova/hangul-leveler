"""The reader's place among the written sections, and `rewrite next --until-ahead`."""

import argparse
import fcntl
import json
import multiprocessing
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from leveler.books.rewritten import REWRITE_FILE
from leveler.rewrite import ahead, cli, roles
from leveler.rewrite.ahead import (
    DIRECT_WITHIN_SECTIONS,
    a_writer_is_at_work,
    last_shown_chapter,
    only_writer_of,
    reader_is_near_the_end,
    sections_ahead_of_reader,
    written_sections,
)
from test_reading_log import shown_event

BOOK = "story-rewrite"


def write_events(tmp_path: Path, shown: list[tuple[str, int, int]]) -> Path:
    """An event log with `shown` events (book, chapter, day of December 2026)."""
    path = tmp_path / "reader" / "events.jsonl"
    path.parent.mkdir(exist_ok=True)
    events = [
        shown_event(book=book, chapter=chapter, time=datetime(2026, 12, day, tzinfo=UTC))
        for book, chapter, day in shown
    ]
    path.write_text("".join(e.model_dump_json(exclude_none=True) + "\n" for e in events))
    return path


def publish(tmp_path: Path, count: int) -> Path:
    books = tmp_path / "books"
    (books / BOOK).mkdir(parents=True, exist_ok=True)
    sections = [{"id": f"ch00-s{n:02d}-x"} for n in range(count)]
    (books / BOOK / REWRITE_FILE).write_text(json.dumps({"sections": sections}))
    return books


def test_the_reader_is_where_the_latest_page_of_the_book_was_shown(tmp_path):
    path = write_events(tmp_path, [(BOOK, 4, 3), (BOOK, 2, 5), ("other-rewrite", 9, 6)])
    assert last_shown_chapter(path, BOOK) == 2  # the latest, not the furthest
    assert last_shown_chapter(path, "never-shown") is None
    assert last_shown_chapter(tmp_path / "missing.jsonl", BOOK) is None


def test_sections_ahead_count_those_after_the_last_shown_one():
    assert sections_ahead_of_reader(None, 3) == 3  # never shown: the reader is before the first
    assert sections_ahead_of_reader(0, 3) == 2
    assert sections_ahead_of_reader(2, 3) == 0
    assert sections_ahead_of_reader(None, 0) == 0


def test_the_danger_zone_is_fewer_than_two_written_sections_after_the_reader(tmp_path):
    assert DIRECT_WITHIN_SECTIONS == 2
    events = write_events(tmp_path, [(BOOK, 3, 1)])
    books = publish(tmp_path, 4)  # sections 0-3, reader on 3
    assert reader_is_near_the_end(events, books, BOOK)
    books = publish(tmp_path, 5)  # one ahead
    assert reader_is_near_the_end(events, books, BOOK)
    books = publish(tmp_path, 6)  # two ahead
    assert not reader_is_near_the_end(events, books, BOOK)
    # re-read at every call: the reader moves on
    write_events(tmp_path, [(BOOK, 3, 1), (BOOK, 4, 2)])
    assert reader_is_near_the_end(events, books, BOOK)
    # a book never shown, with sections written
    assert not reader_is_near_the_end(tmp_path / "none.jsonl", books, BOOK)
    assert written_sections(tmp_path / "books", "no-such-rewrite") == 0
    assert reader_is_near_the_end(tmp_path / "none.jsonl", tmp_path / "books", "no-such-rewrite")


def next_arguments(tmp_path, *extra):
    parser = argparse.ArgumentParser()
    cli.add_parser(parser.add_subparsers())
    return parser.parse_args(
        ["rewrite", "next", "story", "--max-cost", "1", "--private-repo", str(tmp_path), *extra]
    )


def test_next_writes_one_section_per_call_and_none_when_the_buffer_is_full(tmp_path, monkeypatch):
    write_events(tmp_path, [(BOOK, 0, 1)])
    publish(tmp_path, 1)
    written = []

    def write_one(args):
        publish(tmp_path, len(written) + 2)
        written.append(args.max_cost)
        return len(written)

    meanings = []
    monkeypatch.setattr(cli, "_next_section", write_one)
    monkeypatch.setattr(cli, "_write_meanings", lambda args, chapters: meanings.append(chapters))
    for expected in (1, 2, 3):  # sections 1-3 after the reader on section 0: one per call
        args = next_arguments(tmp_path, "--until-ahead", "3")
        args.handler(args)
        assert written == [1.0] * expected
    args = next_arguments(tmp_path, "--until-ahead", "3")
    args.handler(args)
    assert len(written) == 3  # three are ahead: nothing more

    args = next_arguments(tmp_path)  # without the option: one section
    args.handler(args)
    assert len(written) == 4
    assert meanings == [[1], [2], [3], [4]]  # each published section's own, after its writer


def test_next_rejects_an_empty_buffer_size(tmp_path):
    with pytest.raises(SystemExit, match="at least 1"):
        next_arguments(tmp_path, "--until-ahead", "0").handler(
            next_arguments(tmp_path, "--until-ahead", "0")
        )


def test_next_makes_its_providers_call_in_batches_unless_told_to_call_directly(
    tmp_path, monkeypatch
):
    write_events(tmp_path, [(BOOK, 0, 1)])
    publish(tmp_path, 1)
    seen = []
    monkeypatch.setattr(
        roles, "make_provider", lambda name, model, **options: seen.append(options) or None
    )

    def make_a_provider(args):
        roles.provider_for(roles.RoleSettings(provider="fake"))
        return None

    monkeypatch.setattr(cli, "_next_section", make_a_provider)
    for extra in ((), ("--direct",)):
        args = next_arguments(tmp_path, *extra)
        args.handler(args)
    batch_options, direct_options = seen
    assert batch_options["direct_needed"]()  # one section ahead of the reader's page: near
    assert direct_options["direct_needed"] is None
    roles.provider_for(roles.RoleSettings(provider="fake"))
    assert seen[-1]["direct_needed"] is None  # outside the command: direct again


def test_the_steps_of_next_get_their_providers_from_provider_for(tmp_path, monkeypatch):
    """`breaks`, `run` and `meanings` make theirs through `Calls`, `ambiguity` calls
    `provider_for` itself: inside `calling_in_batches` both carry `direct_needed`."""
    seen = []
    monkeypatch.setattr(
        roles, "make_provider", lambda name, model, **options: seen.append(options) or None
    )
    with roles.calling_in_batches(lambda: False):
        calls = roles.Calls(roles.DEFAULT_ROLES, tmp_path, roles.Budget())
        calls._provider(roles.REWRITER)
        roles.provider_for(roles.AMBIGUITY_DEFAULT)
    assert [options["direct_needed"]() for options in seen] == [False, False]


def test_a_second_writer_of_the_same_run_is_refused_and_another_run_is_not(tmp_path):
    with only_writer_of(tmp_path / "reading"):
        with pytest.raises(SystemExit, match="another `rewrite next` is writing"):
            with only_writer_of(tmp_path / "reading"):
                pass
        with only_writer_of(tmp_path / "other"):
            pass
    with only_writer_of(tmp_path / "reading"):  # free again once the first has ended
        pass


def test_a_writer_waits_out_the_instant_the_lock_is_held_to_ask_about_it(tmp_path):
    run_dir = tmp_path / "reading"
    taken, asked = threading.Event(), threading.Event()

    def ask_slowly() -> None:  # as `a_writer_is_at_work` does, but holding the lock for a while
        with ahead._lock_path(run_dir).open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            taken.set()
            asked.wait(ahead.LOCK_TRY_SECONDS * 1.5)

    asking = threading.Thread(target=ask_slowly)
    asking.start()
    try:
        assert taken.wait(5)
        with only_writer_of(run_dir):  # tries again until the question is over
            assert a_writer_is_at_work(run_dir)
    finally:
        asked.set()
        asking.join(5)


def hold_lock_until_told(run_dir, ready, release):
    with only_writer_of(run_dir):
        ready.set()
        release.wait(30)


def test_a_writer_is_at_work_while_another_process_holds_the_run_lock(tmp_path):
    run_dir = tmp_path / "reading"
    assert not a_writer_is_at_work(run_dir)
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    holder = context.Process(target=hold_lock_until_told, args=(run_dir, ready, release))
    holder.start()
    try:
        assert ready.wait(30)
        assert a_writer_is_at_work(run_dir)
        assert not a_writer_is_at_work(tmp_path / "other")
    finally:
        release.set()
        holder.join(30)
    assert not a_writer_is_at_work(run_dir)  # the lock ended with the process
    with only_writer_of(run_dir):  # the question did not keep the lock
        pass
