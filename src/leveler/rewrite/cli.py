"""`leveler rewrite breaks|sections|plan|run|next|mend-quotes|pairs|quiz-filter|meanings`.
Registered from leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from leveler.preparation import parts

from .roles import DEFAULT_ROLES, role_argument, role_overrides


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


def _booking(args: argparse.Namespace, source_book: str, part: str):
    """Where the paid calls of this command are booked: the ledger of `source_book`, as `part`
    (preparation/parts.py)."""
    from leveler.preparation.ledger import Booking

    return Booking(library_settings(args).private_repo, source_book, part)


@contextmanager
def _noting_failure(
    args: argparse.Namespace, part: str, section: str | None = None, chapter: int | None = None
) -> Iterator[None]:
    """A failure of the block is noted in the book's outcomes (preparation/outcomes.py) as a
    failure of `part` for `section` (or source `chapter`), then raised on, so that the status
    shows it and not only the process's log. `args.book` is the source book."""
    from leveler.preparation.outcomes import note_failure

    try:
        yield
    except (Exception, SystemExit) as error:
        reason = str(error) or repr(error)
        private_repo = library_settings(args).private_repo
        note_failure(private_repo, args.book, part, reason, section=section, chapter=chapter)
        raise


def _rate_breaks(args: argparse.Namespace, chapter: int) -> None:
    """The step `breaks` of the writer for source `chapter`; a failure is noted."""
    with _noting_failure(args, parts.BREAKS, chapter=chapter):
        _run_step(args, "breaks", args.book, "--chapter", str(chapter), "--max-cost", "0.5")


def _source_slug(book_path: Path) -> str:
    """The source book of a rewritten book, or the book itself."""
    from leveler.books.rewritten import rewrite_source

    source = rewrite_source(book_path)
    return (source or book_path).parent.name


def _chosen_chapters(args: argparse.Namespace, library):
    """The book's path, all its chapters (`sections.Chapter`) and the chosen indices."""
    from .sections import book_chapters

    path = library.book_path(args.book)
    chapters = book_chapters(path)
    chosen = args.chapter if args.chapter else list(range(len(chapters)))
    for index in chosen:
        if not 0 <= index < len(chapters):
            raise SystemExit(f"{args.book} has chapters 0 to {len(chapters) - 1}")
    return path, chapters, chosen


def _plan_sections(
    path: Path, chapters, chosen: list[int], finished: dict[str, dict], sizes
) -> list:
    """The chosen chapters' sections: finished ones (records of an earlier or this run) kept,
    the rest planned scene by scene at the stored break ratings."""
    from .breaks import break_strengths
    from .sections import chapter_sections

    sections = []
    for index in chosen:
        chapter = chapters[index]
        done = sorted(
            (record for record in finished.values() if record["chapter"] == index),
            key=lambda record: record["number"],
        )
        strengths = break_strengths(path.parent, index, chapter.paragraphs)
        sections += chapter_sections(
            index,
            chapter.title,
            chapter.paragraphs,
            strengths,
            [tuple(r["source"]) for r in done],
            sizes,
            chapter.scene_starts,
            chapter.breaks,
        )
    return sections


# --- breaks ------------------------------------------------------------------


def _breaks(args: argparse.Namespace) -> None:
    from leveler.books.glossary.calls import Budget as SpendCeiling

    from .breaks import DEFAULT_SEGMENTER, SEGMENTER, has_ratings, rate_breaks, save_ratings
    from .library import Library
    from .roles import Calls, roles_with

    library = Library(library_settings(args))
    path, chapters, chosen = _chosen_chapters(args, library)
    directory = path.parent / "breaks"
    directory.mkdir(parents=True, exist_ok=True)
    roles = roles_with(role_overrides(args.role), {SEGMENTER: DEFAULT_SEGMENTER})
    calls = Calls(
        roles,
        directory,
        SpendCeiling(args.max_cost),
        booking=_booking(args, args.book, parts.BREAKS),
    )
    for index in chosen:
        title, paragraphs = chapters[index].title, chapters[index].paragraphs
        if has_ratings(path.parent, index, paragraphs) and not args.again:
            print(f"[{index}] {title}: already rated")
            continue
        ratings = rate_breaks(calls, paragraphs, f"{args.book}/{index}/breaks")
        saved = save_ratings(path.parent, index, paragraphs, roles[SEGMENTER].model, ratings)
        counts = [sum(r["strength"] == s for r in ratings.values()) for s in range(4)]
        print(
            f"[{index}] {title}: {len(ratings)} of {len(paragraphs) - 1} breaks rated, "
            f"strengths 0-3: {counts} -> {saved}"
        )
    print(f"spent ${calls.budget.spent:.3f}{calls.reuse_note()}")


# --- sections ----------------------------------------------------------------


def _section_sizes(args: argparse.Namespace):
    """--section-sizes TARGET,LOW,HIGH (eojeol), e.g. 430,300,600 for a book's first sections
    while its difficulty is still unknown; the default otherwise."""
    from .sections import SectionSizes

    if not args.section_sizes:
        return SectionSizes()
    try:
        target, low, high = (int(value) for value in args.section_sizes.split(","))
    except ValueError:
        raise SystemExit("--section-sizes: expected TARGET,LOW,HIGH, e.g. 430,300,600") from None
    return SectionSizes(target, low, high, SectionSizes().weight)


def _sections(args: argparse.Namespace) -> None:
    from .difficulty import Budget
    from .library import Library
    from .run import SECTIONS_FILE, read_records

    library = Library(library_settings(args))
    path, chapters, chosen = _chosen_chapters(args, library)
    finished = read_records(args.continue_from / SECTIONS_FILE) if args.continue_from else {}
    sections = _plan_sections(path, chapters, chosen, finished, _section_sizes(args))
    scorer = library.scorer(path)
    budget = Budget()
    print(
        f"target: {budget.target.low:g}-{budget.target.high:g} expected taps per 100 eojeol; "
        + ", ".join(f"at most {c.taps:g} in any {c.eojeol} eojeol" for c in budget.target.caps)
        + " (an expected tap is an expected gloss opening: a lookup or a check)"
    )
    # the source as it is, read from the start of the chosen chapters
    for index, section in enumerate(sections):
        if section.number == 1:
            total = sum(s.eojeol for s in sections if s.chapter == section.chapter)
            print(
                f"\n[{section.chapter}] {section.chapter_title}: {total} eojeol, "
                f"{section.count} sections"
            )
        section_scorer = scorer.for_chapter(section.chapter)
        before = section_scorer.units_before([earlier.paragraphs for earlier in sections[:index]])
        difficulty = section_scorer.difficulty(section.paragraphs, before)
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


# --- plan --------------------------------------------------------------------


def _plan_settings(args: argparse.Namespace):
    from .plan import PlanSettings

    settings = PlanSettings(most_new_words=args.most_new_words)
    for name in (
        "most_recurring_first",
        "free_tap",
        "keep_scale_eojeol",
        "keep_words",
        "kept_must_recur",
        "book_word_rate",
    ):
        if getattr(args, name) is not None:
            settings = replace(settings, **{name: getattr(args, name)})
    return settings


def _plan_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--most-new-words", type=int, help="Words introduced per section at most")
    p.add_argument(
        "--most-recurring-first",
        action=argparse.BooleanOptionalAction,
        help="Introduce the words that recur most first, whatever they cost "
        "(default), or with --no-most-recurring-first the most recurrence per expected tap",
    )
    p.add_argument(
        "--free-tap",
        type=float,
        help="Tap chance below which a word is left alone (default 0.3)",
    )
    p.add_argument(
        "--keep-scale-eojeol",
        type=float,
        help="How far ahead in the book an appearance still counts towards keeping a word: "
        "it counts exp(-distance / this) (default 3000)",
    )
    p.add_argument(
        "--keep-words",
        action=argparse.BooleanOptionalAction,
        help="With --no-keep-words no word is kept or introduced: every word the reader "
        "probably does not know is to be replaced",
    )
    p.add_argument(
        "--kept-must-recur",
        action=argparse.BooleanOptionalAction,
        help="Keep a word introduced earlier only in sections where it still recurs enough "
        "to be introduced (default); with --no-kept-must-recur it is kept for good",
    )
    p.add_argument(
        "--book-word-rate",
        type=float,
        help="A hard word the whole book uses at least this often, in uses per 10,000 "
        "eojeol, stays wherever the source uses it (default 10)",
    )


def _plan(args: argparse.Namespace) -> None:
    from .library import Library
    from .plan import BookWords, plan_report, plan_sections

    library = Library(library_settings(args))
    path, chapters, chosen = _chosen_chapters(args, library)
    sections = _plan_sections(path, chapters, chosen, {}, _section_sizes(args))
    scorer = library.scorer(path)
    settings = _plan_settings(args)
    plans = plan_sections(
        scorer,
        BookWords(scorer, chapters),
        sections,
        {},
        settings=settings,
    )
    print(plan_report(plans, args.shown))


# --- pairs -------------------------------------------------------------------


def _pairs(args: argparse.Namespace) -> None:
    from .pairs import add_pairs, paragraph_pairs
    from .run import SECTIONS_FILE, read_records

    comparisons = []
    for first, second, count in args.compare:
        labelled = []
        for item in (first, second):
            label, _, directory = item.partition("=")
            records = read_records(Path(directory) / SECTIONS_FILE)
            if not label or not records:
                raise SystemExit(f"--compare {item!r}: expected LABEL=RUN_DIR with sections")
            labelled.append((label, records))
        (label_a, records_a), (label_b, records_b) = labelled
        comparisons.append((paragraph_pairs(records_a, records_b, (label_a, label_b)), int(count)))
    path = args.private_repo / "reader" / "comparisons" / "pairs.jsonl"
    added = add_pairs(path, comparisons, args.seed)
    available = ", ".join(str(len(pairs)) for pairs, _ in comparisons)
    print(f"{added} pairs added to {path} (usable per comparison: {available})")


# --- run ---------------------------------------------------------------------


def _recipe(args: argparse.Namespace) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """The retelling's passes, the parts of the reader's level and the changes to the
    instructions, as asked for or the defaults, checked."""
    from .level import DEFAULT_PARTS, READER_PARTS
    from .prompts import BRIEF_PARTS
    from .retelling import DEFAULT_PASSES, check_pass

    passes = tuple(args.passes.split(",")) if args.passes else DEFAULT_PASSES
    reader_parts = tuple(args.reader.split(",")) if args.reader else DEFAULT_PARTS
    try:
        for name in passes:
            check_pass(name)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    unknown = [part for part in reader_parts if part not in READER_PARTS]
    if unknown:
        raise SystemExit(f"unknown --reader parts {unknown}; parts: {', '.join(READER_PARTS)}")
    brief = tuple(args.brief.split(",")) if args.brief else ()
    unknown = [part for part in brief if part not in BRIEF_PARTS]
    if unknown:
        raise SystemExit(f"unknown --brief parts {unknown}; parts: {', '.join(BRIEF_PARTS)}")
    return passes, reader_parts, brief


def _run(args: argparse.Namespace) -> None:
    from leveler.books.glossary.calls import Budget as SpendCeiling
    from leveler.books.glossary.calls import CostCeilingReached

    from .difficulty import ABOVE_LEVEL, AT_LEVEL, BELOW_LEVEL, FAR_ABOVE_LEVEL, Budget
    from .library import Library
    from .plan import BookWords, plan_sections
    from .planned import SECTION_COST_LIMIT, PlanArm
    from .prepared import PREPARED_DIR
    from .roles import Calls, roles_with
    from .run import (
        SECTIONS_FILE,
        continue_run,
        read_records,
        rewrite_sections,
        run_config,
        start_run,
        write_book,
    )

    library = Library(library_settings(args))
    path, chapters, chosen = _chosen_chapters(args, library)
    sizes = _section_sizes(args)
    roles = roles_with(role_overrides(args.role))
    budget = Budget()
    scorer = library.scorer(path)
    run_dir = args.run_dir or (
        library.settings.private_repo
        / "rewrites"
        / args.book
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    plan_settings = _plan_settings(args)
    passes, reader_parts, brief = _recipe(args)
    cost_limit = SECTION_COST_LIMIT if args.section_cost is None else args.section_cost
    config = run_config(
        args.book,
        chosen,
        sizes,
        budget,
        roles,
        library.learner_fingerprint(),
        plan_settings,
        {
            "passes": passes,
            "reader": reader_parts,
            "brief": brief,
            "section_cost_limit": cost_limit,
        },
    )
    start_run(run_dir, config, args.settings_may_change)
    print(f"run directory: {run_dir}", file=sys.stderr)
    if args.continue_from:
        copied = continue_run(run_dir, args.continue_from)
        print(f"  continued {copied} finished sections from {args.continue_from}", file=sys.stderr)
    finished = read_records(run_dir / SECTIONS_FILE)
    sections = _plan_sections(path, chapters, chosen, finished, sizes)
    part = parts.RETELLING if args.publish else parts.EXPERIMENT  # only the reading run publishes
    calls = Calls(
        roles, run_dir, SpendCeiling(args.max_cost), booking=_booking(args, args.book, part)
    )
    # planned against what the rewriter aims at, as its drafts are checked
    plans = plan_sections(
        scorer,
        BookWords(scorer, chapters),
        sections,
        {section_id: record["paragraphs"] for section_id, record in finished.items()},
        budget.for_rewriter(),
        plan_settings,
    )
    reader = library.reader_level(path, reader_parts)
    plan_arms = {
        plan.section.id: PlanArm(plan, reader, passes, brief, cost_limit) for plan in plans
    }

    prepared_dir = run_dir / PREPARED_DIR if args.use_prepared else None

    def publish(records: list[dict]) -> None:
        # Only the run the reader's book comes from may write it: an experiment's run that
        # published would replace the book being read.
        if args.publish:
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
            plan_arms,
            args.limit,
            publish,
            prepared_dir=prepared_dir,
        )
    except CostCeilingReached as error:
        raise SystemExit(f"stopped: {error}") from None
    levels = Counter(record["level"] for record in records)
    counts = ", ".join(
        f"{levels[level]} {level}"
        for level in (BELOW_LEVEL, AT_LEVEL, ABOVE_LEVEL, FAR_ABOVE_LEVEL)
        if levels[level]
    )
    print(
        f"{len(records)}/{len(sections)} sections done: {counts}; "
        f"spent ${calls.budget.spent:.2f} in this invocation{calls.reuse_note()}"
    )


def _next(args: argparse.Namespace) -> None:
    """Retell one section of the book's reading run and exit: with `--until-ahead N` only when
    fewer than N written sections follow the reader. One section per process, so that every
    section is written by the code on disk when it starts. Every model call is made in a batch
    (half price) unless the reader is near the end of the written sections
    (`ahead.DIRECT_WITHIN_SECTIONS`) or `--direct`.

    Two locks (ahead.py): one process at a time writes a book's reading run (`only_writer_of`),
    from the retelling to the published section; the lock is released as soon as the section is
    published, and the process goes on to write its meanings (ambiguity answers, word and grammar
    meanings) under the meanings lock, which it takes before releasing the first, so that the
    next writer, started meanwhile, finds the meanings of the section taken care of.

    Made to be stopped at any moment and started again: a network or server outage is waited
    out (`calls.waiting_out_outages`), and a process started after one that was stopped reuses
    every reply that one was given and collects the batches it left (`paid.reusing_paid_work`),
    so it goes on from where the other stopped and pays for nothing twice."""
    from contextlib import ExitStack

    from leveler.books.glossary.calls import waiting_out_outages
    from leveler.books.rewritten import rewritten_slug

    from .ahead import (
        READING_RUN,
        last_shown_chapter,
        meanings_lock,
        note_nothing_to_write,
        only_writer_of,
        reader_is_near_the_end,
        sections_ahead_of_reader,
        written_sections,
    )
    from .library import Library
    from .paid import reusing_paid_work
    from .roles import calling_in_batches

    if args.until_ahead is not None and args.until_ahead < 1:
        raise SystemExit("--until-ahead must be at least 1")
    library = Library(library_settings(args))
    events_path = library.settings.private_repo / "reader" / "events.jsonl"
    book = rewritten_slug(args.book)
    books_dir = library.reader.books_dir

    def write_section() -> int | None:
        if args.until_ahead is not None:
            shown = last_shown_chapter(events_path, book)
            if sections_ahead_of_reader(shown, written_sections(books_dir, book)) >= (
                args.until_ahead
            ):
                return None
        return _next_section(args)

    def write_and_finish() -> None:
        with ExitStack() as meanings:
            with only_writer_of(run_dir):
                published = write_section()
                if published is None:  # said before the lock is free, for the server's check
                    note_nothing_to_write(run_dir, written_sections(books_dir, book))
                holds_meanings = published is not None and meanings.enter_context(
                    meanings_lock(run_dir)
                )
            # the writer lock is free: the next writer may start while the meanings are written
            if published is None:
                return
            if not holds_meanings:
                print(
                    f"another process is writing meanings: those of section {published} are "
                    "left to the next writer",
                    file=sys.stderr,
                )
                return
            _write_meanings(args, [published])

    run_dir = library.settings.private_repo / "rewrites" / args.book / READING_RUN
    with waiting_out_outages(), reusing_paid_work():
        if args.direct:
            write_and_finish()
        else:
            with calling_in_batches(lambda: reader_is_near_the_end(events_path, books_dir, book)):
                write_and_finish()


def _run_step(args: argparse.Namespace, *arguments: str) -> None:
    """One `rewrite` command with the inputs of `args`, run as its own command would run."""
    inputs = [
        *("--lexicon", str(args.lexicon), "--observations", str(args.observations)),
        *("--facts", str(args.facts), "--private-repo", str(args.private_repo)),
    ]
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    parsed = parser.parse_args(["rewrite", *arguments, *inputs])
    parsed.handler(parsed)


def _section_after(
    path: Path,
    chapters,
    finished: dict[str, dict],
    section,
    sizes,
    rate_breaks: Callable[[int], None],
):
    """The section `rewrite next` will write once `section` is finished, None at the end of the
    book. The chapter's remaining sections are planned anew around the finished ones, so they
    are planned here with `section` among them, as the next writer will; the first section of a
    next chapter needs that chapter's breaks rated first (`rate_breaks(chapter)`, a step that
    does nothing for a chapter already rated, so running it now or later is the same)."""
    from .ahead import chapter_to_write

    after = {
        **finished,
        section.id: {
            "chapter": section.chapter,
            "number": section.number,
            "source": list(section.paragraphs),
        },
    }
    chapter = chapter_to_write(
        {record["chapter"] for record in after.values()},
        len(chapters),
        lambda index: [s.id for s in _plan_sections(path, chapters, [index], after, sizes)],
        set(after),
    )
    if chapter is None:
        return None
    if chapter != section.chapter:
        rate_breaks(chapter)
    return next(
        s for s in _plan_sections(path, chapters, [chapter], after, sizes) if s.id not in after
    )


def _prepare_after(
    args: argparse.Namespace,
    library,
    run_dir: Path,
    path: Path,
    chapters,
    finished: dict[str, dict],
    section,
    sizes,
) -> None:
    """Prepare and store the section after `section` (prepared.py), with calls and a spending
    ceiling (`--max-cost`) of their own. A failure is written to stderr with the section id and
    leaves no file: the writer of that section then prepares it itself."""
    from leveler.books.glossary.calls import Budget as SpendCeiling

    from .loop import Context, prepare_section
    from .prepared import (
        PREPARED_DIR,
        current_fingerprint,
        load_preparation,
        store_preparation,
    )
    from .roles import Calls, roles_with

    following = None
    try:
        following = _section_after(
            path,
            chapters,
            finished,
            section,
            sizes,
            lambda index: _rate_breaks(args, index),
        )
        if following is None:
            return
        names = library.names(path)(following.chapter)
        context = Context(path.parent.name, names)
        roles = roles_with({})
        current = current_fingerprint(names)
        directory = run_dir / PREPARED_DIR
        if load_preparation(directory, following, current) is not None:
            return
        run_dir.mkdir(parents=True, exist_ok=True)
        calls = Calls(
            roles,
            run_dir,
            SpendCeiling(args.max_cost),
            booking=_booking(args, args.book, parts.QUESTIONS),
        )
        preparation = prepare_section(calls, following, context)
        store_preparation(directory, following, current, preparation)
        print(
            f"prepared {following.id}: ${preparation.cost_usd:.3f}{calls.reuse_note()}",
            file=sys.stderr,
        )
    except (Exception, SystemExit) as error:
        name = f"the section after {section.id}" if following is None else following.id
        print(f"preparing {name} failed: {error!r}", file=sys.stderr)
        if following is not None:  # a failure before it was known is the breaks' (noted)
            from leveler.preparation.outcomes import note_failure

            private_repo = library_settings(args).private_repo
            reason = str(error) or repr(error)
            note_failure(private_repo, args.book, parts.QUESTIONS, reason, section=following.id)


def _next_section(args: argparse.Namespace) -> int | None:
    """Retell the next section of the book's reading run and publish it: the steps `breaks` and
    `run`, each as its own command would run it. Beside them two threads work, both joined before
    this returns: one prepares the section after this one (`_prepare_after`), one writes the
    meanings still missing of earlier published sections when no other process is writing meanings
    (`_catch_up_meanings`). Returns the published section's number in the rewritten book (its
    chapter index, from 0), None when every section was already written."""
    from leveler.books.rewritten import REWRITE_FILE, rewritten_slug

    from .ahead import READING_RUN
    from .library import Library
    from .run import SECTIONS_FILE, read_records
    from .together import Pending

    library = Library(library_settings(args))
    path, chapters, _ = _chosen_chapters(args, library)
    run_dir = library.settings.private_repo / "rewrites" / args.book / READING_RUN
    continue_from = []
    finished = read_records(run_dir / SECTIONS_FILE)
    published = library.reader.books_dir / rewritten_slug(args.book) / REWRITE_FILE
    if not finished and published.is_file():
        # The book was published from another run so far: the reading run starts from it.
        earlier = Path(json.loads(published.read_text(encoding="utf-8"))["run"])
        finished = read_records(earlier / SECTIONS_FILE)
        continue_from = ["--continue-from", str(earlier)]
    sizes = _section_sizes(args)
    catching_up = Pending(lambda: _catch_up_meanings(args, library, run_dir))
    try:
        return _write_next_section(
            args, library, run_dir, path, chapters, finished, sizes, continue_from
        )
    finally:
        catching_up.wait()


def _write_next_section(args, library, run_dir, path, chapters, finished, sizes, continue_from):
    """The steps of `_next_section` while its catch-up thread works."""
    from .ahead import chapter_to_write
    from .run import SECTIONS_FILE, read_records
    from .together import Pending

    finished_chapters = {record["chapter"] for record in finished.values()}
    chapter = chapter_to_write(
        finished_chapters,
        len(chapters),
        lambda index: [s.id for s in _plan_sections(path, chapters, [index], finished, sizes)],
        set(finished),
    )
    if chapter is None:
        print(f"{args.book}: every section is written")
        return None

    _rate_breaks(args, chapter)
    section = next(
        s
        for s in _plan_sections(path, chapters, [chapter], finished, sizes)
        if s.id not in finished
    )
    preparing = Pending(
        lambda: _prepare_after(args, library, run_dir, path, chapters, finished, section, sizes)
    )
    try:
        # Every chapter read so far is part of the run: the book is published from the run's
        # sections, and the section before the new one is the rewriter's context.
        chapters_so_far = [
            argument
            for index in sorted(finished_chapters | {chapter})
            for argument in ("--chapter", str(index))
        ]
        with _noting_failure(args, parts.RETELLING, section=section.id):
            _run_step(
                args,
                *("run", args.book, *chapters_so_far, "--limit", "1"),
                *("--run-dir", str(run_dir), "--settings-may-change", "--publish"),
                "--use-prepared",
                *("--max-cost", str(args.max_cost)),
                *continue_from,
            )
            written = len(read_records(run_dir / SECTIONS_FILE))
            if written == len(finished):
                raise SystemExit("no section was finished")
    finally:
        preparing.wait()  # no preparation is half-made when the next writer starts
    return written - 1


# The most chapters a catch-up writes meanings for in one process: its cost is bounded by this
# and the steps' ceilings; a longer backlog is worked off by the next writers.
CATCH_UP_CHAPTERS = 3


def _write_meanings(args: argparse.Namespace, chapters: list[int]) -> None:
    """The ambiguity answers and the word and grammar meanings of published sections
    `chapters` (their chapter indices in the rewritten book), each step as its own command
    would run it. Asking the ambiguity pass again about a section it answered asks nothing
    (it asks only the batches without a record), so this is safe to repeat. Under the meanings
    lock (`ahead.meanings_lock`).

    A section is never kept from its reader for good: when its record cannot be had from the
    model (`_failed_for_good`), it is made without one (`_record_without_model`); when the
    ambiguity answers cannot be had, the records are made without them. Both are noted."""
    from contextlib import ExitStack

    from leveler.books.glossary.rewrite_view import source_run_id
    from leveler.books.rewritten import REWRITE_FILE, rewritten_slug

    from .library import Library

    slug = rewritten_slug(args.book)
    book_path = Library(library_settings(args)).book_path(slug)
    published = json.loads((book_path.parent / REWRITE_FILE).read_text(encoding="utf-8"))
    ids = [section["id"] for section in published["sections"]]
    # names or words in the new sections, before their meanings are written for the words (a
    # source book without a glossary run has no terms to ask about)
    if source_run_id(book_path) is not None:
        try:
            with ExitStack() as noting:
                for chapter in chapters:  # a failure of the one step is noted for each section
                    noting.enter_context(
                        _noting_failure(args, parts.AMBIGUITY, section=ids[chapter])
                    )
                _run_step(
                    args,
                    *("ambiguity", slug, *(a for c in chapters for a in ("--chapter", str(c)))),
                    *("--max-cost", "0.1"),
                )
        except Exception as error:
            if not _failed_for_good(error):
                raise
            print(
                f"the ambiguity answers of sections {chapters} cannot be had ({error}); their "
                "records are made without them",
                file=sys.stderr,
            )
    for chapter in chapters:
        try:
            with _noting_failure(args, parts.RECORD, section=ids[chapter]):
                _run_step(
                    args,
                    *("meanings", slug, "--chapter", str(chapter), "--max-cost", "0.5"),
                )
        except Exception as error:
            if not _failed_for_good(error):
                raise
            _record_without_model(args, chapter, ids[chapter], f"{type(error).__name__}: {error}")


def _failed_for_good(error: BaseException) -> bool:
    """Whether a paid step cannot succeed by being run again as it is: its cost limit was
    reached, the provider refused the request for good, or the reply stopped at its output
    limit. A network error or an outage is not (it is tried again by a later run)."""
    from leveler.books.glossary.calls import CallFailed, CostCeilingReached

    from .roles import ReplyCutOff

    if isinstance(error, CostCeilingReached | ReplyCutOff):
        return True
    return isinstance(error, CallFailed) and not error.retryable


def _record_without_model(
    args: argparse.Namespace, chapter: int, section_id: str, reason: str
) -> None:
    """Store the record of published section `chapter` made without a model
    (`meanings.record_without_model`), so the section is ready, and note why."""
    from leveler.books.rewritten import rewritten_slug
    from leveler.books.word_record import save_record
    from leveler.preparation.outcomes import MADE_WITHOUT_MODEL, note_outcome

    from .library import Library
    from .meanings import record_without_model

    library = Library(library_settings(args))
    slug = rewritten_slug(args.book)
    path = library.book_path(slug)
    save_record(path, chapter, record_without_model(library.reader, slug, chapter))
    private_repo = library_settings(args).private_repo
    note_outcome(
        private_repo, args.book, parts.RECORD, MADE_WITHOUT_MODEL, reason, section=section_id
    )
    print(f"section {section_id}: record made without a model ({reason})", file=sys.stderr)


def _catch_up_meanings(args: argparse.Namespace, library, run_dir: Path) -> None:
    """Write the records of published sections whose present text has none (the process that
    should have written them failed or was stopped, or a mend changed their text and could not
    write them), when no other process is writing meanings: the meanings lock is taken for the
    work, or the work is left to its holder. The sections are taken in reading order from the
    first that is not ready, by the test the reader uses (`states.sections_lacking_record`); at
    most `CATCH_UP_CHAPTERS` of them by paid calls in one run. A stale record beyond those (of a
    text that is no longer the section's) is made without a model at once and said so: many
    stale at once is a code change, not something to pay through. An error is written to stderr
    and does not stop the section being retold."""
    from leveler.books.blocks import reader_chapters
    from leveler.books.rewritten import REWRITE_FILE, rewritten_slug
    from leveler.books.word_record import record_file
    from leveler.preparation.states import sections_lacking_record

    from .ahead import meanings_lock

    try:
        with meanings_lock(run_dir) as held:
            if not held:
                return
            book_dir = library.reader.books_dir / rewritten_slug(args.book)
            info = book_dir / REWRITE_FILE
            if not info.is_file():
                return
            ids = [s["id"] for s in json.loads(info.read_text(encoding="utf-8"))["sections"]]
            path = book_dir / "book.md"
            lacking = sections_lacking_record(path, reader_chapters(path))
            if not lacking:
                return
            paid = lacking[:CATCH_UP_CHAPTERS]
            stale = [c for c in lacking[CATCH_UP_CHAPTERS:] if record_file(path, c).is_file()]
            if stale:
                print(
                    f"{len(stale) + len(paid)} or more sections have no record of their present "
                    f"text; sections {stale} get records made without a model",
                    file=sys.stderr,
                )
            for chapter in stale:
                reason = (
                    f"more than {CATCH_UP_CHAPTERS} records were stale at once; at most "
                    f"{CATCH_UP_CHAPTERS} are made again by paid calls in one run"
                )
                _record_without_model(args, chapter, ids[chapter], reason)
            print(f"writing the missing meanings of sections {paid}", file=sys.stderr)
            _write_meanings(args, paid)
    except (Exception, SystemExit) as error:
        print(f"catching up the meanings failed: {error!r}", file=sys.stderr)


def _write_mended_meanings(args: argparse.Namespace, run_dir: Path, chapters: list[int]) -> None:
    """The word and grammar meanings of mended sections `chapters` (indices in the rewritten
    book), written again under the meanings lock: a chapter's meanings are stored under the hash
    of its text (`blocks.section_version`), so those of the old text are no longer shown.
    The ambiguity step `_write_meanings` runs first asks nothing: its batches are keyed by section
    id and number, and a mended section has its records. The ambiguity decisions of a sentence
    whose marks changed (keyed by the sentence's text) are therefore not redone."""
    from .ahead import meanings_lock

    command = f"leveler rewrite meanings {args.book}-rewrite --chapter N"
    with meanings_lock(run_dir) as held:
        if not held:
            print(
                f"another process is writing meanings; for chapters {chapters} run: {command} "
                "--max-cost 0.5",
                file=sys.stderr,
            )
            return
        _write_meanings(args, chapters)
    print(
        "ambiguity decisions of sentences whose quotation marks changed were not asked again "
        "(its batches are keyed by section id and number, which a mend keeps)"
    )


def _mend_quotes(args: argparse.Namespace) -> None:
    """Put quotation marks back into written, published sections the reader has not been shown
    (mend.py), republish the book and write the meanings of the mended sections again. The
    writer lock is held throughout (not with `--list`, which changes nothing)."""
    from contextlib import nullcontext

    from leveler.books.glossary.calls import Budget as SpendCeiling
    from leveler.books.rewritten import REWRITE_FILE, rewritten_slug

    from .ahead import READING_RUN, greatest_shown_chapter, only_writer_of
    from .library import Library
    from .mend import MEND_DIRECTORY, MendOutcome, candidate_ids, mend_sections
    from .roles import Calls, roles_with
    from .run import SECTIONS_FILE, read_records, write_book

    library = Library(library_settings(args))
    book = rewritten_slug(args.book)
    books_dir = library.reader.books_dir
    run_dir = library.settings.private_repo / "rewrites" / args.book / READING_RUN
    info = books_dir / book / REWRITE_FILE
    if not info.is_file():
        raise SystemExit(f"{args.book} has no published rewritten book")
    published_ids = [s["id"] for s in json.loads(info.read_text(encoding="utf-8"))["sections"]]
    shown = greatest_shown_chapter(library.settings.private_repo / "reader" / "events.jsonl", book)
    records = read_records(run_dir / SECTIONS_FILE)
    missing = [section_id for section_id in published_ids if section_id not in records]
    if missing:
        raise SystemExit(f"{run_dir} has no records of the published sections {missing}")
    candidates = candidate_ids(published_ids, shown)
    print(
        f"{len(published_ids)} published sections; the reader has been shown up to chapter "
        f"{shown} and may hold the one after; {len(candidates)} sections may change"
    )
    calls = Calls(
        roles_with(role_overrides(args.role)),
        run_dir / MEND_DIRECTORY,
        SpendCeiling(args.max_cost),
        booking=_booking(args, args.book, parts.RETELLING),
    )
    outcome = MendOutcome()
    with nullcontext() if args.list else only_writer_of(run_dir):
        try:
            mend_sections(calls, run_dir, candidates, args.list, outcome)
        finally:
            if outcome.mended:  # every record appended is published, whatever stopped the work
                records = read_records(run_dir / SECTIONS_FILE)
                published = write_book(
                    books_dir, args.book, run_dir, [records[i] for i in published_ids]
                )
                print(f"rewritten book: {published} ({len(published_ids)} sections)")
                _write_mended_meanings(
                    args, run_dir, [published_ids.index(i) for i in outcome.mended]
                )
    print(
        f"mended {len(outcome.mended)} sections, rejected {len(outcome.rejected)}, "
        f"not comparable {len(outcome.uncomparable)}; "
        + ", ".join(f"{i} still lists {n}" for i, n in outcome.still_lost.items())
        + f"; spent ${calls.budget.spent:.4f} on the mend calls"
    )
    if outcome.rejected or outcome.stopped:
        raise SystemExit(1)


def _ambiguity(args: argparse.Namespace) -> None:
    """The ambiguity pass over a rewritten book's sections (`rewrite_ambiguity.py`). Its model
    is the `ambiguity` role (default: Haiku 5.5, thinking, high effort); `--role` changes it."""
    from leveler.app.reader import revision
    from leveler.books.glossary.ambiguity_prompt import AMBIGUITY_SCHEMA
    from leveler.books.glossary.rewrite_ambiguity import (
        RewriteAmbiguityRequest,
        run_rewrite_ambiguity_pass,
    )
    from leveler.books.glossary.rewrite_view import source_run_id
    from leveler.books.rewritten import REWRITE_FILE, rewrite_source

    from .library import Library
    from .roles import AMBIGUITY, AMBIGUITY_DEFAULT, call_params, provider_for, roles_with

    library = Library(library_settings(args))
    path = library.book_path(args.book)
    source, run_id = rewrite_source(path), source_run_id(path)
    if source is None or run_id is None:
        raise SystemExit(f"{args.book} is not a rewritten book whose source has a glossary run")
    roles = roles_with(role_overrides(args.role), {AMBIGUITY: AMBIGUITY_DEFAULT})
    settings = roles[AMBIGUITY]
    provider = provider_for(settings)
    sections = None
    if args.chapter:
        published = json.loads((path.parent / REWRITE_FILE).read_text(encoding="utf-8"))
        sections = frozenset(published["sections"][index]["id"] for index in args.chapter)
    request = RewriteAmbiguityRequest(
        path,
        settings.model,
        asdict(settings),
        params=call_params(settings, AMBIGUITY_SCHEMA),
        max_cost=args.max_cost,
        sections=sections,
        booking=_booking(args, source.parent.name, parts.AMBIGUITY),
    )
    resolver = library.reader.resolver(revision(library.settings.lexicon))
    outcome = run_rewrite_ambiguity_pass(request, resolver, provider)
    print(
        f"ambiguity pass of {args.book}: {outcome.batches_done} batches recorded, "
        f"{len(outcome.failed_batches)} failed, ${outcome.spent:.4f}"
    )
    if outcome.stopped:
        raise SystemExit(f"stopped: {outcome.stopped}")


def _quiz_filter(args: argparse.Namespace) -> None:
    """Rerun only the closed-book quiz filter on a run's written questions, without and with
    the names masked, to see how much of its pass rate came from memory of the novel."""
    from leveler.books.glossary.calls import Budget as SpendCeiling

    from .masking import capitalised_names
    from .questions import Question, answer, closed_book_answers
    from .roles import QUIZ_FILTER, Calls, roles_with
    from .run import SECTIONS_FILE, read_records

    records = read_records(args.run_dir / SECTIONS_FILE)
    if not records:
        raise SystemExit(f"{args.run_dir} has no finished sections")
    out = args.run_dir / "quiz-filter-recheck"
    out.mkdir(exist_ok=True)
    calls = Calls(
        roles_with(role_overrides(args.role)),
        out,
        SpendCeiling(args.max_cost),
        booking=_booking(args, args.run_dir.parent.name, parts.EXPERIMENT),
    )
    for record in records.values():
        if args.section and record["id"] not in args.section:
            continue
        questions = [Question.from_json(q) for q in record["quiz_written"]]
        recorded = sum(q["closed_book"] == q["answer"] for q in record["quiz_written"])
        names = record.get("quiz_names") or capitalised_names(questions)
        plain = answer(calls, QUIZ_FILTER, record["id"], questions, None)
        masked, masks = closed_book_answers(calls, record["id"], questions, names)

        keys = [q.answer for q in questions]
        unmasked_right = sum(a == k for a, k in zip(plain, keys, strict=True))
        masked_right = sum(a == k for a, k in zip(masked, keys, strict=True))
        count = len(questions)
        print(
            f"{record['id']}: closed book answered {recorded}/{count} right in the run, "
            f"{unmasked_right}/{count} now without masking, {masked_right}/{count} with masking "
            f"(chance: {count / 5:.0f})"
        )
        print(f"  masked: {', '.join(f'{name} -> {mask}' for name, mask in masks.items())}")
    print(f"spent ${calls.budget.spent:.3f}; calls logged in {out}")


def _meanings(args: argparse.Namespace) -> None:
    """Write the per-word record of each named chapter's text (`books/word_record.py`) from the
    code's analysis and the model's answers. A text that has its record is left alone, and
    nothing is asked, unless `--remake`: then the named calls are made again and what the new
    record says differently is printed."""
    from leveler.app.reader import revision
    from leveler.books.glossary.calls import Budget as SpendCeiling
    from leveler.books.word_record import (
        RECORDS_DIR,
        Languages,
        changes,
        load_record,
        save_record,
        stored_record,
    )

    from .library import Library
    from .meanings import (
        DEFAULT_GLOSSER,
        DEFAULT_LANGUAGES,
        GLOSSER,
        GRAMMAR,
        WORDS,
        write_section_record,
    )
    from .roles import Calls, roles_with

    library = Library(library_settings(args))
    reader = library.reader
    path = library.book_path(args.book)
    roles = roles_with(role_overrides(args.role), {GLOSSER: DEFAULT_GLOSSER})
    languages = Languages(
        args.book_language or DEFAULT_LANGUAGES.book,
        args.reading_language or DEFAULT_LANGUAGES.reading,
        args.explaining_language or DEFAULT_LANGUAGES.explaining,
    )
    calls_dir = path.parent / RECORDS_DIR / "calls"
    calls_dir.mkdir(parents=True, exist_ok=True)
    calls = Calls(
        roles,
        calls_dir,
        SpendCeiling(args.max_cost),
        booking=_booking(args, _source_slug(path), parts.RECORD),
    )
    lexicon_revision = revision(reader.settings.lexicon)
    kinds = args.kind or [WORDS, GRAMMAR]
    for index in args.chapter:
        analysed = reader.rendered_chapter(args.book, index, from_record=False)
        if analysed is None:
            raise SystemExit(f"{args.book} has no chapter {index}")
        version = analysed["version"]
        stored = stored_record(path, index)
        kept = stored if stored is not None and stored.text_version == version else None
        if kept is not None and not args.remake:
            print(f"chapter {index}: its text has its record (written once; --remake to redo)")
            continue
        if kept is None and load_record(path, index, version) is not None:
            raise SystemExit(f"chapter {index}: this text's record was replaced by a later text's")
        units = analysed["units"]
        if kept is not None and kinds == [GRAMMAR]:
            units = reader.units_of_record(kept, lexicon_revision)
        record = write_section_record(
            calls,
            reader.lexicon(lexicon_revision),
            languages,
            version,
            analysed["layout"].paragraph_texts,
            units,
            f"{args.book}/{index}",
            kinds if kept is not None else [WORDS, GRAMMAR],
            kept,
        )
        saved = save_record(path, index, record, remake=args.remake)
        decided = ", ".join(f"{name} {count}" for name, count in record.counts.items())
        print(f"chapter {index}: {len(record.units)} positions -> {saved}\n  {decided}")
        if kept is not None:
            changed = changes(kept, record)
            print("\n".join(f"  {line}" for line in changed))
            print(f"  {len(changed)} changes to the record of chapter {index}")
    print(f"spent ${calls.budget.spent:.3f}{calls.reuse_note()}")


# --- parser ------------------------------------------------------------------


def add_parser(sub) -> None:
    from leveler.learner.cli import model_arguments

    base = _base()
    rewrite = sub.add_parser("rewrite", help="Rewrite a book to the learner's level")
    rewrite_sub = rewrite.add_subparsers(dest="rewrite_command", required=True, metavar="<action>")

    def book_arguments(p: argparse.ArgumentParser) -> None:
        p.add_argument("book", help="Book slug under the private repo's books/")
        p.add_argument("--chapter", type=int, action="append", help="Chapter index (repeatable)")
        p.add_argument("--lexicon", type=Path, default=base.DEFAULT_LEXICON)
        model_arguments(p)
        p.add_argument("--private-repo", type=Path, default=base.DATA_DIR / "external")

    p = rewrite_sub.add_parser(
        "breaks", help="Rate every paragraph break as a stopping point (model calls)"
    )
    book_arguments(p)
    role_argument(p, "segmenter", "anthropic claude-sonnet-5-5, 32000 tokens")
    p.add_argument("--max-cost", type=float, required=True, help="US dollars")
    p.add_argument("--again", action="store_true", help="Rate chapters already rated again")
    p.set_defaults(handler=_breaks)

    p = rewrite_sub.add_parser(
        "sections", help="Split chapters into sections and score them against the budget"
    )
    book_arguments(p)
    p.add_argument("--top", type=int, default=12, help="Hardest words shown per section")
    p.add_argument(
        "--section-sizes",
        help="TARGET,LOW,HIGH eojeol per section (default 750,500,1000), e.g. 430,300,600 "
        "for a book's first sections",
    )
    p.add_argument(
        "--continue-from", type=Path, help="A run whose finished sections are kept as they are"
    )
    p.set_defaults(handler=_sections)

    p = rewrite_sub.add_parser(
        "plan", help="Choose each section's words to keep, introduce and replace (no model calls)"
    )
    book_arguments(p)
    p.add_argument("--shown", type=int, default=40, help="Words listed per group")
    _plan_arguments(p)
    p.add_argument("--section-sizes", help="TARGET,LOW,HIGH eojeol per section")
    p.set_defaults(handler=_plan)

    p = rewrite_sub.add_parser(
        "meanings",
        help="Write the per-word record of chapters: what each word is and means (model calls)",
    )
    p.add_argument("book", help="Book slug under the private repo's books/")
    p.add_argument(
        "--chapter", type=int, action="append", required=True, help="Chapter index; repeatable"
    )
    p.add_argument(
        "--remake",
        action="store_true",
        help="Development: write the record again of a text that has one, and say what changed",
    )
    p.add_argument(
        "--kind",
        choices=("words", "grammar"),
        action="append",
        help="With --remake: the call to make again (repeatable; default both); the other "
        "call's answers are kept",
    )
    for name in ("book", "reading", "explaining"):
        p.add_argument(f"--{name}-language", help="Default: that of `meanings.DEFAULT_LANGUAGES`")
    role_argument(p, "glosser", "anthropic claude-haiku-5-5, 32000 tokens")
    p.add_argument("--max-cost", type=float, required=True, help="US dollars")
    p.add_argument("--lexicon", type=Path, default=base.DEFAULT_LEXICON)
    model_arguments(p)
    p.add_argument("--private-repo", type=Path, default=base.DATA_DIR / "external")
    p.set_defaults(handler=_meanings)

    p = rewrite_sub.add_parser(
        "ambiguity",
        help="Ask whether each listed term in a rewritten book's sections is the name or the "
        "word (model calls)",
    )
    p.add_argument("book", help="A rewritten book's slug (<source>-rewrite)")
    p.add_argument("--chapter", type=int, action="append", help="Only this chapter (repeatable)")
    role_argument(p, "ambiguity", "anthropic claude-haiku-5-5, thinking, high effort, 16000 tokens")
    p.add_argument("--max-cost", type=float, required=True, help="US dollars")
    p.add_argument("--lexicon", type=Path, default=base.DEFAULT_LEXICON)
    model_arguments(p)
    p.add_argument("--private-repo", type=Path, default=base.DATA_DIR / "external")
    p.set_defaults(handler=_ambiguity)

    p = rewrite_sub.add_parser(
        "quiz-filter",
        help="Rerun the closed-book quiz filter of a run without and with names masked "
        "(model calls)",
    )
    p.add_argument("run_dir", type=Path, help="A run directory with sections.jsonl")
    p.add_argument("--section", action="append", help="Only this section id (repeatable)")
    role_argument(p, "quiz_filter", "anthropic claude-haiku-5-5, 16000 tokens")
    p.add_argument("--max-cost", type=float, required=True, help="US dollars")
    p.set_defaults(handler=_quiz_filter)

    p = rewrite_sub.add_parser(
        "mend-quotes",
        help="Put lost quotation marks back into written sections the reader has not been "
        "shown (model calls)",
    )
    p.add_argument("book", help="The source book's slug, as for `rewrite next`")
    role_argument(p, "rewriter", "anthropic claude-haiku-5-5, high effort, thinking")
    p.add_argument("--max-cost", type=float, default=0.2, help="US dollars (default 0.2)")
    p.add_argument(
        "--list", action="store_true", help="Print what would be mended; no call, no change"
    )
    p.add_argument("--lexicon", type=Path, default=base.DEFAULT_LEXICON)
    model_arguments(p)
    p.add_argument("--private-repo", type=Path, default=base.DATA_DIR / "external")
    p.set_defaults(handler=_mend_quotes)

    p = rewrite_sub.add_parser(
        "pairs",
        help="Add paragraph pairs of two runs to the native speaker's blind comparison page",
    )
    p.add_argument(
        "--compare",
        nargs=3,
        action="append",
        required=True,
        metavar=("LABEL=RUN_DIR", "LABEL=RUN_DIR", "COUNT"),
        help="Two runs that retold the same sections, and how many of their pairs to add",
    )
    p.add_argument("--seed", type=int, default=0, help="For the random choice and order")
    p.add_argument("--private-repo", type=Path, default=base.DATA_DIR / "external")
    p.set_defaults(handler=_pairs)

    p = rewrite_sub.add_parser("run", help="Rewrite chapters section by section (model calls)")
    book_arguments(p)
    p.add_argument(
        "--max-cost", type=float, required=True, help="Stop before spending more (US dollars)"
    )
    p.add_argument(
        "--section-sizes",
        help="TARGET,LOW,HIGH eojeol per section (default 750,500,1000), e.g. 430,300,600 "
        "for a book's first sections",
    )
    p.add_argument("--limit", type=int, help="Only rewrite this many not-yet-done sections")
    p.add_argument(
        "--section-cost",
        type=float,
        help="US dollars: once a section has cost this much no further pass starts and the "
        "text it has is the retelling (default planned.SECTION_COST_LIMIT)",
    )
    _plan_arguments(p)
    p.add_argument(
        "--passes",
        help="The retelling's passes in order, comma separated (retelling.PASSES; "
        "default retelling.DEFAULT_PASSES)",
    )
    p.add_argument(
        "--reader",
        help="What the rewriter is told of the reader's level, comma separated "
        "(level, known-list; default level,known-list)",
    )
    p.add_argument(
        "--brief",
        help="Changes to the rewriter's instructions, comma separated (prompts.BRIEF_PARTS)",
    )
    p.add_argument("--run-dir", type=Path, help="Exact run directory; reuse one to resume")
    p.add_argument(
        "--continue-from",
        type=Path,
        help="An earlier run whose finished sections a new run starts from, unchanged",
    )
    p.add_argument(
        "--publish",
        action="store_true",
        help="Write the finished sections as the book the reader reads (replacing it)",
    )
    p.add_argument(
        "--use-prepared",
        action="store_true",
        help="Start a section at its draft when its preparation was stored ahead "
        "(`<run>/prepared`, made by `rewrite next` while the section before was retold)",
    )
    p.add_argument(
        "--settings-may-change",
        action="store_true",
        help="Carry on in --run-dir even if it ran with other settings (a book's reading run)",
    )
    p.add_argument(
        "--role",
        action="append",
        default=[],
        metavar="ROLE.SETTING=VALUE",
        help=f"Change a role's model settings; roles: {', '.join(DEFAULT_ROLES)}",
    )
    p.set_defaults(handler=_run)

    p = rewrite_sub.add_parser(
        "next",
        help="Retell and publish the next section of the book's reading run (model calls)",
    )
    book_arguments(p)
    p.add_argument(
        "--max-cost", type=float, required=True, help="Stop before spending more (US dollars)"
    )
    p.add_argument(
        "--until-ahead",
        type=int,
        metavar="N",
        help="Write the section only if fewer than N written sections follow the reader's last "
        "shown section, else do nothing; default: always write one section. One section per "
        "process, costing at most --max-cost",
    )
    p.add_argument(
        "--direct",
        action="store_true",
        help="Make every model call directly (full price) instead of in batches (half price, "
        "direct only when the reader is near the end of the written sections)",
    )
    p.set_defaults(handler=_next, section_sizes=None)
