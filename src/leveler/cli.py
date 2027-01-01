"""`leveler` command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from leveler import __version__
from leveler.data_format import check_data_format_or_exit
from leveler.errors import Refusal
from leveler.paths import DATA_DIR, file_signature
from leveler.text import report
from leveler.text.scorer import score

if TYPE_CHECKING:
    from leveler.text.lexicon.table import Lexicon

DEFAULT_LEXICON = DATA_DIR / "lexicon.csv"


def _print_json(obj) -> None:
    json.dump(obj, sys.stdout, ensure_ascii=False, indent=2)
    print()


def _read_text(path: str) -> str:
    return sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")


def _source_paths(
    overrides: list[str], only: str | None = None, data_dir: Path = DATA_DIR
) -> dict[str, Path]:
    from leveler.text.lexicon.sources import SOURCES, default_paths

    paths = default_paths(data_dir)
    for item in overrides:
        name, sep, path = item.partition("=")
        if not sep or name not in SOURCES:
            raise SystemExit(f"--source wants NAME=PATH with NAME in {sorted(SOURCES)}")
        paths[name] = Path(path)
    if only:
        wanted = only.split(",")
        paths = {n: p for n, p in paths.items() if n in wanted}
    return paths


def _load_records(paths: dict[str, Path]):
    from leveler.text.lexicon.sources import SOURCES

    return {name: list(SOURCES[name].importer(path)) for name, path in paths.items()}


def _priority(paths: dict[str, Path], priority: str | None) -> list[str]:
    from leveler.text.lexicon.sources import default_priority

    order = priority.split(",") if priority else default_priority(paths)
    return [s for s in order if s]


def build_lexicon(
    out: Path,
    overrides: list[str] = (),
    priority: str | None = None,
    only: str | None = None,
    data_dir: Path = DATA_DIR,
) -> str:
    """Build the lexicon table with its provenance line; returns a one-line summary."""
    from leveler.text.lexicon.build import build_rows, write_table
    from leveler.text.lexicon.provenance import make_meta

    paths = _source_paths(list(overrides), only, data_dir)
    order = _priority(paths, priority)
    records = _load_records(paths)
    columns, rows = build_rows(records, order)
    counts = {n: len(r) for n, r in records.items()}
    write_table(columns, rows, out, make_meta(paths, order, counts, len(rows)))
    used = ", ".join(f"{n} {len(r)} ({paths[n].name})" for n, r in records.items())
    return f"read {used} -> {len(rows)} rows in {out}; rank priority {','.join(order)}"


LOADED_LEXICONS_KEPT = 4  # tables of the files as they were at the last loads, newest last
_loaded_lexicons: dict[tuple, Lexicon] = {}
_loaded_lexicons_lock = Lock()


def load_lexicon(path: Path, data_dir: Path = DATA_DIR) -> Lexicon:
    """The lexicon table at `path` as it is on disk now. The default table
    (`<data_dir>/lexicon.csv`) is built when missing and rebuilt when its recorded source
    fingerprint no longer matches the source files on disk.

    A table is parsed once per revision of its file and of the two dictionary files: every caller in
    the process (the reader, the results page, the command line) gets the same object until
    one of the files changes. The table is never changed after loading, so sharing it is safe.
    """
    from leveler.text.lexicon.krdict import KRDICT_FILE, STANDARD_HEADWORDS_FILE, KrdictIndex
    from leveler.text.lexicon.provenance import FALLBACK_WARNING, fingerprint
    from leveler.text.lexicon.table import Lexicon, read_meta
    from leveler.text.lexicon.words import WordIndex

    with _loaded_lexicons_lock:  # one thread builds or parses; the others get its table
        if path == data_dir / "lexicon.csv":
            paths = _source_paths([], None, data_dir)
            expected = fingerprint(paths, _priority(paths, None))
            meta = read_meta(path) if path.exists() else None
            if meta is None or meta.get("fingerprint") != expected:
                why = "missing" if not path.exists() else "stale (sources changed)"
                print(f"lexicon {why}: " + build_lexicon(path, data_dir=data_dir), file=sys.stderr)
        files = (path, data_dir / KRDICT_FILE, data_dir / STANDARD_HEADWORDS_FILE)
        revision = (data_dir, *files, *map(file_signature, files))
        lex = _loaded_lexicons.pop(revision, None)
        if lex is None:
            lex = Lexicon.load(path, KrdictIndex.load(data_dir), WordIndex.load(data_dir))
        _loaded_lexicons[revision] = lex
        while len(_loaded_lexicons) > LOADED_LEXICONS_KEPT:
            del _loaded_lexicons[next(iter(_loaded_lexicons))]
    if lex.meta and not lex.meta.get("full_list"):
        print(f"warning: {FALLBACK_WARNING}", file=sys.stderr)
    return lex


def _names(args: argparse.Namespace) -> frozenset[str]:
    from leveler.text.names import load

    return load(args.names) if getattr(args, "names", None) else frozenset()


def _resolve(text: str, lexicon_path: Path, names: frozenset[str] = frozenset()):
    from leveler.text.analyser import shared_analyser
    from leveler.text.resolver import Resolver

    lex = load_lexicon(lexicon_path)
    return lex, Resolver(shared_analyser(), lex, names).resolve(text)


def _identity(lex, path: Path) -> dict:
    from leveler.text.lexicon.provenance import identity

    return identity(lex.meta, path, len(lex))


# --- lexicon -----------------------------------------------------------------


def _lexicon_build(args: argparse.Namespace) -> None:
    print(build_lexicon(args.out, args.source, args.priority, args.sources))


def _lexicon_headwords(args: argparse.Namespace) -> None:
    from leveler.text.lexicon.headword_mapping import build_headword_table

    print(build_headword_table(args.standard, args.krdict, args.data_dir))


def _lexicon_match(args: argparse.Namespace) -> None:
    from leveler.text.analyser import shared_analyser
    from leveler.text.lexicon.roundtrip import check, summarise

    analyser = shared_analyser()
    result = {}
    for name, records in _load_records(_source_paths(args.source, args.sources)).items():
        outcomes = check(records, analyser)
        fails = [o for o in outcomes if o.top1 != "exact"]
        result[name] = {
            **summarise(outcomes),
            "examples": [
                {
                    "headword": o.record.headword,
                    "pos": o.record.pos,
                    "top1": o.top1,
                    "top3": o.top3,
                    "kiwi": o.analysis,
                }
                for o in fails[: args.examples]
            ],
        }
    if args.json:
        _print_json(result)
        return
    for name, r in result.items():
        n = r["headwords"]
        print(f"== {name}: {n} headwords")
        for k in ("top1", "top3"):
            parts = ", ".join(f"{c} {v} ({100 * v / n:.1f}%)" for c, v in r[k].items())
            print(f"  {k}: {parts}")
        by_pos = ", ".join(f"{p} {v['exact']}/{v['n']}" for p, v in r["top1_by_pos"].items())
        print(f"  top1 exact by POS: {by_pos}")
        if r["top1_by_rank_band"]:
            bands = ", ".join(
                f"{b} {v['exact']}/{v['n']} ({100 * v['exact'] / v['n']:.1f}%)"
                for b, v in r["top1_by_rank_band"].items()
            )
            print(f"  top1 exact by rank band: {bands}")
        if r["hyphenated"]:
            print(f"  hyphenated headwords (hyphens stripped): {r['hyphenated']}")
        print("  first non-exact (top1):")
        for e in r["examples"]:
            print(f"    {e['headword']:<10} {e['pos'] or '-':6} {e['top1']:<12} {e['kiwi']}")


# --- score / explain -------------------------------------------------------------


# The book that the own words (learner/own_words.py) of a text scored by itself are words of.
THE_TEXT = "the text"


def _learner_model(args: argparse.Namespace, lexicon):
    """Load the joint model from the quiz log and its private book checkout."""
    from leveler.app.reader import Reader
    from leveler.app.settings import AppSettings
    from leveler.books.read_before import NotAnswered
    from leveler.learner.current import NoObservations
    from leveler.learner.current_strength import current_strength
    from leveler.learner.reading_events import read_reading_events

    private_repo = args.private_repo
    if private_repo is None and args.observations.parent.name == "learner":
        private_repo = args.observations.parent.parent
    events, resolve_page, tests, books_read = [], None, (), None
    if private_repo is not None:
        reader = Reader(
            AppSettings(
                lexicon=args.lexicon,
                observations=args.observations,
                facts=args.facts,
                cache_dir=args.cache_dir,
                private_repo=private_repo,
            )
        )
        events = read_reading_events(reader.reading_log.path)
        resolve_page = reader.units_of_shown_page
        tests = reader.block_answers()
        books_read = reader.read_before

    def read_before(book: str) -> bool:
        if book == THE_TEXT:
            if args.read_before is None:
                raise SystemExit(
                    "the text has names: say with --read-before yes|no whether the reader had read "
                    "it before, in any language"
                )
            return args.read_before == "yes"
        if books_read is None:
            raise NotAnswered(book)
        return books_read(book)

    try:
        model = current_strength(
            lexicon,
            args.observations,
            args.facts,
            args.cache_dir,
            events,
            resolve_page,
            tests,
            read_before,
        )
    except NoObservations as error:
        raise SystemExit(f"the learner model cannot be fitted: {error}") from None
    return model, (
        f"shared continuous strength ({model.quiz_count} quiz answers, "
        f"{model.reading_count} reading outcomes)"
    )


def _score(args: argparse.Namespace) -> None:
    from leveler.learner.own_words import as_read

    lex, resolved = _resolve(_read_text(args.file), args.lexicon, _names(args))
    resolved = [as_read(r, r.unit.tappable_kind, THE_TEXT) or r for r in resolved]
    model, desc = _learner_model(args, lex)
    s = score(resolved, model.word_reading)
    identity = _identity(lex, args.lexicon)
    if args.json:
        _print_json(report.score_json(s, identity))
        return
    header = [f"{args.file}: {desc}", *report.lexicon_header(identity)]
    print(report.format_score(s, header, args.top or None))


def _explain(args: argparse.Namespace) -> None:
    lex, resolved = _resolve(args.text, args.lexicon, _names(args))
    model, desc = _learner_model(args, lex)
    rows = report.explain_rows(args.text, resolved, model.word_reading)
    if args.json:
        _print_json(rows)
        return
    print(f"known = content unit known under the {desc} (theta >= 0.5)")
    print(report.format_explain(args.text, rows))


# --- parser --------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="leveler", description="Score Korean text against a learner's vocabulary."
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    lex = sub.add_parser("lexicon", help="Build and inspect the lexicon table")
    lsub = lex.add_subparsers(dest="lexicon_command", required=True, metavar="<action>")
    src_help = "Override a source file, e.g. kimchi=path/to/kimchi_words.csv (repeatable)"

    only_help = "Comma-separated subset of sources to use (default: all whose files exist)"
    p = lsub.add_parser("build", help="Merge all sources into one lexicon table")
    p.add_argument("--source", action="append", default=[], metavar="NAME=PATH", help=src_help)
    p.add_argument("--sources", help=only_help)
    p.add_argument(
        "--priority",
        help="Comma-separated sources; the first with a rank sets `rank` "
        "(default: kimchi,topik with the private Kimchi list, else topik)",
    )
    p.add_argument("--out", type=Path, default=DEFAULT_LEXICON)
    p.set_defaults(handler=_lexicon_build)

    p = lsub.add_parser(
        "headwords", help="Match every KRDict entry to its Standard Korean Dictionary headword"
    )
    p.add_argument("standard", type=Path, help="directory of the Standard dictionary's XML files")
    p.add_argument("krdict", type=Path, help="directory of KRDict's XML files")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help="holds external/glosses/")
    p.set_defaults(handler=_lexicon_headwords)

    p = lsub.add_parser("match-report", help="How many source headwords round-trip through Kiwi")
    p.add_argument("--source", action="append", default=[], metavar="NAME=PATH", help=src_help)
    p.add_argument("--sources", help=only_help)
    p.add_argument("--examples", type=int, default=15)
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_lexicon_match)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON)
        p.add_argument("--json", action="store_true", help="Machine-readable output")
        p.add_argument(
            "--names",
            type=Path,
            metavar="FILE",
            help="Names and invented terms of this text, one per line; only these "
            "proper nouns are excluded from coverage",
        )

    def learner_model(p: argparse.ArgumentParser) -> None:
        from leveler.learner.cli import scoring_model_arguments

        scoring_model_arguments(p)

    p = sub.add_parser("score", help="Coverage and unknown words for a text file")
    p.add_argument("file", help="UTF-8 text file, or - for stdin")
    p.add_argument("--top", type=int, default=40, help="Rows per list; 0 = all")
    p.add_argument(
        "--read-before",
        choices=("yes", "no"),
        help="Needed for a text with names: whether the reader had read it before, in any "
        "language; the lookups of its names are forecast by it",
    )
    learner_model(p)
    common(p)
    p.set_defaults(handler=_score)

    p = sub.add_parser("explain", help="Show how each token of a sentence is scored")
    p.add_argument("text")
    learner_model(p)
    common(p)
    p.set_defaults(handler=_explain)

    from .rewrite.cli import add_parser as add_rewrite_parser

    add_rewrite_parser(sub)

    from leveler.learner.cli import add_parser as add_learner_parser

    add_learner_parser(sub)

    from leveler.app.cli import add_parser as add_app_parser

    add_app_parser(sub)

    from leveler.books.cli import add_parser as add_books_parser

    add_books_parser(sub)

    from leveler.preparation.cli import add_parser as add_prepare_parser

    add_prepare_parser(sub)
    return parser


def private_repo_of(args: argparse.Namespace) -> Path | None:
    """The private repository a command reads or writes: the one named by `--private-repo`, else
    the one holding the quiz log (`<repo>/learner/observations.jsonl`); None if it names neither."""
    private_repo = getattr(args, "private_repo", None)
    observations = getattr(args, "observations", None)
    if private_repo is None and observations is not None and observations.parent.name == "learner":
        private_repo = observations.parent.parent
    return private_repo


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    private_repo = private_repo_of(args)
    if private_repo is not None:
        check_data_format_or_exit(private_repo)
    try:
        args.handler(args)
    except Refusal as error:  # the library's refusal is the command's exit
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
