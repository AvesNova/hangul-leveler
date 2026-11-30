"""`leveler` command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, report
from .scorer import DEFAULT_GRID, RankCutoff, fit, score

# src/leveler/cli.py -> repository root. Data paths default to the checkout.
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_LEXICON = DATA_DIR / "lexicon.csv"
DEFAULT_KNOWN_RANK = 5000


def _print_json(obj) -> None:
    json.dump(obj, sys.stdout, ensure_ascii=False, indent=2)
    print()


def _read_text(path: str) -> str:
    return sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")


def _source_paths(overrides: list[str], only: str | None = None) -> dict[str, Path]:
    from .lexicon.sources import SOURCES, default_paths

    paths = default_paths(DATA_DIR)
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
    from .lexicon.sources import SOURCES

    return {name: list(SOURCES[name].importer(path)) for name, path in paths.items()}


def build_lexicon(
    out: Path, overrides: list[str] = (), priority: str | None = None, only: str | None = None
) -> str:
    """Build the lexicon table; returns a one-line summary."""
    from .lexicon.build import build_rows, write_table
    from .lexicon.sources import default_priority

    paths = _source_paths(list(overrides), only)
    order = priority.split(",") if priority else default_priority(paths)
    records = _load_records(paths)
    columns, rows = build_rows(records, [s for s in order if s])
    write_table(columns, rows, out)
    used = ", ".join(f"{n} {len(r)} ({paths[n].name})" for n, r in records.items())
    return f"read {used} -> {len(rows)} rows in {out}; rank priority {','.join(order)}"


def _resolve(text: str, lexicon_path: Path):
    from .analyser import Analyser
    from .lexicon.table import Lexicon

    if not lexicon_path.exists() and lexicon_path == DEFAULT_LEXICON:
        print(build_lexicon(lexicon_path), file=sys.stderr)
    lex = Lexicon.load(lexicon_path)
    units = Analyser().analyse(text)
    return lex, [lex.resolve(u) for u in units]


# --- lexicon -----------------------------------------------------------------


def _lexicon_build(args: argparse.Namespace) -> None:
    print(build_lexicon(args.out, args.source, args.priority, args.sources))


def _lexicon_kimchi(args: argparse.Namespace) -> None:
    from .lexicon.sources import kimchi_from_master, write_rank_word

    pairs = kimchi_from_master(args.master)
    write_rank_word(pairs, args.out)
    print(f"wrote {len(pairs)} Kimchi ranks to {args.out}")


def _lexicon_match(args: argparse.Namespace) -> None:
    from .analyser import Analyser
    from .lexicon.roundtrip import check, summarise

    analyser = Analyser()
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


# --- score / fit / explain -------------------------------------------------------


def _score(args: argparse.Namespace) -> None:
    lex, resolved = _resolve(_read_text(args.file), args.lexicon)
    s = score(resolved, RankCutoff(args.known_rank))
    if args.json:
        _print_json(report.score_json(s))
        return
    header = f"{args.file}: known-rank N = {args.known_rank}, lexicon {len(lex)} entries"
    print(report.format_score(s, header, args.top or None))


def _fit(args: argparse.Namespace) -> None:
    _, resolved = _resolve(_read_text(args.file), args.lexicon)
    grid = [int(x) for x in args.grid.split(",")] if args.grid else list(DEFAULT_GRID)
    points = fit(resolved, grid)
    if args.json:
        _print_json(report.fit_json(points))
        return
    print(report.format_fit(points, f"{args.file}: coverage by known-rank N"))


def _explain(args: argparse.Namespace) -> None:
    _, resolved = _resolve(args.text, args.lexicon)
    rows = report.explain_rows(args.text, resolved, RankCutoff(args.known_rank))
    if args.json:
        _print_json(rows)
        return
    print(f"known = content unit with rank <= {args.known_rank}")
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
        "(default: kimchi,topik with the full Kimchi list, else topik,kimchi)",
    )
    p.add_argument("--out", type=Path, default=DEFAULT_LEXICON)
    p.set_defaults(handler=_lexicon_build)

    p = lsub.add_parser(
        "kimchi-from-master", help="Extract a Rank|Word Kimchi list from master_words.csv"
    )
    p.add_argument("--master", type=Path, default=DATA_DIR / "sources/master_words.csv")
    p.add_argument("--out", type=Path, default=DATA_DIR / "sources/kimchi_from_master.csv")
    p.set_defaults(handler=_lexicon_kimchi)

    p = lsub.add_parser("match-report", help="How many source headwords round-trip through Kiwi")
    p.add_argument("--source", action="append", default=[], metavar="NAME=PATH", help=src_help)
    p.add_argument("--sources", help=only_help)
    p.add_argument("--examples", type=int, default=15)
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_lexicon_match)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON)
        p.add_argument("--json", action="store_true", help="Machine-readable output")

    p = sub.add_parser("score", help="Coverage and unknown words for a text file")
    p.add_argument("file", help="UTF-8 text file, or - for stdin")
    p.add_argument("--known-rank", type=int, default=DEFAULT_KNOWN_RANK, metavar="N")
    p.add_argument("--top", type=int, default=40, help="Rows per list; 0 = all")
    common(p)
    p.set_defaults(handler=_score)

    p = sub.add_parser("fit", help="Coverage as a function of the known-rank cutoff")
    p.add_argument("file", help="UTF-8 text file, or - for stdin")
    p.add_argument("--grid", help="Comma-separated N values (default: 500..20000)")
    common(p)
    p.set_defaults(handler=_fit)

    p = sub.add_parser("explain", help="Show how each token of a sentence is scored")
    p.add_argument("text")
    p.add_argument("--known-rank", type=int, default=DEFAULT_KNOWN_RANK, metavar="N")
    common(p)
    p.set_defaults(handler=_explain)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
