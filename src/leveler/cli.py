"""`leveler` command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from leveler import __version__
from leveler.paths import DATA_DIR
from leveler.text import report
from leveler.text.scorer import DEFAULT_GRID, RankCutoff, fit, score

DEFAULT_LEXICON = DATA_DIR / "lexicon.csv"
DEFAULT_KNOWN_RANK = 5000
VOCABTEST_DIR = DATA_DIR / "user" / "vocabtest"
BANK_CACHE = DATA_DIR / "user" / "cache" / "vocabtest_bank.json"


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


def load_lexicon(path: Path, data_dir: Path = DATA_DIR):
    """Load a lexicon table. The default table (`<data_dir>/lexicon.csv`) is
    built when missing and rebuilt when its recorded source fingerprint no
    longer matches the source files on disk."""
    from leveler.text.lexicon.provenance import FALLBACK_WARNING, fingerprint
    from leveler.text.lexicon.table import Lexicon, read_meta

    if path == data_dir / "lexicon.csv":
        paths = _source_paths([], None, data_dir)
        expected = fingerprint(paths, _priority(paths, None))
        meta = read_meta(path) if path.exists() else None
        if meta is None or meta.get("fingerprint") != expected:
            why = "missing" if not path.exists() else "stale (sources changed)"
            print(f"lexicon {why}: " + build_lexicon(path, data_dir=data_dir), file=sys.stderr)
    lex = Lexicon.load(path)
    if lex.meta and not lex.meta.get("full_list"):
        print(f"warning: {FALLBACK_WARNING}", file=sys.stderr)
    return lex


def _names(args: argparse.Namespace) -> frozenset[str]:
    from leveler.text.names import load

    return load(args.names) if getattr(args, "names", None) else frozenset()


def _resolve(text: str, lexicon_path: Path, names: frozenset[str] = frozenset()):
    from leveler.text.analyser import Analyser

    lex = load_lexicon(lexicon_path)
    units = Analyser().analyse(text, names, lex.has_noun)
    return lex, [lex.resolve(u) for u in units]


def _identity(lex, path: Path) -> dict:
    from leveler.text.lexicon.provenance import identity

    return identity(lex.meta, path, len(lex))


# --- lexicon -----------------------------------------------------------------


def _lexicon_build(args: argparse.Namespace) -> None:
    print(build_lexicon(args.out, args.source, args.priority, args.sources))


def _lexicon_kimchi(args: argparse.Namespace) -> None:
    from leveler.text.lexicon.sources import kimchi_from_master, write_rank_word

    pairs = kimchi_from_master(args.master)
    write_rank_word(pairs, args.out)
    print(f"wrote {len(pairs)} Kimchi ranks to {args.out}")


def _lexicon_match(args: argparse.Namespace) -> None:
    from leveler.text.analyser import Analyser
    from leveler.text.lexicon.roundtrip import check, summarise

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


def _test_model(directory: Path):
    from leveler.learner.vocabtest.storage import InvalidTest, known_model

    try:
        found = known_model(directory)
    except InvalidTest as e:
        raise SystemExit(f"vocabulary test cannot be used: {e}") from None
    if found is None:
        raise SystemExit(
            f"no vocabulary-test answers in {directory}; run `leveler vocabtest serve`"
        )
    return found


def _known_model(args: argparse.Namespace):
    """(model, description): the vocabulary test's curve with --vocabtest,
    else the rank cutoff."""
    if args.vocabtest:
        return _test_model(args.vocabtest_dir)
    return RankCutoff(args.known_rank), f"known-rank N = {args.known_rank}"


def _score(args: argparse.Namespace) -> None:
    lex, resolved = _resolve(_read_text(args.file), args.lexicon, _names(args))
    model, desc = _known_model(args)
    s = score(resolved, model)
    identity = _identity(lex, args.lexicon)
    if args.json:
        _print_json(report.score_json(s, identity))
        return
    header = [f"{args.file}: {desc}", *report.lexicon_header(identity)]
    print(report.format_score(s, header, args.top or None))


def _fmt_cov(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _fit(args: argparse.Namespace) -> None:
    _, resolved = _resolve(_read_text(args.file), args.lexicon, _names(args))
    grid = [int(x) for x in args.grid.split(",")] if args.grid else list(DEFAULT_GRID)
    points = fit(resolved, grid)
    test = None
    if args.vocabtest:
        model, desc = _test_model(args.vocabtest_dir)
        s = score(resolved, model)
        test = {
            "model": desc,
            "token_coverage": s.token_coverage,
            "type_coverage": s.type_coverage,
            "unknown_types": len(s.unknown),
        }
    if args.json:
        out = report.fit_json(points)
        _print_json({"grid": out, "vocabtest": test} if test else out)
        return
    print(report.format_fit(points, f"{args.file}: coverage by known-rank N"))
    if test:
        print(
            f"\n{test['model']}:\n  token coverage {_fmt_cov(test['token_coverage'])}, "
            f"type coverage {_fmt_cov(test['type_coverage'])}, "
            f"{test['unknown_types']} unknown types"
        )


def _explain(args: argparse.Namespace) -> None:
    _, resolved = _resolve(args.text, args.lexicon, _names(args))
    model, desc = _known_model(args)
    rows = report.explain_rows(args.text, resolved, model)
    if args.json:
        _print_json(rows)
        return
    print(f"known = content unit known under {desc} (P >= 0.5)")
    print(report.format_explain(args.text, rows))


def _propose_names(args: argparse.Namespace) -> None:
    from leveler.text.analyser import Analyser
    from leveler.text.names import format_proposal, propose

    lex = load_lexicon(args.lexicon)
    rows = propose(_read_text(args.file), Analyser(), lex, args.min_count)
    if args.json:
        _print_json([{"term": t, "count": n, "reason": why} for t, n, why in rows])
        return
    print(format_proposal(rows))


# --- vocabtest ---------------------------------------------------------------------


def _bank(args: argparse.Namespace):
    from leveler.learner.vocabtest import bank

    load_lexicon(args.lexicon)  # builds or refreshes the default table
    return bank.load_or_build(args.lexicon, DATA_DIR, BANK_CACHE)


def _vt_serve(args: argparse.Namespace) -> None:
    from leveler.learner.vocabtest.server import App, lan_address, make_server

    app = App(_bank(args), args.dir, args.items)
    server = make_server(app, args.host, args.port)
    port = server.server_address[1]
    print(f"vocabulary test: http://127.0.0.1:{port}/   (answers go to {args.dir})")
    if args.host in ("0.0.0.0", ""):
        ip = lan_address()
        if ip:
            print(f"from a phone on the same Wi-Fi: http://{ip}:{port}/")
    else:
        print("to use it from a phone, start with --host 0.0.0.0")
    print("Ctrl-C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _vt_simulate(args: argparse.Namespace) -> None:
    from leveler.learner.vocabtest import simulate

    log = (lambda msg: print(msg, file=sys.stderr)) if not args.quiet else (lambda msg: None)
    rows = simulate.simulate(args.reps, seed=args.seed, log=log)
    print(simulate.format_rows(rows, args.reps))


def _vt_results(args: argparse.Namespace) -> None:
    from leveler.learner.vocabtest.session import results_view
    from leveler.learner.vocabtest.storage import load_all

    r = results_view(load_all(args.dir))
    if args.json:
        _print_json(r)
        return
    print(report.format_vocabtest(r))


def _vt_bank(args: argparse.Namespace) -> None:
    import random
    from collections import Counter

    from leveler.learner.vocabtest import bank

    b = _bank(args)
    pos = ", ".join(f"{p} {n}" for p, n in Counter(i.pos for i in b.items).most_common())
    glossed = sum(i.gloss is not None for i in b.items)
    print(f"{len(b.items)} items ({pos}); {glossed} with an English gloss")
    for row in bank.gloss_coverage(b.items):
        lo, hi = row["band"]
        sources = ", ".join(
            f"{k} {v}" for k, v in row.items() if k not in ("band", "items", "glossed")
        )
        share = 100 * row["glossed"] / max(row["items"], 1)
        print(f"  rank {lo:>6}-{hi:<6} {row['items']:>5} items, {share:5.1f}% glossed  {sources}")
    print(f"{len(b.pseudos)} pseudowords; a random {args.pseudowords}:")
    for p in random.Random(args.seed).sample(b.pseudos, min(args.pseudowords, len(b.pseudos))):
        print(f"  {p['word']:<10} from {p['base']} ({p['base_rank']})")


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

    def common(p: argparse.ArgumentParser, names: bool = True) -> None:
        p.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON)
        p.add_argument("--json", action="store_true", help="Machine-readable output")
        if names:
            p.add_argument(
                "--names",
                type=Path,
                metavar="FILE",
                help="Names and invented terms of this text, one per line; only these "
                "proper nouns are excluded from coverage (see `leveler names`)",
            )

    def vocabtest(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--vocabtest",
            action="store_true",
            help="Use the vocabulary-test curve and answers instead of --known-rank",
        )
        p.add_argument("--vocabtest-dir", type=Path, default=VOCABTEST_DIR, help=argparse.SUPPRESS)

    p = sub.add_parser("score", help="Coverage and unknown words for a text file")
    p.add_argument("file", help="UTF-8 text file, or - for stdin")
    p.add_argument("--known-rank", type=int, default=DEFAULT_KNOWN_RANK, metavar="N")
    p.add_argument("--top", type=int, default=40, help="Rows per list; 0 = all")
    vocabtest(p)
    common(p)
    p.set_defaults(handler=_score)

    p = sub.add_parser("fit", help="Coverage as a function of the known-rank cutoff")
    p.add_argument("file", help="UTF-8 text file, or - for stdin")
    p.add_argument("--grid", help="Comma-separated N values (default: 500..20000)")
    vocabtest(p)
    common(p)
    p.set_defaults(handler=_fit)

    p = sub.add_parser("explain", help="Show how each token of a sentence is scored")
    p.add_argument("text")
    p.add_argument("--known-rank", type=int, default=DEFAULT_KNOWN_RANK, metavar="N")
    vocabtest(p)
    common(p)
    p.set_defaults(handler=_explain)

    p = sub.add_parser("names", help="Propose a names list for a text (edit it, then --names)")
    p.add_argument("file", help="UTF-8 text file, or - for stdin")
    p.add_argument("--min-count", type=int, default=2, help="Minimum occurrences")
    common(p, names=False)
    p.set_defaults(handler=_propose_names)

    vt = sub.add_parser("vocabtest", help="Measure your vocabulary with an adaptive yes/no test")
    vsub = vt.add_subparsers(dest="vocabtest_command", required=True, metavar="<action>")

    def vt_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--dir", type=Path, default=VOCABTEST_DIR, help="Session logs directory")
        p.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON)

    p = vsub.add_parser("serve", help="Run the test as a local web app")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow phones on your network")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--items", type=int, default=120, help="Default items per session")
    vt_common(p)
    p.set_defaults(handler=_vt_serve)

    p = vsub.add_parser("results", help="Results over all sessions so far")
    p.add_argument("--json", action="store_true")
    vt_common(p)
    p.set_defaults(handler=_vt_results)

    p = vsub.add_parser("simulate", help="How accurate is the test? Run it on synthetic learners")
    p.add_argument("--reps", type=int, default=30, help="Sessions per synthetic learner")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(handler=_vt_simulate)

    p = vsub.add_parser("bank", help="Build the item bank and show sample pseudowords")
    p.add_argument("--pseudowords", type=int, default=40, metavar="N")
    p.add_argument("--seed", type=int, default=0)
    vt_common(p)
    p.set_defaults(handler=_vt_bank)

    from .rewrite.cli import add_parser as add_rewrite_parser

    add_rewrite_parser(sub)

    from leveler.text.grammar.cli import add_parser as add_grammar_parser

    add_grammar_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
