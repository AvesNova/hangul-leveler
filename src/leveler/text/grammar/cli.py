"""`leveler grammar FILE | explain "문장" | coverage`. Registered from
leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from leveler.text.grammar import report
from leveler.text.grammar.kimchi import DEFAULT_RANKS, KimchiRanks
from leveler.text.grammar.matcher import GrammarMatcher, match_text


def _print_json(obj) -> None:
    json.dump(obj, sys.stdout, ensure_ascii=False, indent=2)
    print()


def _ranks(args: argparse.Namespace) -> KimchiRanks:
    return KimchiRanks.load(args.kimchi, [args.kimchi_links] if args.kimchi_links else None)


def _sentences(text: str, args: argparse.Namespace):
    from leveler.text.analyser import shared_analyser

    return match_text(text, shared_analyser(), GrammarMatcher.load(args.patterns))


def _explain(args: argparse.Namespace) -> None:
    if not args.text:
        raise SystemExit('usage: leveler grammar explain "문장"')
    ranks = _ranks(args)
    rows = report.explain(_sentences(" ".join(args.text), args), ranks)
    if args.json:
        _print_json(rows)
        return
    print(report.format_explain(rows, show_ranks=bool(ranks)))


def _coverage(args: argparse.Namespace) -> None:
    ranks = _ranks(args)
    if not ranks:
        raise SystemExit(f"no Kimchi grammar list at {args.kimchi or DEFAULT_RANKS}")
    patterns = GrammarMatcher.load(args.patterns).patterns
    cov = ranks.coverage(patterns)
    if args.json:
        _print_json({"patterns": len(patterns), **cov})
        return
    print(report.format_coverage(cov, len(patterns)))


def _inventory(args: argparse.Namespace) -> None:
    path = args.target
    text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    inv = report.inventory(_sentences(text, args), _ranks(args))
    if args.json:
        _print_json(inv)
        return
    print(report.format_inventory(inv, f"{path}: grammar patterns", args.top or None, args.level))


def _run(args: argparse.Namespace) -> None:
    if args.target == "explain":
        _explain(args)
    elif args.target == "coverage" and not args.text:
        _coverage(args)
    elif args.text:
        raise SystemExit(f"unexpected arguments after {args.target!r}: {' '.join(args.text)}")
    else:
        _inventory(args)


def add_parser(sub) -> None:
    p = sub.add_parser(
        "grammar",
        help="Grammar patterns in a text: inventory, per-sentence matches",
        description="leveler grammar FILE: which grammar patterns a text uses (count, level, "
        'Kimchi rank when available, first example). leveler grammar explain "문장": the '
        "matches of each sentence with spans. leveler grammar coverage: Kimchi grammar items "
        "with and without a pattern (needs the private Kimchi list). Use ./explain or "
        "./coverage for files with those names.",
    )
    p.add_argument("target", metavar="FILE|explain|coverage", help="UTF-8 text file, - for stdin")
    p.add_argument("text", nargs="*", help='With explain: the sentence(s), e.g. "밥을 먹고 싶다."')
    p.add_argument("--json", action="store_true", help="Machine-readable output")
    p.add_argument("--top", type=int, default=0, help="Inventory rows to show; 0 = all")
    p.add_argument(
        "--level", type=int, default=1, metavar="N", help="Inventory: only patterns of level >= N"
    )
    p.add_argument("--patterns", type=Path, help="Pattern file (default: the shipped one)")
    p.add_argument("--kimchi", type=Path, help="Kimchi grammar list (Rank|Item)")
    p.add_argument("--kimchi-links", type=Path, help="Pattern|Item links file")
    p.set_defaults(handler=_run)
