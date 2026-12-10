"""`leveler rewrite plan|run|report`. Registered from leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .. import __version__
from ..paths import git_commit
from .check import Criteria
from .chunking import DEFAULT_HARD_CAP, DEFAULT_TARGET, chunk_text, paragraph_separator
from .prompts import BEST_OF_N, CONDITIONS, FEEDBACK, PLAN, PROMPT_VERSION
from .providers import ANTHROPIC_MODELS, PROVIDERS
from .sections import DEFAULT_SECTION_EOJEOL


def _base():
    from .. import cli

    return cli


def _print_json(obj) -> None:
    json.dump(obj, sys.stdout, ensure_ascii=False, indent=2)
    print()


def _keep_terms(args: argparse.Namespace) -> list[str]:
    terms = [t.strip() for item in args.keep for t in item.split(",") if t.strip()]
    for path in (args.keep_file, args.names):
        if path:
            lines = Path(path).read_text(encoding="utf-8").splitlines()
            terms += [t.strip() for t in lines if t.strip() and not t.startswith("#")]
    return list(dict.fromkeys(terms))


def _setup(args: argparse.Namespace):
    from leveler.learner.model import level_size
    from leveler.text.analyser import Analyser
    from leveler.text.lexicon.table import Lexicon

    from .plan import TextScorer, build_plans

    base = _base()
    text = base._read_text(args.file)
    if not args.lexicon.exists() and args.lexicon == base.DEFAULT_LEXICON:
        print(base.build_lexicon(args.lexicon), file=sys.stderr)
    lexicon = Lexicon.load(args.lexicon)
    learner, desc = base._learner_model(args, lexicon)
    keep = _keep_terms(args)
    scorer = TextScorer(Analyser(), lexicon, learner.word_reading, frozenset(keep))
    chunks = chunk_text(text, args.chunk_size, args.hard_cap)
    plans = build_plans(chunks, scorer, args.teach_per_1000, keep)
    criteria = Criteria(args.target_coverage, args.min_length, args.max_length)
    return {
        "text": text,
        "chunks": chunks,
        "plans": plans,
        "scorer": scorer,
        "level_n": level_size(learner),
        "known_desc": desc,
        "learner_fingerprint": learner.fingerprint,
        "criteria": criteria,
    }


# --- plan --------------------------------------------------------------------


def _words(plan, action: str, limit: int | None) -> str:
    ws = [w for w in plan.words if w.action == action]
    shown = ws if not limit else ws[:limit]
    out = ", ".join(f"{w.lemma}({w.count}, {w.rank or '-'})" for w in shown)
    return out + (f" ... +{len(ws) - len(shown)}" if len(shown) < len(ws) else "")


def _plan(args: argparse.Namespace) -> None:
    from .prompts import system_prompt, user_message

    s = _setup(args)
    chunks, plans = s["chunks"], s["plans"]
    if args.json:
        _print_json(
            {
                "known_model": s["known_desc"],
                "level_n": s["level_n"],
                "teach": plans.teach,
                "keep": plans.keep,
                "content_tokens": plans.content_tokens,
                "expected_lookups": sum(plan.expected_lookups for plan in plans.chunks),
                "chunks": [
                    {"text": c.text, **p.to_json()}
                    for c, p in zip(chunks, plans.chunks, strict=True)
                ],
            }
        )
        return
    eoj = sum(c.eojeol for c in chunks)
    print(
        f"{args.file}: {len(chunks)} chunks, {eoj} eojeol, {plans.content_tokens} content tokens; "
        f"{s['known_desc']} (level N ~ {s['level_n']:,})"
    )
    print(
        f"Expected lookups across the source: {sum(p.expected_lookups for p in plans.chunks):.1f}"
    )
    print(f"teach words ({len(plans.teach)}): {', '.join(plans.teach) or '-'}")
    print(f"keep terms ({len(plans.keep)}): {', '.join(plans.keep) or '-'}")
    limit = args.top or None
    for c, p in zip(chunks, plans.chunks, strict=True):
        print(
            f"\n[{p.chunk_id}] {p.eojeol} eojeol, {p.content_tokens} content tokens, "
            f"{p.expected_lookups:.1f} expected lookups, "
            f"baseline coverage {100 * p.baseline_coverage:.1f}% "
            f"(raw {100 * p.raw_coverage:.1f}%)"
        )
        print(f"  first line: {c.text.splitlines()[0][:60]}")
        print(f"  avoid (count, rank): {_words(p, 'avoid', limit) or '-'}")
        if p.lemmas("teach"):
            print(f"  teach: {_words(p, 'teach', limit)}")
        print(f"  keep exactly: {', '.join(p.must_keep) or '-'}")
    if args.prompt:
        print(f"\n===== system prompt ({args.prompt}, prompt version {PROMPT_VERSION}) =====")
        print(system_prompt(s["level_n"]))
        for c, p in zip(chunks, plans.chunks, strict=True):
            print(f"\n===== user message for {c.id} =====")
            print(user_message(args.prompt, c.text, p))


# --- run ---------------------------------------------------------------------


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _run(args: argparse.Namespace) -> None:
    from datetime import UTC, datetime

    from .pipeline import Pipeline, Settings
    from .prompts import system_prompt
    from .providers import make_provider
    from .runlog import RunLog, default_run_dir

    provider = make_provider(
        args.provider,
        args.model,
        effort=args.effort,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        base_url=args.base_url,
        fake_script=args.fake_script,
    )
    s = _setup(args)
    chunks, plans = s["chunks"], s["plans"]
    params = {
        k: v
        for k, v in {
            "effort": args.effort,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "base_url": args.base_url,
        }.items()
        if v is not None
    }
    settings = Settings(
        condition=args.condition,
        level_n=s["level_n"],
        criteria=s["criteria"],
        rounds=args.rounds,
        samples=args.samples,
    )
    config = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "label": args.label,
        "leveler_version": __version__,
        "git_commit": git_commit(),
        "file": str(args.file),
        "file_sha256": hashlib.sha256(s["text"].encode("utf-8")).hexdigest(),
        "n_chunks": len(chunks),
        "chunk_ids": [c.id for c in chunks],
        "chunking": {"target": args.chunk_size, "hard_cap": args.hard_cap},
        "lexicon": str(args.lexicon),
        "lexicon_sha256": _sha256(args.lexicon),
        "known_model": s["known_desc"],
        "learner_fingerprint": s["learner_fingerprint"],
        "level_n": s["level_n"],
        "condition": args.condition,
        "rounds": args.rounds if args.condition == FEEDBACK else None,
        "samples": args.samples if args.condition == BEST_OF_N else None,
        "criteria": asdict(s["criteria"]),
        "teach_per_1000": args.teach_per_1000,
        "teach": plans.teach,
        "keep": plans.keep,
        "provider": provider.name,
        "model": provider.model,
        "params": params,
        "prompt_version": PROMPT_VERSION,
        "system_prompt": system_prompt(s["level_n"]),
        "baseline_coverage": [p.baseline_coverage for p in plans.chunks],
    }
    run_dir = args.run_dir or default_run_dir(
        args.runs_dir, args.label or f"{args.condition}-{provider.model}"
    )
    log = RunLog(run_dir)
    log.start(config)
    print(f"run directory: {run_dir}", file=sys.stderr)
    pipeline = Pipeline(provider, s["scorer"], plans, settings, log)
    result = pipeline.run(chunks, paragraph_separator(s["text"]), args.limit)
    print(
        f"{result['done']}/{result['chunks']} chunks done, {result['accepted']} accepted; "
        f"output in {run_dir / 'output.txt'}"
    )


# --- report ------------------------------------------------------------------


def _report(args: argparse.Namespace) -> None:
    from .report import format_report, report_json, summarise

    summaries = []
    for d in args.run_dirs:
        if not (d / "config.json").exists():
            raise SystemExit(f"{d}: not a run directory (no config.json)")
        summaries.append(summarise(d))
    if args.json:
        print(report_json(summaries))
    else:
        print(format_report(summaries))


# --- sections ----------------------------------------------------------------


def library_settings(args: argparse.Namespace):
    from leveler.app.settings import AppSettings

    return AppSettings(
        lexicon=args.lexicon,
        observations=args.observations,
        facts=args.facts,
        cache_dir=args.cache_dir,
        private_repo=args.private_repo,
    )


def _sections(args: argparse.Namespace) -> None:
    from .difficulty import Budget
    from .library import Library
    from .sections import book_chapters, chapter_sections

    library = Library(library_settings(args))
    path = library.book_path(args.book)
    chapters = book_chapters(path)
    chosen = args.chapter if args.chapter else range(len(chapters))
    scorer = library.scorer(path)
    budget = Budget()
    print(
        f"budget: {budget.low:g}-{budget.high:g} expected taps per 100 eojeol; "
        + ", ".join(f"at most {c.taps:g} in any {c.eojeol} eojeol" for c in budget.caps)
    )
    for index in chosen:
        title, paragraphs = chapters[index]
        sections = chapter_sections(index, title, paragraphs, args.section_eojeol)
        total = sum(s.eojeol for s in sections)
        print(f"\n[{index}] {title}: {total} eojeol, {len(sections)} sections")
        for section in sections:
            difficulty = scorer.difficulty(section.paragraphs)
            windows = ", ".join(
                f"max {difficulty.window_max(c.eojeol):.2f}/{c.eojeol} "
                f"({len(difficulty.dense_spots(c))} over)"
                for c in budget.caps
            )
            print(
                f"  {section.id}: {section.eojeol} eojeol, {len(section.paragraphs)} paragraphs, "
                f"{difficulty.expected_taps:.1f} expected taps = {difficulty.rate:.2f}/100; "
                + windows
            )
            hardest = ", ".join(
                f"{lemma} {taps:.1f}" + (f"x{n}" if n > 1 else "")
                for lemma, taps, n in difficulty.hardest(args.top)
            )
            print(f"    hardest: {hardest}")


# --- parser ------------------------------------------------------------------


def add_parser(sub) -> None:
    from leveler.learner.cli import model_arguments, scoring_model_arguments

    base = _base()
    rw = sub.add_parser("rewrite", help="Rewrite a text to a vocabulary level with an LLM")
    rsub = rw.add_subparsers(dest="rewrite_command", required=True, metavar="<action>")

    def source(p: argparse.ArgumentParser) -> None:
        p.add_argument("file", help="UTF-8 text file, or - for stdin")
        p.add_argument("--lexicon", type=Path, default=base.DEFAULT_LEXICON)
        scoring_model_arguments(p)
        p.add_argument(
            "--chunk-size", type=int, default=DEFAULT_TARGET, help="Target eojeol per chunk"
        )
        p.add_argument(
            "--hard-cap",
            type=int,
            default=DEFAULT_HARD_CAP,
            help="Split a paragraph only if it alone exceeds this many eojeol",
        )
        p.add_argument(
            "--teach-per-1000",
            type=float,
            default=0.0,
            metavar="X",
            help="Allow X most frequent unknown words per 1000 content tokens (default 0)",
        )
        p.add_argument(
            "--keep",
            action="append",
            default=[],
            metavar="TERM[,TERM]",
            help="Invented/fantasy terms to keep exactly (repeatable)",
        )
        p.add_argument("--keep-file", help="File with one keep term per line")
        p.add_argument(
            "--names",
            metavar="FILE",
            help="Names list (one per line); kept exactly like --keep",
        )
        p.add_argument("--target-coverage", type=float, default=0.95)
        p.add_argument("--min-length", type=float, default=0.7, help="Min length ratio (eojeol)")
        p.add_argument("--max-length", type=float, default=1.5, help="Max length ratio (eojeol)")

    p = rsub.add_parser("plan", help="Show chunks and per-chunk plans (no model calls)")
    source(p)
    p.add_argument("--top", type=int, default=25, help="Words shown per list; 0 = all")
    p.add_argument(
        "--prompt", choices=CONDITIONS, help="Also print the exact prompts for this condition"
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_plan)

    p = rsub.add_parser("run", help="Rewrite a text chunk by chunk and log every attempt")
    source(p)
    p.add_argument("--provider", choices=PROVIDERS, required=True)
    p.add_argument(
        "--model",
        help=f"Model id (anthropic default claude-opus-5-5; one of {', '.join(ANTHROPIC_MODELS)})",
    )
    p.add_argument("--condition", choices=CONDITIONS, default=PLAN)
    p.add_argument("--rounds", type=int, default=3, help="feedback: revisions after attempt 1")
    p.add_argument("--samples", type=int, default=4, help="best-of-n: samples per chunk")
    p.add_argument("--label", help="Run name suffix (default: condition-model)")
    p.add_argument("--run-dir", type=Path, help="Exact run directory; reuse one to resume")
    p.add_argument(
        "--runs-dir", type=Path, default=base.DATA_DIR / "user" / "runs", help=argparse.SUPPRESS
    )
    p.add_argument("--limit", type=int, help="Only process this many not-yet-done chunks")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--temperature", type=float, help="openai-compatible only")
    p.add_argument("--base-url", help="openai-compatible: e.g. http://localhost:11434/v1")
    p.add_argument("--fake-script", help="fake: JSON list of replies ({source} = the chunk)")
    p.set_defaults(handler=_run)

    p = rsub.add_parser(
        "sections", help="Split chapters into sections and score them against the budget"
    )
    p.add_argument("book", help="Book slug under the private repo's books/")
    p.add_argument("--chapter", type=int, action="append", help="Chapter index (repeatable)")
    p.add_argument("--section-eojeol", type=int, default=DEFAULT_SECTION_EOJEOL)
    p.add_argument("--top", type=int, default=12, help="Hardest words shown per section")
    p.add_argument("--lexicon", type=Path, default=base.DEFAULT_LEXICON)
    model_arguments(p)
    p.add_argument("--private-repo", type=Path, default=base.DATA_DIR / "external")
    p.set_defaults(handler=_sections)

    p = rsub.add_parser("report", help="Summarise and compare run directories")
    p.add_argument("run_dirs", nargs="+", type=Path, metavar="RUN_DIR")
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_report)
