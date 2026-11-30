"""Human-readable and JSON rendering. No logic beyond formatting."""

from __future__ import annotations

import unicodedata
from dataclasses import asdict

from . import tags
from .analyser import Analyser
from .lexicon.table import Resolved
from .scorer import FitPoint, KnownModel, Score, UnitStat


def width(s: str) -> int:
    """Terminal width: Hangul and other wide characters take two columns."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def pad(s: str, n: int) -> str:
    return s + " " * max(n - width(s), 0)


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


def _rank(rank: int | None, source: str | None) -> str:
    return f"{rank} ({source})" if rank is not None else "-"


# --- explain ---------------------------------------------------------------


def explain_rows(text: str, resolved: list[Resolved], model: KnownModel) -> list[dict]:
    words = Analyser.words(text)
    rows = []
    for r in resolved:
        u = r.unit
        if u.category == tags.CONTENT:
            known = "known" if model(r.entry) >= 0.5 else "UNKNOWN"
        elif u.category == tags.GRAMMAR:
            known = "assumed"
        elif u.category == tags.PROPER:
            known = "excluded"
        else:
            known = "-"
        rows.append(
            {
                "word": words[u.word] if u.word < len(words) else "",
                "word_index": u.word,
                "morphemes": u.morph_str,
                "candidates": [f"{lemma}/{pos}" for lemma, pos in u.candidates],
                "unit": r.lemma,
                "pos": r.pos,
                "category": u.category,
                "rank": r.rank,
                "rank_source": r.entry.rank_source if r.entry else None,
                "match": r.match,
                "known": known,
            }
        )
    return rows


def format_explain(text: str, rows: list[dict]) -> str:
    out = [text.strip(), ""]
    cols = [
        max([width(r["morphemes"]) for r in rows] + [9]),
        max([width(r["unit"]) for r in rows] + [4]),
    ]
    out.append(
        f"    {pad('morphemes', cols[0])}  {pad('unit', cols[1])}  {'pos':6} "
        f"{'category':8}  {'rank (source)':16} {'match':9}  known"
    )
    last = None
    for r in rows:
        if r["word_index"] != last:
            out.append(f"[{r['word_index'] + 1}] {r['word']}")
            last = r["word_index"]
        rank = _rank(r["rank"], r["rank_source"])
        alt = ""
        if len(r["candidates"]) > 1:
            alt = "   candidates: " + ", ".join(r["candidates"])
        out.append(
            f"    {pad(r['morphemes'], cols[0])}  {pad(r['unit'], cols[1])}  {r['pos']:6} "
            f"{r['category']:8}  {rank:16} {r['match']:9}  {r['known']}{alt}"
        )
    return "\n".join(out)


# --- score -----------------------------------------------------------------


def _stat_lines(stats: list[UnitStat], limit: int | None) -> list[str]:
    shown = stats if limit is None else stats[:limit]
    lw = max([width(s.lemma) for s in shown] + [4])
    lines = [f"  {'count':>5}  {pad('unit', lw)}  {'pos':6} {'rank (source)':16} match"]
    for s in shown:
        lines.append(
            f"  {s.count:>5}  {pad(s.lemma, lw)}  {s.pos:6} "
            f"{_rank(s.rank, s.rank_source):16} {s.match}"
        )
    if len(shown) < len(stats):
        lines.append(f"  ... {len(stats) - len(shown)} more (use --top 0 for all)")
    return lines


def format_score(s: Score, header: str, limit: int | None) -> str:
    cats = ", ".join(f"{c} {n}" for c, n in s.category_tokens.items())
    out = [
        header,
        f"tokens by category: {cats}",
        f"content tokens: {s.content_tokens}   distinct content units: {s.content_types}",
        f"token coverage: {_pct(s.token_coverage)}   type coverage: {_pct(s.type_coverage)}",
        "",
        f"unknown units ({len(s.unknown)}), most frequent first:",
        *_stat_lines(s.unknown, limit),
        "",
        f"out-of-lexicon units ({len(s.out_of_lexicon)}):",
        *_stat_lines(s.out_of_lexicon, limit),
        "",
        f"proper nouns ({len(s.proper)}); rank shown when the lemma is also in the lexicon:",
        *_stat_lines(s.proper, limit),
    ]
    return "\n".join(out)


def score_json(s: Score) -> dict:
    d = asdict(s)
    d["token_coverage"] = s.token_coverage
    d["type_coverage"] = s.type_coverage
    return d


# --- fit -------------------------------------------------------------------


def format_fit(points: list[FitPoint], header: str) -> str:
    out = [header, f"  {'N':>6}  {'token cov':>9}  {'type cov':>8}  {'unknown types':>13}"]
    for p in points:
        out.append(
            f"  {p.n:>6}  {_pct(p.token_coverage):>9}  {_pct(p.type_coverage):>8}  "
            f"{p.unknown_types:>13}"
        )
    return "\n".join(out)


def fit_json(points: list[FitPoint]) -> list[dict]:
    return [asdict(p) for p in points]


# --- vocabtest ---------------------------------------------------------------


def _interval(d: dict, key: str) -> str:
    lo, hi = d[f"{key}_90"]
    return f"{d[key]:,.0f} (90%: {lo:,.0f}-{hi:,.0f})"


def format_vocabtest(r: dict) -> str:
    """Results of `vocabtest.session.results_view`."""
    out = [
        f"{r['sessions']} sessions: {r['words']} words, {r['pseudos']} pseudowords, "
        f"{r['meanings']} meaning checks",
        f"curve: P(know) = sigmoid({r['fit']['a']:.2f} * ({r['fit']['theta']:.2f} - ln rank))",
        "",
        "raw (every 'know' taken at face value):",
        f"  50% rank                     {_interval(r['raw'], 'rank50')}",
        f"  known words in top 30k ranks {_interval(r['raw'], 'known')}",
    ]
    fa, adj = r["false_alarm_rate"], r["adjusted"]
    if fa is None:
        out.append("no pseudowords answered: no false-alarm rate")
    else:
        out.append(f"false alarms: 'know' on {100 * fa:.0f}% of {r['pseudos']} pseudowords")
    if adj:
        out += [
            "adjusted for false alarms:",
            f"  50% rank                     {_interval(adj, 'rank50')}",
            f"  known words in top 30k ranks {_interval(adj, 'known')}",
        ]
    if r["meaning_accuracy"] is not None:
        out.append(f"meaning checks: {100 * r['meaning_accuracy']:.0f}% of {r['meanings']} correct")
    return "\n".join(out)
