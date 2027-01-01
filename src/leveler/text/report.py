"""Human-readable and JSON rendering. No logic beyond formatting."""

from __future__ import annotations

import unicodedata
from dataclasses import asdict

from leveler.text import tags
from leveler.text.analyser import Analyser
from leveler.text.lexicon.table import Resolved
from leveler.text.scorer import Score, UnitStat, WordProbability, unit_reading_probability


def width(s: str) -> int:
    """Terminal width: Hangul and other wide characters take two columns."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def pad(s: str, n: int) -> str:
    return s + " " * max(n - width(s), 0)


def _pct(x: float | None) -> str:
    return "  n/a " if x is None else f"{100 * x:5.1f}%"


def _rank(rank: int | None, source: str | None) -> str:
    return f"{rank} ({source})" if rank is not None else "-"


def lexicon_header(identity: dict) -> list[str]:
    """One line naming the lexicon, plus its warning if it has one."""
    if identity.get("sources"):
        srcs = ", ".join(f"{n} ({s['file']})" for n, s in identity["sources"].items())
        fp = identity["fingerprint"][:12]
        line = f"lexicon: {identity['rows']} rows from {srcs}; fingerprint {fp}"
    else:
        line = f"lexicon: {identity['rows']} rows, {identity['path']}"
    out = [line]
    if identity.get("warning"):
        out.append(f"WARNING: {identity['warning']}")
    return out


# --- explain ---------------------------------------------------------------


def _known_label(r: Resolved, probability: WordProbability) -> str:
    cat = r.unit.category
    if cat == tags.CONTENT:
        if r.match == "partial":
            return "UNKNOWN (partial match)"
        return "known" if unit_reading_probability(r, probability) >= 0.5 else "UNKNOWN"
    if cat == tags.GRAMMAR:
        return "assumed"
    if cat == tags.PROPER:
        return "excluded (name)"
    return "-"


def explain_rows(text: str, resolved: list[Resolved], probability: WordProbability) -> list[dict]:
    words = Analyser.words(text)
    rows = []
    for r in resolved:
        u = r.unit
        rows.append(
            {
                "word": words[u.word] if u.word < len(words) else "",
                "word_index": u.word,
                "morphemes": u.morph_str,
                "candidates": [
                    f"{c.lemma}/{c.pos}" + (" (partial)" if c.partial else "") for c in u.candidates
                ],
                "unit": r.lemma,
                "pos": r.pos,
                "category": u.category,
                "rank": r.rank,
                "rank_source": r.entry.rank_source if r.entry else None,
                "match": r.match,
                "known": _known_label(r, probability),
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


def _validity_lines(s: Score) -> list[str]:
    v = s.validity
    kinds = ", ".join(f"{k} {n}" for k, n in v.tokens_by_kind.items() if n)
    out = [
        f"validity: {v.word_tokens} word tokens, excluded {_pct(v.excluded_share).strip()}"
        f" ({kinds or 'nothing excluded'}); partial matches {v.partial_tokens}; "
        f"one-syllable {_pct(v.one_syllable_share).strip()}; "
        f"units per eojeol {v.units_per_eojeol or 0:.2f}",
    ]
    out += [f"WARNING: {w}" for w in v.warnings]
    return out


def _per_hundred(count: float, content_tokens: int) -> str:
    return f"{100 * count / content_tokens:.1f}" if content_tokens else "-"


def format_score(s: Score, header: list[str], limit: int | None) -> str:
    cats = ", ".join(f"{c} {n}" for c, n in s.category_tokens.items())
    out = [
        *header,
        f"tokens by category: {cats}",
        f"content tokens: {s.content_tokens}   distinct content units: {s.content_types}",
        f"token coverage: {_pct(s.token_coverage)}   type coverage: {_pct(s.type_coverage)}",
        f"expected lookups: {s.expected_lookups:.1f}   "
        f"({_per_hundred(s.expected_lookups, s.content_tokens)} per 100 content tokens)",
        f"of these, lookups of names: {s.expected_name_lookups:.1f}",
        f"expected first lookups: {s.expected_first_lookups:.1f}   "
        f"({_per_hundred(s.expected_first_lookups, s.content_tokens)} per 100 content tokens)",
        *_validity_lines(s),
        "",
        f"unknown units in the lexicon ({len(s.ranked_unknown)}), most frequent first:",
        *_stat_lines(s.ranked_unknown, limit),
        "",
        f"unknown units with no usable rank ({len(s.out_of_lexicon)}): not in the lexicon,"
        " unranked, partial match, foreign script or hanja:",
        *_stat_lines(s.out_of_lexicon, limit),
        "",
        f"names ({len(s.names)}), from the names list (not in coverage):",
        *_stat_lines(s.names, limit),
    ]
    return "\n".join(out)


def score_json(s: Score, lexicon: dict | None = None) -> dict:
    d = asdict(s)
    d["expected_lookups"] = s.expected_lookups
    d["expected_first_lookups"] = s.expected_first_lookups
    d["expected_name_lookups"] = s.expected_name_lookups
    d["token_coverage"] = s.token_coverage
    d["type_coverage"] = s.type_coverage
    if lexicon is not None:
        d["lexicon"] = lexicon
    return d
