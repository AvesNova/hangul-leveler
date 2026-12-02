"""Inventory and per-sentence views of grammar matches, as plain data
(JSON-ready dicts) plus text formatters for the CLI."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from leveler.text import tags
from leveler.text.grammar.kimchi import KimchiRanks
from leveler.text.grammar.matcher import Match, Sentence
from leveler.text.grammar.patterns import normalise_form

LEVELS = (1, 2, 3, 4, 5, 6)


def _snippet(sentence: Sentence, m: Match, width: int = 28) -> str:
    """The sentence around the match, with the matched stretch in [brackets]."""
    s, a, b = sentence.text, m.start - sentence.start, m.end - sentence.start
    left, right = s[max(0, a - width) : a], s[b : b + width]
    pre = "…" if a > width else ""
    post = "…" if len(s) - b > width else ""
    return f"{pre}{left}[{s[a:b]}]{right}{post}".replace("\n", " ")


def unmatched_grammar(sentences: Iterable[Sentence]) -> Counter:
    """Grammar-category morphemes (particles, endings, auxiliaries, bound
    nouns, affixes) that no pattern covered: what the pattern set still lacks."""
    out: Counter = Counter()
    for s in sentences:
        covered = {i for m in s.matches for i in m.indices}
        for i, morph in enumerate(s.morphs):
            if i not in covered and tags.category(morph.tag) == tags.GRAMMAR:
                out[f"{normalise_form(morph.form)}/{tags.base_tag(morph.tag)}"] += 1
    return out


def inventory(sentences: list[Sentence], ranks: KimchiRanks | None = None) -> dict:
    rows: dict[str, dict] = {}
    for s in sentences:
        for m in s.matches:
            p = m.pattern
            row = rows.get(p.id)
            if row is None:
                row = rows[p.id] = {
                    "id": p.id,
                    "form": p.form,
                    "meaning": p.meaning,
                    "kind": p.kind,
                    "level": p.level,
                    "kimchi_rank": ranks.rank(p) if ranks else None,
                    "count": 0,
                    "example": _snippet(s, m),
                }
            row["count"] += 1
    patterns = sorted(rows.values(), key=lambda r: (-r["count"], r["level"], r["id"]))
    by_level = {
        lv: {
            "patterns": sum(1 for r in patterns if r["level"] == lv),
            "matches": sum(r["count"] for r in patterns if r["level"] == lv),
        }
        for lv in LEVELS
    }
    missing = unmatched_grammar(sentences)
    grammar_morphs = sum(
        1 for s in sentences for m in s.morphs if tags.category(m.tag) == tags.GRAMMAR
    )
    return {
        "sentences": len(sentences),
        "matches": sum(r["count"] for r in patterns),
        "distinct_patterns": len(patterns),
        "by_level": by_level,
        "kimchi_ranks": bool(ranks),
        "patterns": patterns,
        "grammar_morphemes": grammar_morphs,
        "unmatched_grammar_morphemes": sum(missing.values()),
        "unmatched": [{"morph": k, "count": v} for k, v in missing.most_common()],
    }


def above_level(matches: Iterable[Match], level: int) -> list[Match]:
    """Matches whose pattern is taught above `level` (for flagging later)."""
    return [m for m in matches if m.pattern.level > level]


def explain(sentences: list[Sentence], ranks: KimchiRanks | None = None) -> list[dict]:
    out = []
    for s in sentences:
        out.append(
            {
                "sentence": s.text,
                "start": s.start,
                "morphs": [f"{normalise_form(m.form)}/{m.tag}" for m in s.morphs],
                "matches": [
                    {
                        "id": m.pattern.id,
                        "form": m.pattern.form,
                        "meaning": m.pattern.meaning,
                        "level": m.pattern.level,
                        "kimchi_rank": ranks.rank(m.pattern) if ranks else None,
                        "surface": s.text[m.start - s.start : m.end - s.start],
                        "span": [m.start, m.end],
                        "morph_span": [m.indices[0], m.indices[-1] + 1],
                        "morph_indices": list(m.indices),
                        "morphs": m.morph_str,
                    }
                    for m in s.matches
                ],
            }
        )
    return out


# --- text formatting -----------------------------------------------------------


def _width(s: str) -> int:
    """Display width: Hangul and other wide characters take two columns."""
    return sum(2 if ord(c) >= 0x1100 else 1 for c in s)


def _pad(s: str, width: int) -> str:
    return s + " " * max(width - _width(s), 0)


def _rank(r) -> str:
    return "-" if r is None else str(r)


def format_inventory(inv: dict, header: str, top: int | None = None, min_level: int = 1) -> str:
    lines = [
        header,
        f"{inv['sentences']} sentences, {inv['matches']} pattern matches, "
        f"{inv['distinct_patterns']} distinct patterns",
        "by level (author's estimate): "
        + ", ".join(
            f"L{lv} {v['patterns']} patterns / {v['matches']} uses"
            for lv, v in inv["by_level"].items()
        ),
        "",
    ]
    rows = [r for r in inv["patterns"] if r["level"] >= min_level]
    shown = rows[:top] if top else rows
    wf = max([_width(r["form"]) for r in shown] + [7])
    rank_head = "  kimchi" if inv["kimchi_ranks"] else ""
    lines.append(f"{'count':>5}  lvl{rank_head}  {_pad('pattern', wf)}  first example")
    for r in shown:
        rank = f"  {_rank(r['kimchi_rank']):>6}" if inv["kimchi_ranks"] else ""
        lines.append(
            f"{r['count']:>5}  L{r['level']} {rank}  {_pad(r['form'], wf)}  {r['example']}"
        )
    if len(shown) < len(rows):
        lines.append(f"  ... {len(rows) - len(shown)} more (use --top 0)")
    n, total = inv["unmatched_grammar_morphemes"], inv["grammar_morphemes"]
    if n:
        most = ", ".join(f"{u['morph']} {u['count']}" for u in inv["unmatched"][:12])
        lines += ["", f"grammar morphemes in no pattern: {n} of {total} ({most})"]
    return "\n".join(lines)


def format_explain(rows: list[dict], show_ranks: bool = False) -> str:
    lines = []
    for row in rows:
        lines.append(row["sentence"].replace("\n", " "))
        lines.append("  " + " ".join(row["morphs"]))
        ws = max([_width(m["surface"]) for m in row["matches"]] + [1])
        wf = max([_width(m["form"]) for m in row["matches"]] + [1])
        for m in row["matches"]:
            a, b = m["span"]
            rank = f" kimchi {_rank(m['kimchi_rank']):>3} " if show_ranks else " "
            lines.append(
                f"  {a:>4}-{b:<4} {_pad(m['surface'], ws)}  L{m['level']}{rank} "
                f"{_pad(m['form'], wf)}  {m['meaning']}  [{m['morphs']}]"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def format_coverage(cov: dict, n_patterns: int) -> str:
    lines = [
        f"{n_patterns} patterns; {len(cov['mapped'])} of {cov['items']} Kimchi grammar items "
        f"have a pattern, {len(cov['unmapped'])} do not; "
        f"{cov['patterns_without_item']} patterns have no Kimchi item",
    ]
    if cov["unknown_items"]:
        lines.append("links to items not in the Kimchi list: " + ", ".join(cov["unknown_items"]))
    if cov["unknown_patterns"]:
        lines.append("links from unknown pattern ids: " + ", ".join(cov["unknown_patterns"]))
    lines.append("unmapped items (rank item):")
    lines += [f"  {u['rank']:>4} {u['item']}" for u in cov["unmapped"]]
    return "\n".join(lines)
