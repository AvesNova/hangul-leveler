"""Quality report for a converted book: is `book.md` clean enough to read and score?

Run on every import (`leveler books import`) and on demand over an existing book
(`leveler books check`). It resolves the book's prose (headings and tables of contents are
skipped, see `blocks.py`) and reports content tokens, how many the lexicon cannot place, the
Latin-script tokens, the tokens per match type and the most frequent unplaced words. It
*fails* (the commands exit non-zero) when:

- any HTML markup is left in the text, or a scored token looks like markup;
- the unplaced share of content tokens is above MAX_UNMATCHED_SHARE;
- Latin-script (SL) tokens, mostly stray markup or placeholder letters, are above
  MAX_LATIN_SHARE of content tokens.

The shares are only judged for books with at least MIN_TOKENS_FOR_SHARES content tokens.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from leveler.books.blocks import markup_tag_names, split_blocks, split_chapters
from leveler.text import tags
from leveler.text.resolver import Resolver

MAX_UNMATCHED_SHARE = 0.03
MAX_LATIN_SHARE = 0.01
MIN_TOKENS_FOR_SHARES = 500
TOP_UNMATCHED = 20
_MARKUP_CHARACTERS = "<>"


@dataclass
class IntakeReport:
    name: str
    chapters: int
    scored_blocks: int
    unscored_blocks: int
    content_tokens: int
    latin_tokens: int
    match_counts: Counter[str]
    unmatched: Counter[str]  # unplaced lemma -> tokens
    markup_tags: Counter[str]
    markup_like_tokens: list[str]
    problems: list[str] = field(default_factory=list)

    @property
    def unmatched_tokens(self) -> int:
        return sum(self.unmatched.values())

    @property
    def unmatched_share(self) -> float:
        return self.unmatched_tokens / self.content_tokens if self.content_tokens else 0.0

    @property
    def latin_share(self) -> float:
        return self.latin_tokens / self.content_tokens if self.content_tokens else 0.0

    def format(self) -> str:
        lines = [
            f"intake report: {self.name}",
            f"  chapters {self.chapters}; blocks scored {self.scored_blocks}, "
            f"not scored (headings, contents) {self.unscored_blocks}",
            f"  content tokens {self.content_tokens}; unmatched {self.unmatched_tokens} "
            f"({100 * self.unmatched_share:.2f}%), {len(self.unmatched)} types; "
            f"Latin-script {self.latin_tokens} ({100 * self.latin_share:.2f}%)",
            "  by match type: "
            + ", ".join(f"{k} {n}" for k, n in sorted(self.match_counts.items())),
            "  top unmatched: "
            + ", ".join(f"{w} {n}" for w, n in self.unmatched.most_common(TOP_UNMATCHED)),
        ]
        lines += [f"  FAIL: {problem}" for problem in self.problems]
        lines.append("  result: " + ("FAILED" if self.problems else "ok"))
        return "\n".join(lines)


def build_report(name: str, markdown: str, resolver: Resolver) -> IntakeReport:
    """Resolve the prose of `markdown` and judge it against the thresholds above."""
    chapters = split_chapters(markdown, name)
    scored = unscored = latin = 0
    matches: Counter[str] = Counter()
    unmatched: Counter[str] = Counter()
    markup_like: list[str] = []
    for title, body in chapters:
        for block in split_blocks(body, title):
            if block.image:
                continue  # images are never scored or counted
            if not block.scored:
                unscored += 1
                continue
            scored += 1
            for r in resolver.resolve(block.text):
                if r.unit.category != tags.CONTENT:
                    continue
                matches[r.match] += 1
                latin += r.unit.kind == "foreign"
                if r.match == "none":
                    unmatched[r.lemma] += 1
                if any(c in r.lemma for c in _MARKUP_CHARACTERS):
                    markup_like.append(r.lemma)
    report = IntakeReport(
        name,
        len(chapters),
        scored,
        unscored,
        sum(matches.values()),
        latin,
        matches,
        unmatched,
        Counter(markup_tag_names(markdown)),
        markup_like,
    )
    report.problems = _problems(report)
    return report


def _problems(report: IntakeReport) -> list[str]:
    problems = []
    if report.markup_tags:
        shown = ", ".join(f"<{t}> x{n}" for t, n in report.markup_tags.most_common(5))
        problems.append(f"HTML markup left in the text: {shown}")
    if report.markup_like_tokens:
        problems.append(f"tokens that look like markup: {report.markup_like_tokens[:5]}")
    if report.content_tokens >= MIN_TOKENS_FOR_SHARES:
        if report.unmatched_share > MAX_UNMATCHED_SHARE:
            problems.append(
                f"{100 * report.unmatched_share:.1f}% of content tokens are unmatched "
                f"(limit {100 * MAX_UNMATCHED_SHARE:.0f}%)"
            )
        if report.latin_share > MAX_LATIN_SHARE:
            problems.append(
                f"{100 * report.latin_share:.1f}% of content tokens are Latin-script "
                f"(limit {100 * MAX_LATIN_SHARE:.0f}%)"
            )
    return problems
