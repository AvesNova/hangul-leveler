"""The quality check of a book's text at intake: is it clean enough to read and score?

Made once, when a book is added (`intake.add_book`), with the reader's analyser, and stored in
the book's record (`book.json`, under `quality`); a text that fails is refused, so the result is
acted on and not only printed. It resolves the book's prose (headings, tables of contents and
images are skipped, see `blocks.py`) and judges only what can be judged before the book has a
term list:

- HTML markup left in the text, or a scored token that looks like markup;
- Latin-script tokens, mostly stray markup or placeholder letters, above `MAX_LATIN_SHARE` of the
  content tokens;
- content tokens that match no dictionary entry above `MAX_UNMATCHED_SHARE`: text that is
  not the language the analyser reads, or is damaged.

The unmatched share is high before a term list exists, because every name and invented word is
unmatched: 0.1 to 8.3 percent on the fourteen source books stored on 2026-12-25 (Latin script: 0
to 0.4 percent). So the limit here is a tripwire far above anything seen, and says nothing about
a list: whether names are explained is judged chapter by chapter once the list is made
(`glossary/acceptance.py`). The shares are only judged for books with at least
`MIN_TOKENS_FOR_SHARES` content tokens.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from leveler.books.blocks import markup_tag_names, split_blocks, split_chapters
from leveler.text import tags
from leveler.text.resolver import Resolver

MAX_UNMATCHED_SHARE = 0.25
MAX_LATIN_SHARE = 0.01
MIN_TOKENS_FOR_SHARES = 500
TOP_UNMATCHED = 20
_NUMBERED_WORD = re.compile(r"[가-힣]+[0-9]+")
_MARKUP_CHARACTERS = "<>"

PROBLEM_MARKUP = "markup"
PROBLEM_LATIN = "latin script"
PROBLEM_UNMATCHED = "unmatched"


@dataclass
class QualityCheck:
    chapters: int
    scored_blocks: int
    unscored_blocks: int
    content_tokens: int
    latin_tokens: int
    match_counts: Counter[str]
    unmatched: Counter[str]  # unplaced lemma -> tokens
    markup_tags: Counter[str]
    markup_like_tokens: list[str]
    # words with a number directly after them (코로나19), as written: listed, never judged. A
    # footnote number the import did not recognise is among them.
    numbered_words: Counter[str]
    problems: list[tuple[str, str]] = field(default_factory=list)  # (a PROBLEM_ kind, in words)

    @property
    def unmatched_tokens(self) -> int:
        return sum(self.unmatched.values())

    @property
    def unmatched_share(self) -> float:
        return self.unmatched_tokens / self.content_tokens if self.content_tokens else 0.0

    @property
    def latin_share(self) -> float:
        return self.latin_tokens / self.content_tokens if self.content_tokens else 0.0

    def to_json(self) -> dict:
        """What the book's record keeps: the numbers, the limits they were judged by and the
        problems found (none: the text passed)."""
        return {
            "scored_blocks": self.scored_blocks,
            "unscored_blocks": self.unscored_blocks,
            "content_tokens": self.content_tokens,
            "unmatched_tokens": self.unmatched_tokens,
            "unmatched_types": len(self.unmatched),
            "top_unmatched": [list(item) for item in self.unmatched.most_common(TOP_UNMATCHED)],
            "latin_tokens": self.latin_tokens,
            "match_counts": dict(sorted(self.match_counts.items())),
            "markup_tags": dict(self.markup_tags),
            "markup_like_tokens": self.markup_like_tokens[:TOP_UNMATCHED],
            "numbered_words": [list(item) for item in self.numbered_words.most_common()],
            "limits": {
                "max_unmatched_share": MAX_UNMATCHED_SHARE,
                "max_latin_share": MAX_LATIN_SHARE,
                "min_tokens_for_shares": MIN_TOKENS_FOR_SHARES,
            },
            "problems": [message for _, message in self.problems],
        }


def check_quality(markdown: str, resolver: Resolver) -> QualityCheck:
    """Resolve the prose of `markdown` (a book's stored text) and judge it against the limits
    above. `resolver`: the reader's analyser and the lexicon, with no names."""
    chapters = split_chapters(markdown, "")
    scored = unscored = latin = 0
    matches: Counter[str] = Counter()
    unmatched: Counter[str] = Counter()
    markup_like: list[str] = []
    numbered: Counter[str] = Counter()
    for title, body in chapters:
        for block in split_blocks(body, title):
            if block.image:
                continue  # images are never scored or counted
            if not block.scored:
                unscored += 1
                continue
            scored += 1
            numbered.update(_NUMBERED_WORD.findall(block.text))
            for r in resolver.resolve(block.text):
                if r.unit.category != tags.CONTENT:
                    continue
                matches[r.match] += 1
                latin += r.unit.kind == "foreign"
                if r.match == "none":
                    unmatched[r.lemma] += 1
                if any(c in r.lemma for c in _MARKUP_CHARACTERS):
                    markup_like.append(r.lemma)
    check = QualityCheck(
        len(chapters),
        scored,
        unscored,
        sum(matches.values()),
        latin,
        matches,
        unmatched,
        Counter(markup_tag_names(markdown)),
        markup_like,
        numbered,
    )
    check.problems = _problems(check)
    return check


def _problems(check: QualityCheck) -> list[tuple[str, str]]:
    problems = []
    if check.markup_tags:
        shown = ", ".join(f"<{t}> x{n}" for t, n in check.markup_tags.most_common(5))
        problems.append((PROBLEM_MARKUP, f"HTML markup left in the text: {shown}"))
    if check.markup_like_tokens:
        problems.append(
            (PROBLEM_MARKUP, f"tokens that look like markup: {check.markup_like_tokens[:5]}")
        )
    if check.content_tokens >= MIN_TOKENS_FOR_SHARES:
        if check.latin_share > MAX_LATIN_SHARE:
            problems.append(
                (
                    PROBLEM_LATIN,
                    f"{100 * check.latin_share:.1f}% of content tokens are Latin-script "
                    f"(limit {100 * MAX_LATIN_SHARE:.0f}%)",
                )
            )
        if check.unmatched_share > MAX_UNMATCHED_SHARE:
            problems.append(
                (
                    PROBLEM_UNMATCHED,
                    f"{100 * check.unmatched_share:.1f}% of content tokens match no dictionary "
                    f"entry (limit {100 * MAX_UNMATCHED_SHARE:.0f}%)",
                )
            )
    return problems
