"""The names list: proper nouns and invented terms that a text may use freely.

Kiwi guesses NNP for anything it does not recognise (웹툰, 레버리지, 뷁뛇), so
its tag cannot decide what is excluded from coverage. Instead the caller
passes an explicit list for the text being scored (`--names FILE`, one term
per line, `#` starts a comment). Only those terms are excluded:

- each term is matched as a whole surface string at the start of an eojeol
  *before* Kiwi runs, and forced to one NNP token, so Kiwi cannot split an
  invented word into real ones (숨돌 -> 숨 + 돌, 잔향술 -> 잔 + 향 + 술) and every
  occurrence is treated the same way;
- particles and endings may follow it in the same eojeol (숨돌을, 민지야). If
  anything else follows (철수세미 with 철수 listed), that occurrence is not
  the name and is analysed normally;
- a listed name followed by 하다/되다 (구글하다) is a predicate and counts as
  content.

`propose` suggests a list for a human to edit: what Kiwi tags NNP, and
nouns outside the lexicon, that occur at least twice.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

ZERO_WIDTH = re.compile("[​‌‍⁠﻿­]")


def normalise(text: str) -> str:
    """NFC (decomposed Hangul would otherwise not match anything) without
    zero-width characters (which would split words invisibly)."""
    return ZERO_WIDTH.sub("", unicodedata.normalize("NFC", text))


def parse(lines: Iterable[str]) -> frozenset[str]:
    out = set()
    for line in lines:
        term = normalise(line.split("#", 1)[0]).strip()
        if term:
            out.add(term)
    return frozenset(out)


def load(path: Path) -> frozenset[str]:
    return parse(Path(path).read_text(encoding="utf-8").splitlines())


def pattern(names: Iterable[str]) -> re.Pattern | None:
    """Longest name first, only at the start of an eojeol (not after a letter)."""
    terms = sorted(set(names), key=lambda t: (-len(t), t))
    if not terms:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in terms) + ")")


def spans(line: str, pat: re.Pattern | None) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in pat.finditer(line)] if pat else []


# --- proposing a list ---------------------------------------------------------------

_NOUNS = {"NNG", "NNP"}


def propose(text: str, analyser, lexicon, min_count: int = 2) -> list[tuple[str, int, str]]:
    """(term, occurrences, reason) for every candidate name in `text`.

    The candidate in each eojeol is its leading run of nouns, joined (so an
    invented word Kiwi splits, 숨/NNG 돌/NNG, is proposed as 숨돌). It is
    proposed when Kiwi tagged it as one NNP, or when the joined form is not
    a lexicon noun."""
    from leveler.text import tags

    text = normalise(text)
    morphs = analyser.morphs(text)
    counts: Counter[str] = Counter()
    why: dict[str, str] = {}
    i = 0
    while i < len(morphs):
        run = [morphs[i]]
        while (
            tags.base_tag(run[-1].tag) in _NOUNS
            and i + len(run) < len(morphs)
            and tags.base_tag(morphs[i + len(run)].tag) in _NOUNS
            and morphs[i + len(run)].start <= run[-1].end
        ):
            run.append(morphs[i + len(run)])
        starts_word = run[0].start == 0 or not text[run[0].start - 1].isalnum()
        if starts_word and tags.base_tag(run[0].tag) in _NOUNS:
            term = "".join(m.form for m in run)
            if len(run) == 1 and tags.base_tag(run[0].tag) == "NNP":
                counts[term] += 1
                why.setdefault(term, "Kiwi: proper noun")
            elif not lexicon.has_noun(term):
                counts[term] += 1
                why.setdefault(term, "not in the lexicon")
        i += len(run)
    return sorted(
        ((t, n, why[t]) for t, n in counts.items() if n >= min_count), key=lambda x: (-x[1], x[0])
    )


def format_proposal(rows: list[tuple[str, int, str]]) -> str:
    head = [
        "# Names and invented terms for --names (one per line; '#' starts a comment).",
        "# Proposed automatically: delete every line that is an ordinary word.",
    ]
    return "\n".join(head + [f"{t}  # {n}x, {why}" for t, n, why in rows])
