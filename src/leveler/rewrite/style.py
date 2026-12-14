"""Checks of a retelling's style that code can make, by name (`--checks`), reported to the
rewriter in a repair request like the vocabulary check's points.

  pronouns   the third-person pronouns 그 and 그녀. A Korean translation of an English novel is
             full of them, and a rewriter that stays close to the source copies them (runs of
             2026-12-14: 3.5 per 100 eojeol in the source and in a cheap rewriter's retelling,
             0.6 in a strong rewriter's), where a novel written in Korean names the person or
             leaves the subject out. Telling the rewriter so in its instructions changed
             nothing; this names the paragraphs.

Assumes a pronoun is written with a particle attached (그는, 그녀의): 그 before a space is the
determiner ("그 사람") and is not counted.
"""

from __future__ import annotations

import re

STYLE_CHECKS = ("pronouns",)
PRONOUNS_PER_100_EOJEOL = 1.0  # more than this in a retelling is reported
_PRONOUN = re.compile(
    r"(?<![가-힣])(?:그녀|그)(?:는|가|를|의|에게|에게서|도|와|만|한테|한테서|로서는)(?![가-힣])"
)


def pronoun_counts(paragraphs: list[str]) -> list[int]:
    """Uses of 그/그녀 as a pronoun in each paragraph."""
    return [len(_PRONOUN.findall(paragraph)) for paragraph in paragraphs]


def pronoun_rate(paragraphs: list[str]) -> float:
    """Uses of 그/그녀 as a pronoun per 100 eojeol."""
    eojeol = sum(len(paragraph.split()) for paragraph in paragraphs)
    return 100 * sum(pronoun_counts(paragraphs)) / max(eojeol, 1)


def style_lines(checks: tuple[str, ...], paragraphs: list[str]) -> list[str]:
    """What the named checks find in `paragraphs`, as lines of a repair request; none when
    nothing is found."""
    lines = []
    if "pronouns" in checks and pronoun_rate(paragraphs) > PRONOUNS_PER_100_EOJEOL:
        counts = pronoun_counts(paragraphs)
        where = ", ".join(f"[{n}] {count}" for n, count in enumerate(counts, 1) if count)
        lines.append(
            f"Translated-sounding pronouns: 그 and 그녀 stand for a person {sum(counts)} times "
            f"({pronoun_rate(paragraphs):.1f} per 100 eojeol; a novel written in Korean stays "
            f"under {PRONOUNS_PER_100_EOJEOL:g}). They come from the source, which is a "
            "translation. In every paragraph listed, call the person by name or leave the "
            "subject out, as Korean does, until hardly any 그 or 그녀 is left (paragraph and "
            f"how many): {where}"
        )
    return lines
