"""Measures of a retelling's style that code can take, recorded with every attempt.

  pronouns   the third-person pronouns 그 and 그녀. A Korean translation of an English novel is
             full of them, and a rewriter that stays close to the source copies them (runs of
             2026-12-14: 3.5 per 100 eojeol in the source and in a cheap rewriter's retelling,
             0.6 in a strong rewriter's), where a novel written in Korean names the person or
             leaves the subject out.

Assumes a pronoun is written with a particle attached (그는, 그녀의): 그 before a space is the
determiner ("그 사람") and is not counted.
"""

from __future__ import annotations

import re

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
