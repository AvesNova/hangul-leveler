"""Synthetic page snapshots for reading events in tests."""

import re

from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import ResolvedSpan


def page_snapshot_fields(lemmas: dict[str, str], analysis_version: str = "test") -> dict:
    """The page-showed fields of a "shown" event whose words are `lemmas`, space-separated.

    The page is a single paragraph, so the window is the whole context."""
    context_text = " ".join(lemmas.values())
    spans = {}
    offset = 0
    for word, lemma in lemmas.items():
        spans[word] = (offset, offset + len(lemma))
        offset += len(lemma) + 1
    return {
        "context_text": context_text,
        "page_window": (0, len(context_text)),
        "spans": spans,
        "surfaces": dict(lemmas),
        "lemmas": dict(lemmas),
        "kinds": dict.fromkeys(lemmas, "content"),
        "tappable_kinds": ["content"],
        "analysis_version": analysis_version,
    }


def word_per_token_resolver(shown: ReadingEvent) -> list[ResolvedSpan]:
    """A fake page resolver: every space-separated token of the shown page's context is a
    content word, its own lemma and the word spelled so."""
    return [
        ResolvedSpan.unresolved(match.start(), match.end(), match.group())
        for match in re.finditer(r"\S+", shown.context_text)
    ]
