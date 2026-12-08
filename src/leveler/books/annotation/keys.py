"""Item keys (K1, N1), occurrence keys (N1.2) and term-echo comparison (docs/glossary.md
sections 6.3 and 7)."""

from __future__ import annotations

import re

from leveler.text.names import normalise

KNOWN_PREFIX = "K"
NEW_PREFIX = "N"
_OCCURRENCE_KEY = re.compile(r"^([KN]\d+)\.(\d+)$")
_WHITESPACE = re.compile(r"\s+")


def known_key(index: int) -> str:
    """K1, K2, ... for a zero-based index."""
    return f"{KNOWN_PREFIX}{index + 1}"


def new_key(index: int) -> str:
    """N1, N2, ... for a zero-based index."""
    return f"{NEW_PREFIX}{index + 1}"


def occurrence_key(item_key: str, index: int) -> str:
    """N1.1, N1.2, ... for a zero-based occurrence index."""
    return f"{item_key}.{index + 1}"


def item_of_occurrence(key: str) -> str | None:
    """The item key an occurrence key belongs to (N1.2 -> N1); None if it is not one."""
    match = _OCCURRENCE_KEY.match(key.strip()) if isinstance(key, str) else None
    return match.group(1) if match else None


def echo_form(term: object) -> str | None:
    """The echoed term as compared: NFC, zero-width characters removed, outer spaces stripped."""
    return normalise(term).strip() if isinstance(term, str) else None


def compare_echo(echoed: object, sent: str) -> str:
    """Whether an echo is "equal", "whitespace" (differs only in spaces) or "different"."""
    form = echo_form(echoed)
    if form is None:
        return "different"
    if form == normalise(sent):
        return "equal"
    if _WHITESPACE.sub("", form) == _WHITESPACE.sub("", normalise(sent)):
        return "whitespace"
    return "different"
