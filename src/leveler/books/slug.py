"""The folder name a book lives under: `books/<slug>/book.md`.

Lowercase ASCII words joined by hyphens. The reader serves only books with such names, so the
importer and the reader share this one rule.
"""

from __future__ import annotations

import re

_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def is_valid_slug(name: str) -> bool:
    return _SLUG.fullmatch(name) is not None
