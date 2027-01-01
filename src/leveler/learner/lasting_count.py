"""The lasting count: how often a word was met before and passed without an opening.

For an occurrence m of a word, u is the number of earlier meetings of the distinct word, in any
book and at any distance, that passed without an opening (neither a lookup nor a "just checking").
The reading scale gets `lasting * log(1 + u)` for it (repeat_curve.py). `passed_counts` is the one
count, of the outcomes the model is fitted on and of every forecast:

    u(m) = the meetings in the text read so far that were passed
           + the uses in the text between the last place read before m and m itself

What becomes of a use in the second part is not known yet, so each counts as passed: text ahead of
the reader, and the earlier uses on the page being forecast. A word shown with an inline English
gloss counts as passed as well. Unread text that lies before the last place read was skipped and
counts for nothing.

An outcome of the log is counted as of when its page was shown (`rolling_origin.py`), so an opening
that became known only later still counts as passed there: a forecast could not have known it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from leveler.learner.event_replay import Occasion, is_opening, is_use


class MeetingsRead:
    """The meetings of each word in text that was read."""

    def __init__(self) -> None:
        self._met: Counter[str] = Counter()
        self._openings: dict[str, list[datetime]] = {}  # when each was known

    def add(self, word: str, opening_known_at: datetime | None) -> None:
        """One more meeting of `word`; None: it was not opened."""
        self._met[word] += 1
        if opening_known_at is not None:
            self._openings.setdefault(word, []).append(opening_known_at)

    def passed(self, word: str, at: datetime | None = None) -> int:
        """The meetings of `word` but those known before `at` (None: known at all) to have been
        opened."""
        openings = self._openings.get(word, ())
        known = len(openings) if at is None else sum(known_at < at for known_at in openings)
        return self._met[word] - known


def passed_counts(
    words: Sequence[str],
    read: Sequence[bool],
    passed_so_far: Callable[[str], int],
    first: int = 0,
) -> list[int]:
    """u of each occurrence from index `first` on (module docstring). `words` are a text's
    occurrences in reading order, at least from the last place read before `first`, and `read` says
    which of them were read: those are in `passed_so_far`, the count of a word over all text read,
    and are not counted again."""
    since_last_read: Counter[str] = Counter()
    counts = []
    for index, (word, was_read) in enumerate(zip(words, read, strict=True)):
        if index >= first:
            counts.append(passed_so_far(word) + since_last_read[word])
        if was_read:
            since_last_read.clear()
        else:
            since_last_read[word] += 1
    return counts


@dataclass(frozen=True)
class TextRead:
    """What was read, for the lasting count of text that was not: the meetings of each word passed
    without an opening, and the places of the content words read."""

    passed: Mapping[str, int]  # only the words met
    places: Mapping[str, Mapping[int, frozenset[int]]]  # book -> reader chapter -> page groups

    @classmethod
    def of(cls, events: Iterable[Occasion]) -> TextRead:
        """The text read that `events` tell of. A use without its place is an error."""
        meetings = MeetingsRead()
        words = set()
        places: dict[str, dict[int, set[int]]] = {}
        for event in events:
            if not is_use(event):
                continue
            if event.place is None:
                raise ValueError(f"the use of {event.word!r} in a text has no place")
            meetings.add(event.word, event.available_at if is_opening(event) else None)
            words.add(event.word)
            chapter, group = event.place
            places.setdefault(event.book, {}).setdefault(chapter, set()).add(group)
        return cls(
            {word: meetings.passed(word) for word in sorted(words)},
            {
                book: {chapter: frozenset(groups) for chapter, groups in chapters.items()}
                for book, chapters in places.items()
            },
        )

    def passed_so_far(self, word: str) -> int:
        return self.passed.get(word, 0)

    def groups(self, book: str | None, chapter: int) -> frozenset[int]:
        """The page groups of a chapter that hold a content word that was read."""
        return self.places.get(book, {}).get(chapter, frozenset())
