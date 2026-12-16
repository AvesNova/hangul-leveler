"""Tap statistics of the raw reading log.

Per kind: counts what the learner tapped by the kind each occurrence had when the page was
shown (content, grammar, title, name), the share of undone taps (undo / taps: a mis-tap proxy)
and the tap rate (taps per occurrence shown). Taps converted from old attachment taps are their
own row: their tapped unit is unknown.

Per chapter (a section, in a rewritten book): every interruption of reading, that is every tap
event, split by what it turned out to be (`Interruptions`). Counted taps are the ones the
learner model counts as taps; the other interruptions cost the reader a stop all the same.

Taps on a page view with no shown event are skipped. Nothing here feeds the learner model.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields

from leveler.learner.reading_events import ReadingEvent
from leveler.text.tags import KIND_CONTENT, TAPPABLE_KINDS

ATTACHMENT = "attachment (converted)"


@dataclass(frozen=True)
class KindTaps:
    kind: str
    shown: int  # occurrences of this kind on viewed pages
    taps: int
    undos: int  # undone lookups of those taps

    @property
    def tap_rate(self) -> float | None:
        return self.taps / self.shown if self.shown else None

    @property
    def undo_rate(self) -> float | None:
        return self.undos / self.taps if self.taps else None


def reading_tap_summary(events: Iterable[ReadingEvent]) -> list[KindTaps]:
    """One row per tappable kind (title taps are their own row), then converted attachment taps."""
    events = list(events)
    kinds_by_view = {e.page_view: e.kinds for e in events if e.kind == "shown"}
    shown: Counter[str] = Counter()
    taps: Counter[str] = Counter()
    undos: Counter[str] = Counter()
    for event in events:
        if event.kind == "shown":
            shown.update(event.kinds.values())
        elif event.kind in {"tap", "undo"}:
            if not event.attachment_tap and event.page_view not in kinds_by_view:
                continue  # its page's shown event was refused, so the tapped kind is unknown
            kind = (
                ATTACHMENT if event.attachment_tap else kinds_by_view[event.page_view][event.word]
            )
            (taps if event.kind == "tap" else undos)[kind] += 1
    rows = [KindTaps(kind, shown[kind], taps[kind], undos[kind]) for kind in TAPPABLE_KINDS]
    if taps[ATTACHMENT]:
        rows.append(KindTaps(ATTACHMENT, 0, taps[ATTACHMENT], undos[ATTACHMENT]))
    return rows


def format_tap_summary(rows: list[KindTaps]) -> str:
    lines = [
        "| Kind | Shown | Taps | Tap rate | Undone | Undo rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        rate = "" if row.tap_rate is None else f"{row.tap_rate:.3f}"
        undo = "" if row.undo_rate is None else f"{row.undo_rate:.3f}"
        lines.append(f"| {row.kind} | {row.shown} | {row.taps} | {rate} | {row.undos} | {undo} |")
    return "\n".join(lines)


@dataclass(frozen=True)
class Interruptions:
    """The tap events of one chapter of a book, by what each turned out to be. The first tap on
    a content occurrence is classified by the reader's last action on it (tap, check, undo);
    every later tap on the same occurrence is a repeat, whatever its kind."""

    book: str
    chapter: int
    eojeol: int | None  # of the chapter's text, for the rates; None when unknown
    counted_taps: int  # content words left tapped: the learner model's tap outcome (lookups)
    checks: int  # content words marked "just checking": the learner model's check outcome
    undone: int  # content words whose tap was undone (a misclick, scored as no tap)
    grammar_taps: int  # first taps on grammar units, or converted attachment taps
    name_taps: int  # first taps on names and titles
    repeat_taps: int  # taps on an occurrence already tapped before

    @property
    def total(self) -> int:
        """Every tap event: each one stopped the reading."""
        return (
            self.counted_taps
            + self.checks
            + self.undone
            + self.grammar_taps
            + self.name_taps
            + self.repeat_taps
        )

    def per_100_eojeol(self, count: int) -> float | None:
        return 100 * count / self.eojeol if self.eojeol else None


INTERRUPTION_COUNTS = [
    f.name for f in fields(Interruptions) if f.name not in ("book", "chapter", "eojeol")
]


def interruptions(
    events: Iterable[ReadingEvent], eojeol: Mapping[tuple[str, int], int] | None = None
) -> list[Interruptions]:
    """One row per (book, chapter) with taps, in order; `eojeol` gives each chapter's length."""
    events = sorted(events, key=lambda e: e.time)
    kinds_by_view = {e.page_view: e.kinds for e in events if e.kind == "shown"}
    taps_seen: Counter[tuple] = Counter()
    first_tap_kind: dict[tuple, str] = {}
    last_action: dict[tuple, str] = {}
    repeats: Counter[tuple[str, int]] = Counter()
    for event in events:
        if event.kind not in {"tap", "undo", "check"}:
            continue
        if not event.attachment_tap and event.page_view not in kinds_by_view:
            continue  # its page's shown event was refused, so the tapped kind is unknown
        # an attachment tap was on the grammar after the word: its own occurrence
        occurrence = (event.book, event.chapter, event.version, event.word, event.attachment_tap)
        last_action[occurrence] = event.kind
        if event.kind != "tap":
            continue
        if taps_seen[occurrence]:
            repeats[(event.book, event.chapter)] += 1
        elif event.attachment_tap:
            first_tap_kind[occurrence] = ATTACHMENT
        else:
            first_tap_kind[occurrence] = kinds_by_view[event.page_view][event.word]
        taps_seen[occurrence] += 1
    counts: dict[tuple[str, int], Counter[str]] = {}
    for occurrence, kind in first_tap_kind.items():
        book, chapter = occurrence[0], occurrence[1]
        row = counts.setdefault((book, chapter), Counter())
        if kind == KIND_CONTENT:
            action = last_action[occurrence]
            row[{"tap": "counted_taps", "check": "checks", "undo": "undone"}[action]] += 1
        elif kind in ("grammar", ATTACHMENT):
            row["grammar_taps"] += 1
        else:
            row["name_taps"] += 1
    for key, repeated in repeats.items():
        counts.setdefault(key, Counter())["repeat_taps"] += repeated
    lengths = eojeol or {}
    return [
        Interruptions(
            book, chapter, lengths.get((book, chapter)), *(row[n] for n in INTERRUPTION_COUNTS)
        )
        for (book, chapter), row in sorted(counts.items())
    ]


def format_interruptions(rows: list[Interruptions]) -> str:
    """A markdown table: each count and, where the chapter's length is known, per 100 eojeol."""
    names = [*INTERRUPTION_COUNTS, "total"]
    lines = [
        "| Book | Chapter | Eojeol | " + " | ".join(n.replace("_", " ") for n in names) + " |",
        "|---|---:|---:|" + "---:|" * len(names),
    ]
    for row in rows:
        cells = []
        for name in names:
            count = row.total if name == "total" else getattr(row, name)
            rate = row.per_100_eojeol(count)
            cells.append(f"{count}" + ("" if rate is None else f" ({rate:.1f})"))
        eojeol = "" if row.eojeol is None else str(row.eojeol)
        lines.append(f"| {row.book} | {row.chapter} | {eojeol} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
