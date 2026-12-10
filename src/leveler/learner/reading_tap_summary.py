"""Per-kind tap statistics of the raw reading log.

Counts what the learner tapped by the kind each occurrence had when the page was shown
(content, grammar, title, name), the share of undone taps (undo / taps: a mis-tap proxy) and the
tap rate (taps per occurrence shown). Taps on a page view with no shown event are skipped. Taps
converted from old attachment taps are their own row:
their tapped unit is unknown. Nothing here feeds the learner model.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from leveler.learner.reading_events import ReadingEvent
from leveler.text.tags import TAPPABLE_KINDS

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
