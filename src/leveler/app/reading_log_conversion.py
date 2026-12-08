"""One-time conversion of a reading log to the schema where every unit is tappable.

Before this schema only content words were tappable and a page view did not record kinds, and
trailing grammar in a whitespace group (the 한테 of X한테) was an "attachment" whose tap was
logged on the preceding word with `tap_area: "attachment"`. The conversion:

- gives every page view `kinds` (all "content": only content words were tappable) and
  `tappable_kinds` (["content"]);
- turns each attachment tap into an `attachment_tap`, which the evidence does not count as a tap
  (nor as a sign the word was known) on the word it was logged on;
- removes `tap_area` from every tap.

Every other line is copied byte for byte. The source is never modified.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from leveler.learner.reading_events import ReadingEvent
from leveler.text import tags


class ConversionError(Exception):
    """The log cannot be converted."""


@dataclass(frozen=True)
class ConversionReport:
    lines: int
    converted_page_views: int
    attachment_taps: int
    word_taps_unmarked: int  # `tap_area: "word"` removed


def convert_reading_log(source: Path, destination: Path) -> ConversionReport:
    """Write `destination` as `source` in the all-units-tappable schema."""
    if source.resolve() == destination.resolve():
        raise ConversionError("The converted log must be a new file; the source is never modified")
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    output = []
    page_views = attachment_taps = word_taps = 0
    for number, line in enumerate(lines, start=1):
        fields = json.loads(line) if line.strip() else {}
        if fields.get("kind") == "shown" and "kinds" not in fields:
            if "context_text" not in fields:
                raise ConversionError(f"line {number}: the page view does not describe itself")
            fields["kinds"] = dict.fromkeys(fields["spans"], tags.KIND_CONTENT)
            fields["tappable_kinds"] = [tags.KIND_CONTENT]
            page_views += 1
        elif "tap_area" in fields:
            if fields.pop("tap_area") == "attachment":
                fields["attachment_tap"] = True
                attachment_taps += 1
            else:
                word_taps += 1
        else:
            output.append(line)
            continue
        text = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
        ReadingEvent.model_validate_json(text)
        output.append(text + "\n")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(output), encoding="utf-8")
    return ConversionReport(len(lines), page_views, attachment_taps, word_taps)
