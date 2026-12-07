"""One-time conversion of a reading log whose page views stored only a chapter version.

Each old "shown" event is rebuilt into a self-describing one (page context and window, spans,
surfaces, lemmas and analysis version) from the chapter rendering that its version hash
identifies. Every other line is copied byte for byte. Nothing is written if any page view
cannot be reproduced exactly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from leveler.app.reader import Reader
from leveler.learner.reading_events import BOOK, ReadingEvent
from leveler.learner.reading_pages import page_snapshot


class ConversionError(Exception):
    """Some page views cannot be reproduced from the current books and analysis."""


@dataclass(frozen=True)
class ConversionReport:
    lines: int
    converted_page_views: int
    occurrences: int


def convert_reading_log(source: Path, destination: Path, reader: Reader) -> ConversionReport:
    """Write `destination` as `source` with every old page view made self-describing."""
    if source.resolve() == destination.resolve():
        raise ConversionError("The converted log must be a new file; the source is never modified")
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    output = []
    problems = []
    converted = occurrences = 0
    for number, line in enumerate(lines, start=1):
        fields = json.loads(line) if line.strip() else {}
        if fields.get("kind") != "shown" or "context_text" in fields:
            output.append(line)
            continue
        try:
            output.append(_convert_page_view(fields, reader) + "\n")
        except ValueError as error:
            problems.append(f"line {number} ({fields.get('id')}): {error}")
            continue
        converted += 1
        occurrences += len(fields["baseline"])
    if problems:
        raise ConversionError("\n".join(problems))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(output), encoding="utf-8")
    return ConversionReport(len(lines), converted, occurrences)


def _convert_page_view(fields: dict, reader: Reader) -> str:
    book, chapter = fields.get("book", BOOK), fields["chapter"]
    analysed = reader.rendered_chapter(book, chapter)
    if analysed is None:
        raise ValueError(f"chapter {chapter} of {book} is not available")
    if analysed["version"] != fields["version"]:
        raise ValueError(f"chapter version {fields['version']} cannot be reproduced")
    layout = analysed["layout"]
    if fields["end"] > len(layout.groups):
        raise ValueError("the page extends past the chapter")
    snapshot = page_snapshot(layout, fields["start"], fields["end"])
    if snapshot.spans.keys() != fields["baseline"].keys():
        raise ValueError("the page's words differ from the logged baseline")
    converted = {
        **fields,
        "context_text": snapshot.context_text,
        "page_window": snapshot.page_window,
        "spans": snapshot.spans,
        "surfaces": snapshot.surfaces,
        "lemmas": {word: analysed["words"][word].lemma for word in snapshot.spans},
        "analysis_version": reader.analysis_version,
    }
    line = json.dumps(converted, ensure_ascii=False, separators=(",", ":"))
    ReadingEvent.model_validate_json(line)
    return line
