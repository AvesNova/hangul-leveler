"""One-time conversion of an observation log from the old answer codes to the names the app shows.

Old `unsure` becomes `familiar`; old `dont_know` and the retired `looks_made_up` become `new`.
Answer values are rewritten wherever the log stores one: a vocabulary answer's `answer`, the
`choice` of its answer screen, the `last_answer` / `previous_answer` selection parameters, the
keys of the `answer_weights` selection parameter (keys that fold into one must have equal
weights) and the `old` / `new` of an answer correction. Every other field and the line order
are kept; lines without an answer value are copied byte for byte. The source is never modified.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from leveler.learner.log_annotations import FIELD_ANSWER, KIND_CORRECTION
from leveler.learner.observations import KIND_VOCABULARY_ANSWER, THREE_BUTTON_ANSWERS
from leveler.learner.quiz_types import SCREEN_ANSWER

NEW_NAME_OF = {"know": "know", "unsure": "familiar", "dont_know": "new", "looks_made_up": "new"}
ANSWER_PARAMETERS = ("last_answer", "previous_answer")
ANSWER_KEYED_PARAMETER = "answer_weights"


class ConversionError(Exception):
    """The log holds an answer value that is neither an old nor a new name."""


@dataclass(frozen=True)
class ConversionReport:
    lines: int
    changed_lines: int
    answers_by_new_name: Counter  # the `answer` field of every vocabulary answer, after conversion


def _renamed(value, where: str):
    """The new name of an answer value (None stays None)."""
    if value is None:
        return None
    if value in NEW_NAME_OF:
        return NEW_NAME_OF[value]
    if value in THREE_BUTTON_ANSWERS:
        return value
    raise ConversionError(f"{where}: unknown answer {value!r}")


def _renamed_keys(weights: dict, where: str) -> dict:
    """`weights` keyed by new answer names; answers folded into one name must agree."""
    result: dict = {}
    for answer, weight in weights.items():
        name = _renamed(answer, where)
        if result.setdefault(name, weight) != weight:
            raise ConversionError(f"{where}: answers folded into {name!r} have different weights")
    return result


def _convert_record(fields: dict, where: str) -> None:
    kind = fields.get("kind")
    if kind == KIND_VOCABULARY_ANSWER:
        fields["answer"] = _renamed(fields["answer"], where)
        for screen in (fields.get("screen_times") or {}).get("screens", []):
            if screen.get("screen") == SCREEN_ANSWER:
                screen["choice"] = _renamed(screen.get("choice"), where)
        parameters = (fields.get("selection") or {}).get("parameters", {})
        for name in ANSWER_PARAMETERS:
            if name in parameters:
                parameters[name] = _renamed(parameters[name], where)
        if ANSWER_KEYED_PARAMETER in parameters:
            parameters[ANSWER_KEYED_PARAMETER] = _renamed_keys(
                parameters[ANSWER_KEYED_PARAMETER], where
            )
    elif kind == KIND_CORRECTION and fields.get("field") == FIELD_ANSWER:
        fields["old"] = _renamed(fields["old"], where)
        fields["new"] = _renamed(fields["new"], where)


def convert_observations(source: Path, destination: Path) -> ConversionReport:
    """Write `destination` as `source` with the answer values renamed."""
    if source.resolve() == destination.resolve():
        raise ConversionError("The converted log must be a new file; the source is never modified")
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    output, changed = [], 0
    answers: Counter = Counter()
    for number, line in enumerate(lines, start=1):
        fields = json.loads(line)
        converted = json.loads(line)
        _convert_record(converted, f"line {number}")
        if fields.get("kind") == KIND_VOCABULARY_ANSWER:
            answers[converted["answer"]] += 1
        if converted != fields:
            changed += 1
            line = json.dumps(converted, ensure_ascii=False) + ("\n" if line.endswith("\n") else "")
        output.append(line)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(output), encoding="utf-8")
    return ConversionReport(len(lines), changed, answers)
