"""A section's preparation, made ahead and kept in the run directory.

The preparation of a section (`loop.prepare_section`: the fact checks written, checked on the
source and audited; the quiz written, repaired and filtered) reads only the source section and
the names of the book, so the writer of section k can make it for section k+1 while it retells
section k (`cli._next_section`); the writer of k+1 then starts at its draft.

    <run>/prepared/<section id>.json
        section_id, fingerprint, cost_usd, made, and the preparation's parts (`Preparation`)

The fingerprint is what made the preparation: the settings of the roles it called, the digests
of their prompts and reply schemas, the numbers that shape the questions, and the book's names
the quiz filter masks. A stored preparation is used only when its fingerprint equals the
current one; otherwise the section prepares itself and the file is overwritten. A file that
does not parse or lacks a field raises. Files are written atomically and kept after use.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from leveler.stored import write_whole

from . import prompts, questions
from .option_lengths import ANSWER_LENGTH_MARGIN, ANSWER_LENGTH_RATIO
from .questions import FactAudit, FilteredQuiz, Graded, OptionRepair
from .roles import (
    ANSWERER,
    CHECKER,
    FACT_AUDITOR,
    FACT_WRITER,
    QUIZ_FILTER,
    QUIZ_WRITER,
    RoleSettings,
    roles_with,
)
from .sections import Section

PREPARED_DIR = "prepared"

# The roles `prepare_section` calls, and the prompts and reply schemas it sends them.
PREPARATION_ROLES = (FACT_WRITER, CHECKER, FACT_AUDITOR, QUIZ_WRITER, QUIZ_FILTER, ANSWERER)
PREPARATION_PROMPTS = {
    "facts": prompts.FACTS_SYSTEM,
    "facts_schema": prompts.FACTS_SCHEMA,
    "facts_audit": prompts.FACTS_AUDIT_SYSTEM,
    "facts_audit_schema": prompts.FACTS_AUDIT_SCHEMA,
    "quiz": prompts.QUIZ_SYSTEM,
    "quiz_schema": prompts.QUIZ_SCHEMA,
    "quiz_options": prompts.QUIZ_OPTIONS_SYSTEM,
    "quiz_options_schema": prompts.QUIZ_OPTIONS_SCHEMA,
    "answer_from_text": prompts.ANSWER_FROM_TEXT_SYSTEM,
    "answer_blind": prompts.ANSWER_BLIND_SYSTEM,
    "answers_schema": prompts.ANSWERS_SCHEMA,
}


class PreparationFileError(ValueError):
    """A stored preparation that does not parse or lacks a field."""


@dataclass
class Preparation:
    """What `prepare_section` returns, with what it cost."""

    facts_written: list[Graded]  # the checker's answers from the source
    # per fact written: its audit, None for a fact the checker got wrong on the source
    fact_audits: list[FactAudit | None]
    quiz_names: list[str]  # the names as the quiz writer spelled them
    option_repair: OptionRepair
    quiz_written: FilteredQuiz  # the quiz after the option repair, as the filters saw it
    cost_usd: float  # what its calls cost when made

    @property
    def facts(self) -> list:
        """The fact checks the retelling is held to: checked on the source and not faulted."""
        return [
            g.question
            for g, audit in zip(self.facts_written, self.fact_audits, strict=True)
            if audit is not None and audit.keeps_fact
        ]

    @property
    def quiz(self) -> list:
        """The questions kept for the reader."""
        return self.quiz_written.kept[: questions.QUIZ_KEPT]

    def to_json(self) -> dict:
        return {
            "facts_written": [g.to_json() for g in self.facts_written],
            "fact_audits": [None if a is None else a.to_json() for a in self.fact_audits],
            "quiz_names": self.quiz_names,
            "option_repair": self.option_repair.to_json(),
            "quiz_written": self.quiz_written.to_json(),
            "cost_usd": self.cost_usd,
        }

    @classmethod
    def from_json(cls, data: dict) -> Preparation:
        return cls(
            [Graded.from_json(g) for g in data["facts_written"]],
            [None if a is None else FactAudit.from_json(a) for a in data["fact_audits"]],
            list(data["quiz_names"]),
            OptionRepair.from_json(data["option_repair"]),
            FilteredQuiz.from_json(data["quiz_written"]),
            float(data["cost_usd"]),
        )


def fingerprint(roles: dict[str, RoleSettings], names: Collection[str]) -> dict:
    """What a preparation is made by (see the module docstring), as it reads back from JSON."""
    return {
        "roles": {role: asdict(roles[role]) for role in PREPARATION_ROLES},
        "prompts": {
            key: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]
            for key, value in PREPARATION_PROMPTS.items()
        },
        "numbers": {
            "eojeol_per_fact": questions.EOJEOL_PER_FACT,
            "quiz_written": questions.QUIZ_WRITTEN,
            "answer_length_ratio": ANSWER_LENGTH_RATIO,
            "answer_length_margin": ANSWER_LENGTH_MARGIN,
        },
        "names": list(names),
    }


def current_fingerprint(names: Collection[str]) -> dict:
    """The fingerprint the writer's preparation of a section has now: the default roles, and
    `names`, the book's names up to the section's chapter (`glossary.reader.names_up_to`)."""
    return fingerprint(roles_with({}), names)


def preparation_path(directory: Path, section: Section) -> Path:
    return directory / f"{section.id}.json"


def store_preparation(
    directory: Path, section: Section, current: dict, preparation: Preparation
) -> Path:
    """Write the preparation whole (`stored.write_whole`), replacing a file of an older
    fingerprint."""
    path = preparation_path(directory, section)
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "section_id": section.id,
        "fingerprint": current,
        "made": datetime.now(UTC).isoformat(timespec="seconds"),
        **preparation.to_json(),
    }
    write_whole(path, json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    return path


def load_preparation(directory: Path, section: Section, current: dict) -> Preparation | None:
    """The stored preparation of `section`, None when there is none or it was made with another
    fingerprint; raises `PreparationFileError` for a file that does not parse or lacks a field."""
    path = preparation_path(directory, section)
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["section_id"] != section.id:
            raise PreparationFileError(f"{path} holds the preparation of {record['section_id']}")
        if record["fingerprint"] != current:
            return None
        return Preparation.from_json(record)
    except PreparationFileError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise PreparationFileError(f"{path} is malformed: {error!r}") from error
