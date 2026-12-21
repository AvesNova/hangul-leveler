"""Passages the reader flagged as odd or wrong while reading, each with an optional note.

A flag is about the text, not about the reader's vocabulary: it goes to its own log,
`reader/passage_flags.jsonl`, which the learner model never reads. One line per flag: `id`,
`time`, `book`, `chapter` (the section's index in the book), `version` (of the text shown),
`first_group` and `last_group` (the flagged eojeol, counted through the section from 0), `text`
(the flagged eojeol), `context` (the whole paragraphs they stand in) and `note`. The text is
stored with the flag so that a later retelling of the section cannot orphan it.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from leveler.learner.reading_events import BookId
from leveler.stored import append_jsonl, read_jsonl

NOTE_LENGTH = 2000  # characters; the note field in the reader holds no more


class PassageFlag(BaseModel):
    """One flagged passage, as the reader's page sends it."""

    # An unknown field means an older or newer client: refuse rather than silently drop it.
    model_config = ConfigDict(extra="forbid")

    id: UUID
    time: AwareDatetime
    book: BookId
    chapter: int = Field(ge=0)
    version: str = Field(pattern=r"^[0-9a-f]{16}$")
    first_group: int = Field(ge=0)
    last_group: int = Field(ge=0)
    text: str = Field(min_length=1)
    context: str = Field(min_length=1)
    note: str = Field(max_length=NOTE_LENGTH)

    @model_validator(mode="after")
    def validate_flag(self):
        if self.last_group < self.first_group:
            raise ValueError("A flag's last eojeol cannot come before its first")
        if self.text not in self.context:
            raise ValueError("The flagged text must be part of its context")
        return self


class PassageFlagBatch(BaseModel):
    """A client's upload. Flags are validated one by one, so one bad flag cannot block the
    client's queue: the server sets it aside instead (see `PassageFlags.record`)."""

    flags: list[dict] = Field(min_length=1, max_length=100)


class PassageFlags:
    """The log of flagged passages in one reader directory, and the flags it refused."""

    def __init__(self, directory: Path):
        self.log = directory / "passage_flags.jsonl"
        self.refused_log = directory / "refused_passage_flags.jsonl"
        self.lock = Lock()

    def record(self, flags: list[dict]) -> dict[str, int]:
        """Log each valid flag once per id; keep, byte for byte and with the reason, any flag
        that is not valid, so that no note is lost. Returns how many were saved and set aside
        (a flag sent again counts as saved)."""
        saved = set_aside = 0
        with self.lock:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            known = {record["id"] for record in read_jsonl(self.log)}
            for fields in flags:
                try:
                    flag = PassageFlag.model_validate(fields)
                except ValueError as error:  # pydantic's ValidationError is a ValueError
                    entry = {"received": datetime.now(UTC).isoformat(), "reason": str(error)}
                    append_jsonl(self.refused_log, {**entry, "flag": fields})
                    set_aside += 1
                    continue
                saved += 1
                if str(flag.id) not in known:
                    append_jsonl(self.log, json.loads(flag.model_dump_json()))
                    known.add(str(flag.id))
        if set_aside:
            print(f"set aside {set_aside} passage flags in {self.refused_log}", file=sys.stderr)
        return {"saved": saved, "set_aside": set_aside}
