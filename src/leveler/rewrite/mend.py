"""Mending quotation marks a retelling lost, in sections already written and published.

`planned.paragraphs_that_lost_quotes` finds the paragraphs that are speech in the source but
whose retelling has lost a mark. One model call per section gives those paragraphs back with
the marks put in; code only checks the reply as a whole (`reply_problem`) and takes it whole or
not at all. Code never puts a mark back itself and never picks between versions paragraph by
paragraph.

The prompt lives here, not in prompts.py: `prompts.PROMPT_VERSION` and the fingerprints of
prepared sections hash only the constants they list, so this one changes neither.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from leveler.books.glossary.calls import CostCeilingReached
from leveler.stored import append_jsonl

from .planned import paragraphs_that_lost_quotes
from .roles import REWRITER, Calls
from .run import SECTIONS_FILE, read_records

MEND_DIRECTORY = "mend-quotes"
MENDED_WHAT = "quotation marks"
MEND_ATTEMPT_KIND = "mend"
DOUBLE_QUOTES = '“”"'

MEND_SYSTEM = """\
You restore quotation marks in a Korean retelling of a section of a novel. Some paragraphs are \
speech in the source, written inside “ ”, and the retelling's paragraph has lost one or \
both marks. For each numbered paragraph you get the source paragraph and the retelling's \
paragraph.

Return each retelling paragraph with the marks “ and ” put back around exactly the \
words that are spoken aloud. Follow the source for where speech opens and closes: a speech that \
runs on into the next paragraph has no closing mark in the source either, so leave it open in \
the same way. Change nothing else: no word, space or other punctuation mark may be added, \
removed or moved. If a retelling paragraph tells the speech indirectly, with no words spoken \
aloud, return it unchanged."""

MEND_SCHEMA = {
    "type": "object",
    "properties": {
        "paragraphs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "paragraph": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["paragraph", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["paragraphs"],
    "additionalProperties": False,
}


def without_double_quotes(text: str) -> str:
    return text.translate({ord(mark): None for mark in DOUBLE_QUOTES})


def mend_message(source: Sequence[str], paragraphs: Sequence[str], lost: Sequence[int]) -> str:
    """The user message: for each lost paragraph (`lost`: indices from 0) its number from 1, the
    source paragraph and the retelling's, in tagged blocks."""
    blocks = [
        f'<paragraph number="{index + 1}">\n<source>\n{source[index]}\n</source>\n'
        f"<retelling>\n{paragraphs[index]}\n</retelling>\n</paragraph>"
        for index in lost
    ]
    return "\n\n".join(blocks)


def reply_problem(reply: object, paragraphs: Sequence[str], lost: Sequence[int]) -> str | None:
    """Why the reply as a whole is not accepted, None when it is: it must hold exactly the asked
    paragraph numbers (from 1), each once, and each text must equal the retelling's paragraph
    once every double quotation mark is removed from both."""
    entries = reply.get("paragraphs") if isinstance(reply, dict) else None
    if not isinstance(entries, list):
        return "the reply has no list of paragraphs"
    numbers = []
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("paragraph"), int)
            or not isinstance(entry.get("text"), str)
        ):
            return f"a reply entry is malformed: {entry!r}"
        numbers.append(entry["paragraph"])
    asked = [index + 1 for index in lost]
    for number in sorted(set(numbers)):
        if numbers.count(number) > 1:
            return f"paragraph {number} is given {numbers.count(number)} times"
    if set(numbers) != set(asked):
        extra = sorted(set(numbers) - set(asked))
        missing = sorted(set(asked) - set(numbers))
        return f"the reply's paragraphs differ from those asked: missing {missing}, extra {extra}"
    for entry in entries:
        old = paragraphs[entry["paragraph"] - 1]
        if without_double_quotes(entry["text"]) != without_double_quotes(old):
            return f"paragraph {entry['paragraph']} changes more than quotation marks"
    return None


def apply_reply(paragraphs: Sequence[str], reply: dict) -> list[str]:
    """The paragraphs with the reply's texts in place of the paragraphs it names; the reply
    must have passed `reply_problem`."""
    mended = list(paragraphs)
    for entry in reply["paragraphs"]:
        mended[entry["paragraph"] - 1] = entry["text"]
    return mended


def mended_record(record: dict, paragraphs: list[str], now: datetime | None = None) -> dict:
    """A copy of the section's record with `paragraphs` as its text: a new attempt of kind
    "mend" (the chosen attempt's summary, as only quotation marks changed) is chosen, and
    `mended` lists what was done. The marked paragraphs (support braces) are the new text."""
    changed = [
        i
        for i, (old, new) in enumerate(zip(record["paragraphs"], paragraphs, strict=True))
        if old != new
    ]
    chosen = record["attempts"][record["chosen"]]
    now = now or datetime.now(UTC)
    mend = {
        **chosen,
        "kind": MEND_ATTEMPT_KIND,
        "note": f"{MENDED_WHAT} put back by the mend step in paragraphs "
        f"{[i + 1 for i in changed]}; the rest is attempt {record['chosen'] + 1}'s summary",
        "paragraphs": paragraphs,
    }
    return {
        **record,
        "paragraphs": paragraphs,
        "marked_paragraphs": paragraphs,
        "attempts": [*record["attempts"], mend],
        "chosen": len(record["attempts"]),
        "mended": [
            *record.get("mended", []),
            {
                "time": now.isoformat(timespec="seconds"),
                "what": MENDED_WHAT,
                "paragraphs": changed,
                "still_without_quotes": paragraphs_that_lost_quotes(record["source"], paragraphs),
            },
        ],
    }


def candidate_ids(published_ids: Sequence[str], greatest_shown: int | None) -> list[str]:
    """The published sections the reader's device cannot hold yet: those from two after the
    greatest shown chapter (all when the book was never shown). The section right after a shown
    one is left alone because the reader fetches it ahead (reader.js), and a section's text
    must not change under a copy the device already has."""
    first = 0 if greatest_shown is None else greatest_shown + 2
    return list(published_ids[first:])


@dataclass
class MendOutcome:
    mended: list[str] = field(default_factory=list)  # section ids with a new record line
    rejected: list[str] = field(default_factory=list)  # section ids whose reply was rejected
    uncomparable: list[str] = field(default_factory=list)
    stopped: str | None = None  # the cost ceiling, when it ended the work
    still_lost: dict[str, int] = field(default_factory=dict)  # per mended section


def mend_sections(
    calls: Calls,
    run_dir: Path,
    section_ids: Sequence[str],
    list_only: bool,
    outcome: MendOutcome,
    say: Callable[[str], None] = print,
) -> None:
    """Mend each section of `section_ids`, in order, that has paragraphs without their quotation
    marks: one call each, the reply taken whole or rejected whole. With `list_only` nothing is
    called or written. Each new record is appended to the run's sections file at once, and
    `outcome` is filled as the work goes, so that a failure midway still says what was done."""
    path = run_dir / SECTIONS_FILE
    records = read_records(path)
    for section_id in section_ids:
        record = records[section_id]
        try:
            lost = paragraphs_that_lost_quotes(record["source"], record["paragraphs"])
        except ValueError as error:
            say(f"{section_id}: cannot be compared ({error})")
            outcome.uncomparable.append(section_id)
            continue
        if not lost:
            continue
        say(f"{section_id}: paragraphs {[index + 1 for index in lost]} lost quotation marks")
        if list_only:
            continue
        messages = [
            {
                "role": "user",
                "content": mend_message(record["source"], record["paragraphs"], lost),
            }
        ]
        try:
            reply = calls.json(REWRITER, MEND_SYSTEM, messages, section_id, MEND_SCHEMA)
        except CostCeilingReached as error:
            outcome.stopped = str(error)
            say(f"stopped: {error}")
            break
        problem = reply_problem(reply, record["paragraphs"], lost)
        if problem is not None:
            say(f"{section_id}: reply rejected, nothing changed: {problem}")
            outcome.rejected.append(section_id)
            continue
        paragraphs = apply_reply(record["paragraphs"], reply)
        if paragraphs == record["paragraphs"]:
            say(f"{section_id}: the reply changed nothing")
            continue
        new = mended_record(record, paragraphs)
        append_jsonl(path, new)
        outcome.mended.append(section_id)
        remaining = new["mended"][-1]["still_without_quotes"]
        outcome.still_lost[section_id] = len(remaining)
        say(
            f"{section_id}: {len(new['mended'][-1]['paragraphs'])} paragraphs mended, "
            f"{len(remaining)} still listed"
        )
