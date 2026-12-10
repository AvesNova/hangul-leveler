"""Meanings in context: a model writes what the reader's popup shows for every unit of a chapter.

Two separate calls per chapter, so word meanings and grammar explanations can change apart:

- words: every content word, its dictionary form and the sense it has in this passage
  ("solve (a problem)", the sense only when the bare English is ambiguous);
- grammar: every particle, ending and other grammar unit, its job here; a construction spread
  over several units is explained once, on its first unit.

The model gets the passage twice: as plain text (cached, the same for every batch), to read it
the way it reads any prose, and as numbered units grouped by sentence (dictionary form and form
as written), to know exactly which units to explain. Our analysis numbers the units, so every
answer lines up with a word id of the reader by construction. Units are asked in batches that
end on a sentence boundary; a unit a reply skips is asked again once.

The result is stored per chapter as `meanings/<chapter>.<kind>.json` next to the book, keyed by
the reader's word ids and the chapter version they belong to.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from leveler.books.annotation.steps import text_sentence_spans
from leveler.text import tags

from .roles import Calls, RoleSettings

GLOSSER = "glosser"
DEFAULT_GLOSSER = RoleSettings(model="claude-haiku-5-5", max_tokens=32000)
WORDS = "words"
GRAMMAR = "grammar"
BATCH_UNITS = 150  # units per call: a whole chapter's reply can pass the output limit
KINDS = {WORDS: (tags.KIND_CONTENT,), GRAMMAR: (tags.KIND_GRAMMAR,)}

WORDS_SYSTEM = """\
You write the meanings a learner of Korean sees when they tap a word while reading a novel. \
They know grammar well and a few thousand common words; the meaning must let them understand \
the word in this sentence at a glance.

For each numbered word, give its meaning as used here, in English:
- The dictionary form, in one to four words, as a learner's dictionary would give it: \
"solve", "embarrassed", "dawn", "take off (clothes)".
- Add the sense in brackets only when the bare English would be ambiguous or misleading: \
"solve (a problem)", "bank (of a river)". Most words need no brackets.
- The sense this word has in this sentence, not its most common sense.
- A word in a set phrase or idiom: its meaning in the phrase.
- If the listed dictionary form does not fit the word as written there (the analysis cut it \
wrongly), explain the word as written.

Reply in JSON: `meanings` lists every number once, in order, with its meaning."""

GRAMMAR_SYSTEM = """\
You write the explanations a learner of Korean sees when they tap a piece of grammar while \
reading a novel: a particle, an ending, a suffix or a grammatical word. They know common \
grammar; the explanation must tell them at a glance what this piece does in this sentence.

For each numbered piece, say in English what it does here, in a few words: "object marker", \
"past tense", "and then (sequence)", "because", "while (at the same time)", "polite ending". \
Give the job it has in this sentence, not a list of everything it can do.

Several numbered pieces can form one construction (as -(으)ㄹ 수 있다 "can", -고 있다 \
"-ing (in progress)", -아/어야 하다 "have to"). Explain the construction once, on its first \
piece, as "-(으)ㄹ 수 있다: can"; on each of its other pieces write "part of" and the \
construction: "part of -(으)ㄹ 수 있다".

Reply in JSON: `meanings` lists every number once, in order, with its explanation."""

SCHEMA = {
    "type": "object",
    "properties": {
        "meanings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"number": {"type": "integer"}, "meaning": {"type": "string"}},
                "required": ["number", "meaning"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["meanings"],
    "additionalProperties": False,
}

SYSTEMS = {WORDS: WORDS_SYSTEM, GRAMMAR: GRAMMAR_SYSTEM}
PROMPT_VERSION = hashlib.sha256(
    json.dumps([WORDS_SYSTEM, GRAMMAR_SYSTEM, SCHEMA]).encode()
).hexdigest()[:12]


@dataclass(frozen=True)
class Item:
    number: int
    word_id: str  # the reader's id: "<block>:<start>"
    lemma: str
    surface: str
    sentence: int


def numbered_items(paragraphs: list[str], units: dict, kind: str) -> list[Item]:
    """The units of `kind` (words or grammar) in reading order, numbered from 1, each with the
    number of the sentence it lies in (counted over the chapter)."""
    wanted = KINDS[kind]
    by_block: dict[int, list] = {}
    for word_id, unit in units.items():
        if unit.kind in wanted:
            by_block.setdefault(int(word_id.split(":")[0]), []).append((word_id, unit))
    items, sentence = [], 0
    for block, paragraph in enumerate(paragraphs):
        spans = text_sentence_spans(paragraph)
        for word_id, unit in sorted(by_block.get(block, []), key=lambda pair: pair[1].start):
            index = next(
                (i for i, (start, end) in enumerate(spans) if start <= unit.start < end),
                len(spans) - 1,
            )
            surface = paragraph[unit.start : unit.end]
            items.append(
                Item(len(items) + 1, word_id, unit.resolved.lemma, surface, sentence + index + 1)
            )
        sentence += len(spans)
    return items


def passage_text(paragraphs: list[str]) -> str:
    passage = "\n\n".join(p for p in paragraphs if p.strip())
    return f"<passage>\n{passage}\n</passage>"


def units_text(paragraphs: list[str], items: list[Item]) -> str:
    """The numbered units grouped under their sentences."""
    sentences = [
        paragraph[start:end].strip()
        for paragraph in paragraphs
        for start, end in text_sentence_spans(paragraph)
    ]
    lines, current = [], None
    for item in items:
        if item.sentence != current:
            current = item.sentence
            lines.append(f"Sentence {current}: {sentences[current - 1]}")
        lines.append(f"  {item.number}. {item.lemma} ({item.surface})")
    return "<units>\n" + "\n".join(lines) + "\n</units>"


def batches(items: list[Item], size: int = BATCH_UNITS) -> list[list[Item]]:
    """Consecutive runs of at most about `size` units that end on a sentence boundary (a
    sentence longer than `size` is a batch of its own)."""
    result: list[list[Item]] = []
    current: list[Item] = []
    for item in items:
        if len(current) >= size and item.sentence != current[-1].sentence:
            result.append(current)
            current = []
        current.append(item)
    if current:
        result.append(current)
    return result


def write_meanings(
    calls: Calls, paragraphs: list[str], units: dict, kind: str, label: str
) -> dict[str, dict]:
    """word id -> {lemma, surface, meaning} for every unit of `kind`, asked in batches with the
    whole passage cached in front; one retry for the units the replies skipped. A unit still
    without a meaning is left out."""
    items = numbered_items(paragraphs, units, kind)
    passage = {
        "type": "text",
        "text": passage_text(paragraphs),
        "cache_control": {"type": "ephemeral"},
    }
    meanings: dict[int, str] = {}
    pending = items
    for _ in range(2):
        for batch in batches(pending):
            content = [passage, {"type": "text", "text": units_text(paragraphs, batch)}]
            reply = calls.json(
                GLOSSER, SYSTEMS[kind], [{"role": "user", "content": content}], label, SCHEMA
            )
            numbers = {item.number for item in batch}
            for entry in reply["meanings"]:
                if entry["number"] in numbers and entry["meaning"].strip():
                    meanings.setdefault(entry["number"], entry["meaning"].strip())
        pending = [item for item in items if item.number not in meanings]
        if not pending:
            break
    return {
        item.word_id: {
            "lemma": item.lemma,
            "surface": item.surface,
            "meaning": meanings[item.number],
        }
        for item in items
        if item.number in meanings
    }


def meanings_path(directory: Path, chapter: int, kind: str) -> Path:
    return directory / f"{chapter:02d}.{kind}.json"


def save_meanings(
    directory: Path, chapter: int, kind: str, version: str, model: str, meanings: dict
) -> Path:
    path = meanings_path(directory, chapter, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "chapter_version": version,
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "meanings": meanings,
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path
