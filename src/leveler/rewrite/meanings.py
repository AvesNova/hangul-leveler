"""Meanings in context: a model writes what the reader's popup shows for every unit of a chapter.

Two separate calls per chapter, so word meanings and grammar explanations can change apart:

- words: every content word, its dictionary form and the sense it has in this passage
  ("solve (a problem)", the sense only when the bare English is ambiguous);
- grammar: every particle, ending and other grammar unit, its job here; a construction spread
  over several units is explained once, on its first unit.

The model gets the passage twice: as plain text (the same for every batch), to read it
the way it reads any prose, and as numbered units grouped by sentence (dictionary form and form
as written), to know exactly which units to explain. Our analysis numbers the units, so every
answer lines up with a word id of the reader by construction. Units are asked in batches that
end on a sentence boundary; a unit a reply skips is asked again once. The calls of a round do not
depend on each other and go out together (so do the words and grammar calls of a chapter,
`write_both`); replies are merged in batch order, so the result does not depend on which arrives
first.

The result is stored per chapter as `meanings/<chapter>.<kind>.json` next to the book, keyed by
the reader's word ids and the chapter version they belong to.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from leveler.books.annotation.steps import text_sentence_spans
from leveler.books.rewritten import GRAMMAR_MEANINGS as GRAMMAR
from leveler.books.rewritten import WORD_MEANINGS as WORDS
from leveler.books.rewritten import meanings_file
from leveler.stored import write_whole
from leveler.text import tags

from .roles import Calls, RoleSettings
from .together import run_together

GLOSSER = "glosser"
DEFAULT_GLOSSER = RoleSettings(model="claude-haiku-5-5", max_tokens=32000)
BATCH_UNITS = 150  # units per call: a whole chapter's reply can pass the output limit
# The units numbered for each call: the grammar call sees the words too, as a construction can
# include one (the 수 of -(으)ㄹ 수 있다).
KINDS = {WORDS: (tags.KIND_CONTENT,), GRAMMAR: (tags.KIND_CONTENT, tags.KIND_GRAMMAR)}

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
grammar; the explanation must tell them at a glance what the grammar does in this sentence.

The units of the passage are numbered, words included; grammar pieces are marked [grammar]. \
Explain every grammar piece, each in exactly one entry:
- A piece that works on its own gets an entry of its own: numbers [its number], `form` as a \
grammar reference names it ("을/를", "-았/었-", "-는데"), `meaning` its job here in a few \
words ("object marker", "past tense", "background: and/but").
- Pieces that together form one construction get one entry: `numbers` lists all of its \
pieces, including any word that belongs to it, `form` names the whole construction, \
`meaning` says what it means here. For example -(으)ㄹ 수 있다 "can", -고 있다 "-ing (in \
progress)", -기도 전에 "even before". Only group pieces a learner would look up as one \
grammar point; a particle that adds its own meaning (도 "even", 만 "only") is part of the \
construction only when the construction includes it, as in -기도 전에.

Give the job the grammar has in this sentence, not a list of everything it can do.

Reply in JSON: `explanations`, in reading order."""

GRAMMAR_SCHEMA = {
    "type": "object",
    "properties": {
        "explanations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "numbers": {"type": "array", "items": {"type": "integer"}},
                    "form": {"type": "string"},
                    "meaning": {"type": "string"},
                },
                "required": ["numbers", "form", "meaning"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["explanations"],
    "additionalProperties": False,
}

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

PROMPT_VERSION = hashlib.sha256(
    json.dumps([WORDS_SYSTEM, GRAMMAR_SYSTEM, SCHEMA, GRAMMAR_SCHEMA]).encode()
).hexdigest()[:12]


@dataclass(frozen=True)
class Item:
    number: int
    word_id: str  # the reader's id: "<block>:<start>"
    lemma: str
    surface: str
    sentence: int
    grammar: bool = False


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
            grammar = unit.kind == tags.KIND_GRAMMAR
            items.append(
                Item(
                    len(items) + 1,
                    word_id,
                    unit.resolved.lemma,
                    surface,
                    sentence + index + 1,
                    grammar,
                )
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
        mark = " [grammar]" if item.grammar else ""
        lines.append(f"  {item.number}. {item.lemma} ({item.surface}){mark}")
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


def _replies(
    calls: Calls,
    system: str,
    schema: dict,
    paragraphs: list[str],
    chunks: list[list[Item]],
    label: str,
) -> list[dict]:
    """The reply to every chunk, in chunk order, all asked at once. The passage is sent without
    a `cache_control` marker: with every chunk in flight together no call can read another's
    cache, so the marker would only add the cache-write surcharge."""
    passage = {"type": "text", "text": passage_text(paragraphs)}

    def ask(chunk: list[Item]) -> dict:
        content = [passage, {"type": "text", "text": units_text(paragraphs, chunk)}]
        return calls.json(GLOSSER, system, [{"role": "user", "content": content}], label, schema)

    return run_together([lambda chunk=chunk: ask(chunk) for chunk in chunks])


def write_meanings(calls: Calls, paragraphs: list[str], units: dict, label: str) -> dict[str, dict]:
    """word id -> {lemma, surface, meaning} for every content word, asked in batches with the
    whole passage in front, the batches of a round at once; one retry round for the units the
    replies skipped. A unit still without a meaning is left out."""
    items = numbered_items(paragraphs, units, WORDS)
    meanings: dict[int, str] = {}
    pending = items
    for _ in range(2):
        chunks = batches(pending)
        replies = _replies(calls, WORDS_SYSTEM, SCHEMA, paragraphs, chunks, label)
        for chunk, reply in zip(chunks, replies, strict=True):
            numbers = {item.number for item in chunk}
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


def write_grammar(calls: Calls, paragraphs: list[str], units: dict, label: str) -> dict[str, dict]:
    """grammar word id -> {lemma, surface, form, meaning, group} for every grammar unit: `group`
    lists the word ids of its construction in reading order (just its own for a piece on its
    own), and every piece of a construction carries the construction's form and meaning. Asked
    in batches like the words; one retry round for grammar pieces no entry covered."""
    items = numbered_items(paragraphs, units, GRAMMAR)
    by_number = {item.number: item for item in items}
    found: dict[int, dict] = {}
    pending = [item for item in items if item.grammar]
    for _ in range(2):
        chunks = batches(_with_sentences(items, pending))
        replies = _replies(calls, GRAMMAR_SYSTEM, GRAMMAR_SCHEMA, paragraphs, chunks, label)
        for chunk, reply in zip(chunks, replies, strict=True):
            numbers = {item.number for item in chunk}
            for entry in reply["explanations"]:
                pieces = sorted({n for n in entry["numbers"] if n in numbers})
                fresh = [n for n in pieces if by_number[n].grammar and n not in found]
                if not fresh or not entry["meaning"].strip():
                    continue
                group = [by_number[n].word_id for n in pieces]
                for number in fresh:
                    found[number] = {
                        "form": entry["form"].strip(),
                        "meaning": entry["meaning"].strip(),
                        "group": group,
                    }
        pending = [item for item in items if item.grammar and item.number not in found]
        if not pending:
            break
    return {
        item.word_id: {"lemma": item.lemma, "surface": item.surface, **found[item.number]}
        for item in items
        if item.number in found
    }


def write_both(
    calls: Calls, paragraphs: list[str], units: dict, label: str, kinds: list[str]
) -> dict[str, dict[str, dict]]:
    """kind -> meanings for each of `kinds`, the kinds written at the same time (the words'
    calls and the grammar's use only the passage and their own units, never each other's
    replies)."""
    writers = {WORDS: write_meanings, GRAMMAR: write_grammar}
    results = run_together(
        [
            lambda kind=kind: writers[kind](calls, paragraphs, units, f"{label}/{kind}")
            for kind in kinds
        ]
    )
    return dict(zip(kinds, results, strict=True))


def _with_sentences(items: list[Item], pending: list[Item]) -> list[Item]:
    """Every unit of the sentences that hold a pending piece: a construction's words come
    along."""
    sentences = {item.sentence for item in pending}
    return [item for item in items if item.sentence in sentences]


def save_meanings(
    directory: Path, chapter: int, kind: str, version: str, model: str, meanings: dict
) -> Path:
    path = meanings_file(directory, chapter, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "chapter_version": version,
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "meanings": meanings,
    }
    write_whole(path, json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    return path
