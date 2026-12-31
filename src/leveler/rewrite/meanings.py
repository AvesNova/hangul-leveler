"""The meanings step: a model checks and explains every unit of a section that is ready to be
read, and the section's per-word record (`books/word_record.py`) is written from its answers.

Two separate calls per section, so word decisions and grammar explanations can change apart:

- words: every content word, with the dictionary form the analysis gave it. The model gives
  the sense it has in this passage ("solve (a problem)", the sense only when the bare meaning
  is ambiguous); where the dictionary has several distinct words of that form and word class
  (homonyms), they are listed under the word with letters and the model picks the one used
  here; and only where the analysis is wrong it gives the right dictionary form, says that the
  word is a name or a word invented for the text's world, or that it is a piece cut off the
  word before it;
- grammar: every particle, ending and other grammar unit, its job here; a construction spread
  over several units is explained once, on its first unit.

The model gets the passage twice: as plain text (the same for every batch), to read it
the way it reads any prose, and as numbered units grouped by sentence (dictionary form and form
as written), to know exactly which units to explain. Our analysis numbers the units, so every
answer lines up with a position of the reader by construction. Units are asked in batches that
end on a sentence boundary. Up to `ROUNDS` rounds in all: each later one asks again the units a
reply skipped or whose reply could not be read (cut off, not valid JSON), and the words
whose distinct word is still open: a word given a new dictionary form that several distinct
words share, a lettered word answered with no letter or with one it does not have, and a word
the model found none of the listed words to be while the dictionary has more words of that form
in other word classes (all of them are then listed). The calls of
a round do not depend on each other and go out together (so do the words and grammar calls of
a section); replies are merged in batch order, so the result does not depend on which arrives
first.

What the code does with the words call's answers (`recorded_units`):

- a letter settles the distinct word; without one (the model chose none, or skipped it) the
  word stays the one code alone gives, the most basic (`WordIndex.default`), and the record
  says so (`decided_by: default`): it is counted, taught and shown as that word, and the popup
  still shows the meaning the model wrote for the sentence;
- a new dictionary form is taken when the dictionary or the word list knows it, else the
  analysis stays;
- "name" or "invented" is taken for a form the dictionary does not have (a dictionary word used
  in a name stays a word: the terms list and the ambiguity pass decide those); such a unit is
  then shown and counted exactly like a listed name or invented term;
- a "part" is joined to the unit before it when they touch: one unit over both.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import NamedTuple

from leveler.books.annotation.steps import text_sentence_spans
from leveler.books.glossary.calls import CostCeilingReached
from leveler.books.word_record import (
    BY_DEFAULT,
    BY_DICTIONARY,
    BY_MODEL,
    KIND_GRAMMAR,
    KIND_INVENTED,
    KIND_NAME,
    KIND_UNKNOWN,
    KIND_WORD,
    Analysis,
    Construction,
    Languages,
    Part,
    RecordedUnit,
    SectionRecord,
)
from leveler.text import tags
from leveler.text.analyser import Candidate, Unit
from leveler.text.lexicon.krdict import dictionary_classes
from leveler.text.lexicon.table import DICTIONARY, Lexicon, Resolved
from leveler.text.lexicon.words import DictionaryEntry, DistinctWord

from .roles import Calls, ReplyCutOff, RoleSettings
from .together import run_together

GLOSSER = "glosser"
DEFAULT_GLOSSER = RoleSettings(model="claude-haiku-5-5", max_tokens=32000)
BATCH_UNITS = 150  # units per call: a whole chapter's reply can pass the output limit
ROUNDS = 3  # the most times a unit is asked
WORDS = "words"
GRAMMAR = "grammar"
# The units numbered for each call: the grammar call sees the words too, as a construction can
# include one (the 수 of -(으)ㄹ 수 있다).
KINDS = {WORDS: (tags.KIND_CONTENT,), GRAMMAR: (tags.KIND_CONTENT, tags.KIND_GRAMMAR)}
DEFAULT_LANGUAGES = Languages(book="Korean", reading="Korean", explaining="English")
CANDIDATE_DEFINITION_WORDS = 14  # words shown of the definition of each entry of a lettered word

WORDS_SYSTEM = """\
You write what a learner of {reading_language} sees when they tap a word while reading: which \
word it is and what it means in this sentence. They know grammar well and a few thousand \
common words; the meaning must let them understand the word here at a glance.

The words of the passage are numbered. Each is listed with the dictionary form our analysis \
gave it and, in brackets, the word as written. Where the dictionary has several different \
words with that dictionary form, they are listed under it with letters, each with its \
meanings and the start of its definition.

For each numbered word give:
- `meaning`: its meaning as used here, in {explaining_language}.
  - The dictionary form, in one to four words, as a learner's dictionary would give it: \
{meaning_examples}.
  - Add the sense in brackets only when the bare meaning would be ambiguous or misleading: \
{bracket_examples}. Most words need no brackets.
  - The sense this word has in this sentence, not its most common sense.
  - A word in a set phrase or idiom: its meaning in the phrase.
- `entry`: only for a word with lettered words under it: the letter of the one used here. A \
lettered word covers all of its senses and uses, also those its short description leaves out: \
pick the one the sense here belongs to. Answer "none" only when the word here is a \
different word altogether from every lettered one.
- Only when the listing is wrong for the word as it is used here, also give one or both of:
  - `dictionary_form`: the right dictionary form (the form a dictionary lists it under), \
when the analysis cut the word wrongly or took it for another word, or when the word is \
written in a nonstandard way (a typing mistake, slang, dialect, a shortened form): then the \
standard word it stands for. One word, never a phrase.
  - `kind`: "name" when it is a name (of a person, a place, a group, a thing), not an \
ordinary word; "invented" when it is a word made up for this text's own world that no \
dictionary has; "part" when it is no word of its own but a piece of the numbered word just \
before it, cut off by mistake.
  Leave both out when the listing is right, as it is for most words.

Reply in JSON: `words` lists every number once, in order."""

# The examples of the words prompt, by explaining language: a prompt can only show meanings in
# the language it asks for.
MEANING_EXAMPLES = {
    "English": {
        "meaning_examples": '"solve", "embarrassed", "dawn", "take off (clothes)"',
        "bracket_examples": '"solve (a problem)", "bank (of a river)"',
    }
}


def words_system(languages: Languages) -> str:
    """The words call's instructions for a reading in `languages`. Raises for an explaining
    language without examples."""
    if languages.explaining not in MEANING_EXAMPLES:
        raise ValueError(f"no meaning examples in {languages.explaining!r}")
    return WORDS_SYSTEM.format(
        reading_language=languages.reading,
        explaining_language=languages.explaining,
        **MEANING_EXAMPLES[languages.explaining],
    )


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

NONE_OF_THESE = "none"
REPLY_NAME, REPLY_INVENTED, REPLY_PART = "name", "invented", "part"
WORDS_SCHEMA = {
    "type": "object",
    "properties": {
        "words": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "number": {"type": "integer"},
                    "meaning": {"type": "string"},
                    "entry": {"type": "string"},  # closed for each call: `words_schema`
                    "dictionary_form": {"type": "string"},
                    "kind": {"type": "string", "enum": [REPLY_NAME, REPLY_INVENTED, REPLY_PART]},
                },
                "required": ["number", "meaning"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["words"],
    "additionalProperties": False,
}

PROMPT_VERSION = hashlib.sha256(
    json.dumps(
        [WORDS_SYSTEM, MEANING_EXAMPLES, GRAMMAR_SYSTEM, WORDS_SCHEMA, GRAMMAR_SCHEMA],
        sort_keys=True,
    ).encode()
).hexdigest()[:12]
_LETTERS = "abcdefghijklmnopqrstuvwxyz"


@dataclass(frozen=True)
class Item:
    number: int
    word_id: str  # the reader's id: "<block>:<start>"
    lemma: str
    surface: str
    sentence: int
    grammar: bool = False
    # words call: the distinct words the unit can be, lettered in the prompt when several
    candidates: tuple[DistinctWord, ...] = ()


def distinct_word_candidates(resolved: Resolved, lexicon: Lexicon) -> tuple[DistinctWord, ...]:
    """The distinct words of the dictionary a content unit can be, as far as its dictionary
    form and the analyser's exact word class tell; none for a compound and a partial match
    (the dictionary form is not the unit's own)."""
    if resolved.parts or resolved.match == "partial":
        return ()
    exact = dictionary_classes([morph.tag for morph in resolved.unit.morphs], resolved.pos)
    return lexicon.words.candidates(resolved.lemma, resolved.pos, exact)


def numbered_items(
    paragraphs: list[str], units: dict, kind: str, lexicon: Lexicon | None = None
) -> list[Item]:
    """The units of `kind` (words or grammar) in reading order, numbered from 1, each with the
    number of the sentence it lies in (counted over the chapter); with `lexicon`, each content
    unit with the distinct words it can be."""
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
            candidates = ()
            if lexicon is not None and not grammar:
                candidates = distinct_word_candidates(unit.resolved, lexicon)
            items.append(
                Item(
                    len(items) + 1,
                    word_id,
                    unit.resolved.lemma,
                    surface,
                    sentence + index + 1,
                    grammar,
                    candidates,
                )
            )
        sentence += len(spans)
    return items


def passage_text(paragraphs: list[str]) -> str:
    passage = "\n\n".join(p for p in paragraphs if p.strip())
    return f"<passage>\n{passage}\n</passage>"


def candidate_description(word: DistinctWord) -> str:
    """What the prompt says of a lettered distinct word: of each of its entries every equivalent
    and the start of the definition (an equivalent alone can be a bare transliteration)."""
    return " | ".join(_entry_description(entry) for entry in word.entries)


def _entry_description(entry: DictionaryEntry) -> str:
    described = "; ".join(entry.equivalents)
    definition = entry.definition.split()
    if definition:
        shortened = " ".join(definition[:CANDIDATE_DEFINITION_WORDS])
        described += f" — {shortened}{'…' if len(definition) > CANDIDATE_DEFINITION_WORDS else ''}"
    return described


def units_text(paragraphs: list[str], items: list[Item]) -> str:
    """The numbered units grouped under their sentences; a word that can be several distinct
    words has them lettered under it."""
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
        if len(item.candidates) > 1:
            lines.extend(
                f"       {letter}) {candidate_description(word)}"
                for letter, word in zip(_LETTERS, item.candidates, strict=False)
            )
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


def _letters(item: Item) -> str:
    """The letters the unit's distinct words have in the prompt; none for a unit with one."""
    return _LETTERS[: len(item.candidates)] if len(item.candidates) > 1 else ""


def words_schema(chunk: list[Item]) -> dict:
    """The format of the reply to `chunk`: `entry` is a letter used in it or "none", and is not
    there at all when no unit is lettered. One list for the chunk, not one per word, so `_take`
    checks each answer against its own word's letters."""
    schema = deepcopy(WORDS_SCHEMA)
    properties = schema["properties"]["words"]["items"]["properties"]
    letters = max((_letters(item) for item in chunk), key=len)
    if letters:
        properties["entry"]["enum"] = [*letters, NONE_OF_THESE]
    else:
        del properties["entry"]
    return schema


def _replies(
    calls: Calls,
    system: str,
    schema_of: Callable[[list[Item]], dict],
    paragraphs: list[str],
    chunks: list[list[Item]],
    label: str,
    first_round: bool,
) -> list[dict | None]:
    """The reply to every chunk, in chunk order, all asked at once; None for one that was cut off
    or is not valid JSON, and, after the first round, for one the cost ceiling left unasked (what
    the rounds before gave is kept). The passage is sent without a `cache_control` marker: with
    every chunk in flight together no call can read another's cache, so the marker would only add
    the cache-write surcharge."""
    passage = {"type": "text", "text": passage_text(paragraphs)}

    def ask(chunk: list[Item]) -> dict | None:
        content = [passage, {"type": "text", "text": units_text(paragraphs, chunk)}]
        messages = [{"role": "user", "content": content}]
        try:
            return calls.json(GLOSSER, system, messages, label, schema_of(chunk))
        except (ReplyCutOff, json.JSONDecodeError):
            return None
        except CostCeilingReached:
            if first_round:
                raise
            return None

    return run_together([lambda chunk=chunk: ask(chunk) for chunk in chunks])


class WordAnswer(NamedTuple):
    """What the words call settled for one content unit."""

    meaning: str | None
    word: str | None  # the distinct word picked by its letter
    dictionary_form: str | None  # the corrected dictionary form, when it was taken
    kind: str | None  # name, invented or part, when it was taken


@dataclass
class _Asked:
    """One content unit through the rounds of the words call."""

    item: Item
    resolved: Resolved
    meaning: str | None = None
    word: str | None = None
    dictionary_form: str | None = None
    kind: str | None = None
    open: bool = False  # asked again in the next round for its distinct word

    @property
    def answer(self) -> WordAnswer:
        return WordAnswer(self.meaning, self.word, self.dictionary_form, self.kind)


def class_of_form(form: str, analysed_class: str, lexicon: Lexicon) -> str:
    """The coarse word class to look a corrected dictionary form up under: the analysed class
    when the form is known in it (or nowhere), else the class of its first entry."""
    classes = [entry.pos for entry in lexicon.by_lemma.get(form, ())]
    classes += [name for word in lexicon.words.words(form) for name in sorted(word.word_classes)]
    return analysed_class if analysed_class in classes or not classes else classes[0]


def corrected(units: Sequence[Resolved], form: str, lexicon: Lexicon) -> Resolved:
    """One content unit over `units` (touching units of one written word) with the dictionary
    form `form`, resolved in the lexicon again."""
    first = units[0]
    morphs = tuple(morph for unit in units for morph in unit.unit.morphs)
    candidate = Candidate(form, class_of_form(form, first.pos, lexicon))
    unit = Unit(morphs, tags.CONTENT, (candidate,), first.unit.word)
    return lexicon.resolve(unit, prefer_longest=True)


def _take(asked: _Asked, entry: dict, lexicon: Lexicon, counts: Counter, letter_only: bool) -> None:
    """Apply one reply entry to its unit (see the module's rules). With `letter_only` (the unit
    was answered before, or this is the last round) only the meaning and the letter count. An
    `entry` that was not offered for the word is never taken: it is counted, and the word is asked
    again, as one without an answer is."""
    item = asked.item
    if asked.meaning is None:
        asked.meaning = entry["meaning"].strip() or None
    letters, letter = _letters(item), entry.get("entry")
    asked.open = False
    if letter in [*letters]:
        asked.word = item.candidates[letters.index(letter)].identity
    elif letter not in (None, NONE_OF_THESE):
        counts["entry_not_offered"] += 1
    unsettled = bool(letters) and letter != NONE_OF_THESE and asked.word is None
    if letter_only:
        asked.open = unsettled
        return
    kind = entry.get("kind")
    form = entry.get("dictionary_form", "").strip()
    if kind == REPLY_PART:
        asked.kind = REPLY_PART
        asked.dictionary_form = form if form and not any(c.isspace() for c in form) else None
        return
    if kind in (REPLY_NAME, REPLY_INVENTED):
        if lexicon.word_evidence(item.lemma) == DICTIONARY:
            counts["kind_refused_dictionary_word"] += 1
        else:
            asked.kind = kind
            return
    if form and form != item.lemma:
        if any(c.isspace() for c in form) or not lexicon.is_word(form):
            counts["dictionary_form_refused"] += 1
        else:
            asked.dictionary_form = form
            asked.resolved = corrected([asked.resolved], form, lexicon)
            asked.word = None
            candidates = distinct_word_candidates(asked.resolved, lexicon)
            asked.item = replace(item, lemma=form, candidates=candidates)
            asked.open = len(candidates) > 1
            return
    if unsettled:
        asked.open = True
    elif letters and asked.word is None:
        every = lexicon.words.words(item.lemma)
        if len(every) > len(item.candidates):
            asked.item = replace(item, candidates=every)
            asked.open = True


def write_words(
    calls: Calls,
    lexicon: Lexicon,
    languages: Languages,
    paragraphs: list[str],
    units: dict,
    label: str,
) -> tuple[dict[str, WordAnswer], Counter]:
    """word id -> what the model settled for every content word (see the module's rules), and
    counts of what was refused. Asked in batches with the whole passage in front, the batches
    of a round at once; up to `ROUNDS` rounds, the later ones for the units without an answer and
    the words whose distinct word is still open."""
    system = words_system(languages)
    asked = {
        item.number: _Asked(item, units[item.word_id].resolved)
        for item in numbered_items(paragraphs, units, WORDS, lexicon)
    }
    counts: Counter = Counter()
    pending = list(asked.values())
    for round_number in range(1, ROUNDS + 1):
        chunks = batches([unit.item for unit in pending])
        replies = _replies(
            calls, system, words_schema, paragraphs, chunks, label, round_number == 1
        )
        for chunk, reply in zip(chunks, replies, strict=True):
            if reply is None:
                continue
            numbers = {item.number for item in chunk}
            seen: set[int] = set()
            for entry in reply["words"]:
                number = entry["number"]
                if number in numbers and number not in seen and entry["meaning"].strip():
                    seen.add(number)
                    unit = asked[number]
                    letter_only = unit.meaning is not None or round_number == ROUNDS
                    _take(unit, entry, lexicon, counts, letter_only)
        pending = [unit for unit in asked.values() if unit.meaning is None or unit.open]
        if not pending:
            break
    return {unit.item.word_id: unit.answer for unit in asked.values()}, counts


def write_grammar(calls: Calls, paragraphs: list[str], units: dict, label: str) -> dict[str, dict]:
    """grammar word id -> {form, meaning, group} for every grammar unit: `group` lists the word
    ids of its construction in reading order (just its own for a piece on its own), and every
    piece of a construction carries the construction's form and meaning. Asked in batches like
    the words, in up to `ROUNDS` rounds, the later ones for the pieces no entry covered."""
    items = numbered_items(paragraphs, units, GRAMMAR)
    by_number = {item.number: item for item in items}
    found: dict[int, dict] = {}
    pending = [item for item in items if item.grammar]
    for round_number in range(1, ROUNDS + 1):
        chunks = batches(_with_sentences(items, pending))
        replies = _replies(
            calls,
            GRAMMAR_SYSTEM,
            lambda _: GRAMMAR_SCHEMA,
            paragraphs,
            chunks,
            label,
            round_number == 1,
        )
        for chunk, reply in zip(chunks, replies, strict=True):
            if reply is None:
                continue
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
    return {item.word_id: found[item.number] for item in items if item.number in found}


def _with_sentences(items: list[Item], pending: list[Item]) -> list[Item]:
    """Every unit of the sentences that hold a pending piece: a construction's words come
    along."""
    sentences = {item.sentence for item in pending}
    return [item for item in items if item.sentence in sentences]


def _analysis(resolved: Resolved) -> Analysis:
    unit = resolved.unit
    morphemes = tuple((morph.form, morph.tag, morph.start, morph.end) for morph in unit.morphs)
    return Analysis(morphemes, unit.word, resolved.match, resolved.matched_from)


def _word_entry(
    form: str,
    end: int,
    resolved: Resolved,
    lexicon: Lexicon,
    decided_by: str,
    analysed_as: str | None,
    meaning: str | None,
) -> RecordedUnit:
    """The record entry of a content unit that is a distinct word of the learner."""
    known = resolved.parts or resolved.scored_entry or lexicon.words.words(resolved.lemma)
    parts = tuple(
        Part(entry.lemma, entry.pos, word)
        for entry, word in zip(resolved.parts, resolved.part_words, strict=True)
    )
    return RecordedUnit(
        end=end,
        form=form,
        kind=KIND_WORD if known else KIND_UNKNOWN,
        dictionary_form=resolved.lemma,
        word_class=resolved.pos,
        word=resolved.word,
        parts=parts,
        decided_by=decided_by,
        analysed_as=analysed_as,
        meaning=meaning,
        construction=None,
        title=False,
        gloss=None,
        description=None,
        analysis=_analysis(resolved),
    )


def _other_entry(
    form: str,
    end: int,
    resolved: Resolved,
    kind: str,
    decided_by: str,
    meaning: str | None = None,
    construction: Construction | None = None,
    gloss: str | None = None,
    description: str | None = None,
) -> RecordedUnit:
    """The record entry of a name, an invented word or a grammar unit."""
    return RecordedUnit(
        end=end,
        form=form,
        kind=kind,
        dictionary_form=resolved.lemma,
        word_class=resolved.pos,
        word=None,
        parts=(),
        decided_by=decided_by,
        analysed_as=None,
        meaning=meaning,
        construction=construction,
        title=resolved.unit.is_title,
        gloss=gloss,
        description=description,
        analysis=_analysis(resolved),
    )


def recorded_units(
    paragraphs: list[str],
    units: dict,
    lexicon: Lexicon,
    words: Mapping[str, WordAnswer],
    grammar: Mapping[str, dict],
    counts: Counter,
) -> dict[str, RecordedUnit]:
    """The record entries of a section, in reading order: its analysed `units` (word id ->
    the reader's tappable unit) with the words call's answers `words` applied by the module's
    rules and the grammar call's explanations `grammar` attached. A content unit without an
    answer (`words` has none for it) is recorded as analysed, without a meaning. `counts`
    gets what was decided, one count per position."""
    entries: dict[str, RecordedUnit] = {}
    sources: dict[str, list[Resolved]] = {}  # word id -> the analysed units it was made of
    joined: dict[str, str] = {}  # word id of a part -> the word id it was joined to
    previous: tuple[int, str] | None = None  # block and word id of the entry before
    for word_id, unit in units.items():
        block = int(word_id.split(":")[0])
        form = paragraphs[block][unit.start : unit.end]
        resolved = unit.resolved
        if unit.kind == tags.KIND_NAME:
            kind = KIND_INVENTED if unit.gloss else KIND_NAME
            entries[word_id] = _other_entry(
                form,
                unit.end,
                resolved,
                kind,
                BY_DICTIONARY,
                gloss=unit.gloss,
                description=unit.description,
            )
        elif unit.kind != tags.KIND_CONTENT:
            explained = grammar.get(word_id)
            entries[word_id] = _other_entry(
                form,
                unit.end,
                resolved,
                KIND_GRAMMAR,
                BY_DICTIONARY,
                explained["meaning"] if explained else None,
                Construction(explained["form"], tuple(explained["group"])) if explained else None,
            )
        else:
            answer = words.get(word_id, WordAnswer(None, None, None, None))
            head = previous[1] if previous is not None and previous[0] == block else None
            touches = head is not None and entries[head].end == unit.start and head in sources
            if answer.kind == REPLY_PART and touches:
                start = int(head.split(":")[1])
                whole = paragraphs[block][start : unit.end]
                made_of = [*sources[head], resolved]
                head_answer = words.get(head, WordAnswer(None, None, None, None))
                given = answer.dictionary_form or head_answer.dictionary_form
                merged = corrected(made_of, given or whole, lexicon)
                head_kind = head_answer.kind
                meaning = answer.meaning if answer.dictionary_form else entries[head].meaning
                if head_kind in (REPLY_NAME, REPLY_INVENTED):
                    entries[head] = _other_entry(
                        whole,
                        unit.end,
                        replace(merged, unit=replace(merged.unit, category=tags.PROPER)),
                        head_kind,
                        BY_MODEL,
                        meaning,
                        gloss=meaning if head_kind == REPLY_INVENTED else None,
                        description=meaning if head_kind == REPLY_NAME else None,
                    )
                else:
                    entries[head] = _word_entry(
                        whole, unit.end, merged, lexicon, BY_MODEL, sources[head][0].lemma, meaning
                    )
                sources[head] = made_of
                joined[word_id] = head
                counts["joined_to_the_word_before"] += 1
                continue
            sources[word_id] = [resolved]
            counts["content_positions"] += 1
            if len(distinct_word_candidates(resolved, lexicon)) > 1:
                counts["positions_with_several_distinct_words"] += 1
            if answer.kind in (REPLY_NAME, REPLY_INVENTED):
                proper = replace(resolved, unit=replace(resolved.unit, category=tags.PROPER))
                invented = answer.kind == REPLY_INVENTED
                entries[word_id] = _other_entry(
                    form,
                    unit.end,
                    proper,
                    answer.kind,
                    BY_MODEL,
                    answer.meaning,
                    gloss=answer.meaning if invented else None,
                    description=None if invented else answer.meaning,
                )
                counts[f"{answer.kind}_found_by_model"] += 1
            else:
                analysed_as = None
                several = len(distinct_word_candidates(resolved, lexicon)) > 1
                if answer.dictionary_form and answer.kind != REPLY_PART:
                    analysed_as = resolved.lemma
                    resolved = corrected([resolved], answer.dictionary_form, lexicon)
                    several = len(distinct_word_candidates(resolved, lexicon)) > 1
                    counts["dictionary_form_corrected"] += 1
                if answer.word is not None:
                    resolved = replace(resolved, word=answer.word)
                    decided_by = BY_MODEL
                    counts["distinct_word_chosen_by_model"] += 1
                elif several:
                    decided_by = BY_DEFAULT
                    counts["distinct_word_left_at_default"] += 1
                else:
                    decided_by = BY_MODEL if analysed_as else BY_DICTIONARY
                if answer.meaning is None:
                    counts["word_without_meaning"] += 1
                entries[word_id] = _word_entry(
                    form, unit.end, resolved, lexicon, decided_by, analysed_as, answer.meaning
                )
        previous = (block, word_id)
    for word_id, entry in entries.items():
        if entry.construction is not None:
            point = entry.construction
            group = tuple(dict.fromkeys(joined.get(member, member) for member in point.group))
            entries[word_id] = replace(entry, construction=Construction(point.form, group))
    return entries


def write_section_record(
    calls: Calls,
    lexicon: Lexicon,
    languages: Languages,
    text_version: str,
    paragraphs: list[str],
    units: dict,
    label: str,
    kinds: Sequence[str] = (WORDS, GRAMMAR),
    kept: SectionRecord | None = None,
) -> SectionRecord:
    """The record of a section's text from its analysed `units` (word id -> the reader's
    tappable unit) and the model's answers. `kinds`: the calls to make; with one of them only,
    the other's answers are those of `kept`, a record of the same text (a remake of one call).
    Then `units` must be the code's analysis when the words are asked (the kept grammar
    explanations are attached by position) and `kept`'s own units when only the grammar is
    (every other entry stays as it is)."""
    if not kinds or set(kinds) - {WORDS, GRAMMAR}:
        raise ValueError(f"unknown calls {list(kinds)}")
    if kept is None and set(kinds) != {WORDS, GRAMMAR}:
        raise ValueError("a first record needs both calls")
    if kept is not None and kept.text_version != text_version:
        raise ValueError("the kept record is of another text")
    jobs = {
        WORDS: lambda: write_words(
            calls, lexicon, languages, paragraphs, units, f"{label}/{WORDS}"
        ),
        GRAMMAR: lambda: write_grammar(calls, paragraphs, units, f"{label}/{GRAMMAR}"),
    }
    answers = dict(zip(kinds, run_together([jobs[kind] for kind in kinds]), strict=True))
    if GRAMMAR in answers:
        grammar = answers[GRAMMAR]
    else:
        grammar = {
            word_id: {
                "meaning": unit.meaning,
                "form": unit.construction.form,
                "group": list(unit.construction.group),
            }
            for word_id, unit in kept.units.items()
            if unit.construction is not None
        }
    if WORDS in answers:
        words, counts = answers[WORDS]
        entries = recorded_units(paragraphs, units, lexicon, words, grammar, counts)
    else:
        counts = Counter(kept.counts)
        entries = dict(kept.units)
        for word_id, unit in kept.units.items():
            if unit.kind == KIND_GRAMMAR:
                explained = grammar.get(word_id)
                entries[word_id] = replace(
                    unit,
                    meaning=explained["meaning"] if explained else None,
                    construction=Construction(explained["form"], tuple(explained["group"]))
                    if explained
                    else None,
                )
    counts["positions"] = len(entries)
    unexplained = [
        unit for unit in entries.values() if unit.kind == KIND_GRAMMAR and unit.meaning is None
    ]
    # a title after a name is never sent to the model: its popup shows the dictionary's definition
    counts["forms_of_address"] = sum(unit.title for unit in unexplained)
    counts["grammar_without_explanation"] = len(unexplained) - counts["forms_of_address"]
    return SectionRecord(
        text_version,
        languages,
        calls.roles[GLOSSER].model,
        PROMPT_VERSION,
        entries,
        dict(sorted(counts.items())),
    )


def missing_explanations(record: SectionRecord) -> str | None:
    """What the model was asked to explain in `record` and never did, in words; None: nothing."""
    words = record.counts.get("word_without_meaning", 0)
    grammar = record.counts["grammar_without_explanation"]
    if not words and not grammar:
        return None
    return f"{words} words and {grammar} grammar pieces have no explanation from the model"


def record_without_model(reader, book: str, chapter: int) -> SectionRecord:
    """The record of section `chapter`'s present text with no answer from a model (`model`
    None): the code's analysis, each word the most basic one of its spelling, no meanings in
    context. Made when the model's record of a section cannot be had, so the section can still be
    read (preparation/work.py)."""
    from leveler.app.reader import revision

    analysed = reader.rendered_chapter(book, chapter, from_record=False)
    lexicon = reader.lexicon(revision(reader.settings.lexicon))
    counts: Counter = Counter()
    entries = recorded_units(
        analysed["layout"].paragraph_texts, analysed["units"], lexicon, {}, {}, counts
    )
    return SectionRecord(
        analysed["version"], DEFAULT_LANGUAGES, None, None, entries, dict(sorted(counts.items()))
    )
