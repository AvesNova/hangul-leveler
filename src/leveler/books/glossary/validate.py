"""Field rules of the names and words passes (docs/glossary.md section 7).

Keys and echoes are checked by `annotation.reply`; these functions check one item's fields.
An item without a valid type, confidence or required field is asked again; an invalid optional
field (a lemma that is no headword, an unknown register) is dropped and logged, and the rest of
the item kept. Lengths are counted, never enforced.
"""

from __future__ import annotations

import numbers
import re
from dataclasses import dataclass, field

from leveler.books.annotation.keys import item_of_occurrence
from leveler.books.annotation.reply import AddedCheck, ItemCheck, SentItem
from leveler.books.glossary.candidates import (
    TERM_CATEGORIES,
    Occurrence,
    StepAnalysis,
    word_spans,
)
from leveler.books.glossary.entries import FIELDS, REQUIRED_FIELDS, TYPES
from leveler.books.glossary.readings import (
    bare_term,
    compare_reading,
    locate_added_term,
    locate_word,
)
from leveler.text.lexicon.table import Lexicon
from leveler.text.resolver import Resolver

REGISTERS = ("dialect", "archaic", "slang", "casual", "formal")
ORIGINS = ("native", "sino-korean", "loanword", "mixed")
ALLOWED_FIELDS = {
    "name": ("description",),
    "invented_term": ("gloss", "description"),
    "unsure": ("description",),
    "real_word": ("lemma", "spelling", "register", "gloss", "origin"),
}
EXCEPTION_FIELDS = ("lemma", "spelling", "register")
READING_FIELDS = ("lemma", "spelling", "register", "gloss")
MAXIMUM_GLOSS_WORDS = 6
MAXIMUM_DESCRIPTION_WORDS = 40
ENGLISH_FIELDS = ("gloss", "description")
# Above this share of Hangul letters a gloss or description is not English; Korean terms quoted
# inside an English description stay well below it.
MAXIMUM_HANGUL_SHARE = 0.5
_HANGUL = re.compile(r"[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")
MATCHED = {"exact", "no-pos", "krdict-pos", "other-pos", "derived", "compound"}
_ITEM_KEYS = {"key", "term", "word", "verdict", "exceptions", "quote"}


@dataclass(frozen=True)
class KnownWordInStep:
    """A word entry of the glossary as it occurs in a step: its term (the lemma it is keyed
    by), current fields, and the whole words it occurs in."""

    term: str
    fields: dict
    words: tuple[Occurrence, ...]


@dataclass
class StepContext:
    """What the checks of one step need: the step's units (resolved with its term set), the
    Resolver, the dictionaries, the current entries of known terms and the occurrence keys."""

    analysis: StepAnalysis
    resolver: Resolver
    lexicon: Lexicon
    entries: dict[str, dict]  # known term -> its current fields
    occurrences: dict[str, Occurrence]  # occurrence key -> occurrence
    sent_terms: set[str]  # known and new terms of the step
    known_words: dict[str, KnownWordInStep] = field(default_factory=dict)  # words pass: by form

    def name_spans(self) -> list[tuple[int, int]]:
        """Spans of the units that are names or invented terms (the analysis's term set)."""
        terms = self.resolver.names
        return [
            (unit.start, unit.end)
            for unit in self.analysis.units
            if unit.category in TERM_CATEGORIES and unit.term in terms
        ]

    def block_span(self, start: int, end: int) -> dict | None:
        located = self.analysis.step.locate(start, end)
        if located is None:
            return None
        block, block_start, block_end = located
        return {"block": block, "start": block_start, "end": block_end}


@dataclass
class _Checked:
    """Fields accepted so far, with what was dropped and the problems to report."""

    fields: dict = field(default_factory=dict)
    dropped: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    fatal: bool = False


def _is_number(value: object) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def hangul_share(text: str) -> float:
    """The share of letters that are Hangul (0 when there are no letters)."""
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return 0.0
    return sum(bool(_HANGUL.match(character)) for character in letters) / len(letters)


def spelling_is_matched(spelling: str, resolver: Resolver) -> bool:
    """The spelling analyses into matched units only (a weak check: real pieces pass)."""
    content = [r for r in resolver.resolve(spelling) if r.unit.category == "content"]
    return bool(content) and all(r.match in MATCHED for r in content)


def _check_value(name: str, value: object, label: str, context: StepContext, out: _Checked):
    """Check one optional field; keep it, or drop and log it."""
    if value is None:
        return
    if not isinstance(value, str) or not value.strip():
        out.dropped.append({"key": label, "field": name, "value": value, "reason": "not a string"})
        return
    value = value.strip()
    if name in ENGLISH_FIELDS and hangul_share(value) > MAXIMUM_HANGUL_SHARE:
        out.problems.append(f"{label}: write {name} in English")
        out.fatal = True
        return
    reason = None
    if name == "lemma" and re.search(r"\s", value):
        out.dropped.append(
            {"key": label, "field": name, "value": value, "reason": "not a single word"}
        )
        return  # dropped even with a gloss: a phrase is not a dictionary form
    if name == "lemma" and not context.lexicon.has_lemma(value):
        reason = "not a headword"
    elif name == "spelling" and not spelling_is_matched(value, context.resolver):
        reason = "does not analyse into matched words"
    elif name == "register" and value not in REGISTERS:
        reason = "not a register"
    elif name == "origin" and value not in ORIGINS:
        reason = "not an origin"
    if reason:
        out.dropped.append({"key": label, "field": name, "value": value, "reason": reason})
        if name == "lemma":
            out.fields["unchecked_lemma"] = value  # an added word may keep it with a gloss
        return
    out.fields[name] = value


def _check_type_and_fields(raw: dict, label: str, context: StepContext, null_deletes: bool):
    """Type, confidence, required and optional fields of a new, added or updated item."""
    out = _Checked()
    item_type = raw.get("type")
    if item_type not in TYPES:
        out.problems.append(f'{label}: "type" must be one of {", ".join(TYPES)}')
        out.fatal = True
        return out
    out.fields["type"] = item_type
    confidence = raw.get("confidence")
    if item_type != "unsure":
        if not _is_number(confidence):
            out.problems.append(f'{label}: "confidence" must be a number from 0 to 1')
            out.fatal = True
            return out
        out.fields["confidence"] = confidence
        if not 0 <= confidence <= 1:
            out.fields["confidence_invalid"] = True
    for name in REQUIRED_FIELDS[item_type]:
        value = raw.get(name)
        if not isinstance(value, str) or not value.strip():
            out.problems.append(f'{label}: a {item_type} needs "{name}"')
            out.fatal = True
    if out.fatal:
        return out
    allowed = ALLOWED_FIELDS[item_type]
    for name in FIELDS:
        if name in ("type", "confidence") or name not in raw:
            continue
        if raw[name] is None:
            if null_deletes:
                out.fields[name] = None
            continue
        if name not in allowed:
            out.dropped.append(
                {"key": label, "field": name, "value": raw[name], "reason": f"not for {item_type}"}
            )
            continue
        _check_value(name, raw[name], label, context, out)
    return out


def length_notes(fields: dict) -> list[str]:
    """Fields longer than twice the prompt's norm (kept, counted in the report)."""
    notes = []
    if isinstance(fields.get("gloss"), str) and len(fields["gloss"].split()) > MAXIMUM_GLOSS_WORDS:
        notes.append("gloss")
    description = fields.get("description")
    if isinstance(description, str) and len(description.split()) > MAXIMUM_DESCRIPTION_WORDS:
        notes.append("description")
    return notes


def _exception_fields(raw: dict, label: str, context: StepContext) -> _Checked:
    out = _Checked()
    if raw.get("type") not in TYPES:
        out.problems.append(f'{label}: an exception needs a valid "type"')
        out.fatal = True
        return out
    out.fields["type"] = raw["type"]
    if raw["type"] != "unsure":
        if not _is_number(raw.get("confidence")):
            out.problems.append(f'{label}: an exception needs "confidence"')
            out.fatal = True
            return out
        out.fields["confidence"] = raw["confidence"]
    for name in EXCEPTION_FIELDS:
        _check_value(name, raw.get(name), label, context, out)
    out.fields.pop("unchecked_lemma", None)
    return out


def check_key_exceptions(item_key: str, raw: object, context: StepContext) -> _Checked:
    """Exceptions by occurrence key (N1.2) of a known or new item."""
    out = _Checked()
    exceptions = []
    for exception in raw if isinstance(raw, list) else []:
        key = exception.get("key") if isinstance(exception, dict) else None
        if item_of_occurrence(key or "") != item_key or key.strip() not in context.occurrences:
            out.problems.append(f"{item_key}: exception key {key!r} is not an occurrence of it")
            continue
        checked = _exception_fields(exception, key, context)
        out.problems += checked.problems
        out.dropped += checked.dropped
        if checked.fatal:
            continue
        occurrence = context.occurrences[key.strip()]
        span = context.block_span(occurrence.start, occurrence.end)
        exceptions.append({"key": key.strip(), **span, **checked.fields})
    out.fields["exceptions"] = exceptions
    return out


def check_quote_exceptions(
    label: str, raw: object, forms: list[str], occurrences: list[Occurrence], context: StepContext
) -> _Checked:
    """Exceptions by quote of an added item: the quote occurs exactly once in the step and
    contains the form; the exception is the occurrence inside it."""
    out = _Checked()
    text = context.analysis.step.text
    exceptions = []
    for exception in raw if isinstance(raw, list) else []:
        quote = exception.get("quote") if isinstance(exception, dict) else None
        if not isinstance(quote, str) or not quote.strip():
            out.dropped.append(
                {"key": label, "field": "exception", "value": exception, "reason": "no quote"}
            )
            continue
        quote = quote.strip()
        count = text.count(quote)
        position = text.find(quote)
        inside = [o for o in occurrences if position <= o.start and o.end <= position + len(quote)]
        reason = None
        if count != 1:
            reason = f"quote occurs {count} times"
        elif not any(form in quote for form in forms) or not inside:
            reason = "quote does not contain the form"
        if reason:
            out.dropped.append(
                {"key": label, "field": "exception", "value": quote, "reason": reason}
            )
            continue
        checked = _exception_fields(exception, label, context)
        out.dropped += checked.dropped
        if checked.fatal:
            out.dropped.append(
                {
                    "key": label,
                    "field": "exception",
                    "value": quote,
                    "reason": "no valid type or confidence",
                }
            )
            continue
        span = context.block_span(inside[0].start, inside[0].end)
        exceptions.append({"quote": quote, **span, **checked.fields})
    out.fields["exceptions"] = exceptions
    return out


def check_new(sent: SentItem, raw: dict, context: StepContext) -> ItemCheck:
    """A new candidate's answer."""
    checked = _check_type_and_fields(raw, sent.key, context, null_deletes=False)
    if checked.fatal:
        return ItemCheck(None, checked.problems, checked.dropped)
    checked.fields.pop("unchecked_lemma", None)
    exceptions = check_key_exceptions(sent.key, raw.get("exceptions"), context)
    item = {"key": sent.key, "term": sent.term, **checked.fields, **exceptions.fields}
    if notes := length_notes(item):
        item["too_long"] = notes
    return ItemCheck(
        item, checked.problems + exceptions.problems, checked.dropped + exceptions.dropped
    )


def check_known(sent: SentItem, raw: dict, context: StepContext) -> ItemCheck:
    """A known term's verdict: "same", or "update" with the fields that change (null
    deletes). An update that changes nothing is treated as "same"."""
    verdict = raw.get("verdict")
    if verdict not in ("same", "update"):
        return ItemCheck(None, [f'{sent.key}: "verdict" must be "same" or "update"'])
    exceptions = check_key_exceptions(sent.key, raw.get("exceptions"), context)
    problems, dropped = list(exceptions.problems), list(exceptions.dropped)
    item = {"key": sent.key, "term": sent.term, "verdict": "same", **exceptions.fields}
    if verdict == "same":
        return ItemCheck(item, problems, dropped)
    current = context.entries.get(sent.term, {})
    patch = {name: raw[name] for name in FIELDS if name in raw}
    if "type" in patch and patch["type"] is None:
        dropped.append({"key": sent.key, "field": "type", "value": None, "reason": "type kept"})
        del patch["type"]
    new_type = patch.get("type") or current.get("type", "unsure")
    if "type" in patch and patch["type"] != current.get("type"):
        # Required fields of the new type may already be in the entry.
        kept = {k: current[k] for k in REQUIRED_FIELDS.get(patch["type"], ()) if k in current}
        checked = _check_type_and_fields({**kept, **patch}, sent.key, context, null_deletes=True)
        if checked.fatal:
            return ItemCheck(None, problems + checked.problems, dropped + checked.dropped)
        for name in kept:
            if name not in patch:
                checked.fields.pop(name, None)
    else:
        patch.pop("type", None)
        checked = _Checked()
        if "confidence" in patch:
            if _is_number(patch["confidence"]):
                checked.fields["confidence"] = patch["confidence"]
                if not 0 <= patch["confidence"] <= 1:
                    checked.fields["confidence_invalid"] = True
            elif patch["confidence"] is not None:
                dropped.append(
                    {
                        "key": sent.key,
                        "field": "confidence",
                        "value": patch["confidence"],
                        "reason": "not a number",
                    }
                )
        for name in FIELDS:
            if name in ("type", "confidence") or name not in patch:
                continue
            if patch[name] is None:
                checked.fields[name] = None
            elif name not in ALLOWED_FIELDS[new_type]:
                dropped.append(
                    {
                        "key": sent.key,
                        "field": name,
                        "value": patch[name],
                        "reason": f"not for {new_type}",
                    }
                )
            else:
                _check_value(name, patch[name], sent.key, context, checked)
    checked.fields.pop("unchecked_lemma", None)
    dropped += checked.dropped
    problems += [p for p in checked.problems if p not in problems]
    if checked.fatal:
        return ItemCheck(None, problems, dropped)
    changes = {
        name: value
        for name, value in checked.fields.items()
        if name == "confidence_invalid" or current.get(name) != value
    }
    if not any(name in FIELDS for name in changes):
        problems.append(f"{sent.key}: an update must change at least one field: treated as same")
        return ItemCheck(item, problems, dropped)
    item = {**item, "verdict": "update", "patch": changes}
    if notes := length_notes(changes):
        item["too_long"] = notes
    return ItemCheck(item, problems, dropped)


def check_added(raw: dict, context: StepContext) -> AddedCheck:
    """An added name or invented term of the names pass: located in the step or dropped."""
    if isinstance(raw.get("term"), str) and raw["term"].strip():
        return _check_added_term(raw, context)
    if isinstance(raw.get("word"), str) and raw["word"].strip():
        return _drop(raw["word"].strip(), raw, "real words are listed by the words pass")
    return AddedCheck(None, "?", dropped=[{"field": "added", "value": raw, "reason": "no term"}])


def _drop(label: str, raw: dict, reason: str) -> AddedCheck:
    return AddedCheck(
        None, label, dropped=[{"key": label, "field": "added", "value": raw, "reason": reason}]
    )


def _check_added_term(raw: dict, context: StepContext) -> AddedCheck:
    label = raw["term"].strip()
    if raw.get("type") not in ("name", "invented_term"):
        return _drop(label, raw, "an added term must be a name or invented_term")
    checked = _check_type_and_fields(raw, label, context, null_deletes=False)
    if checked.fatal:
        return AddedCheck(None, label, checked.problems, checked.dropped, ask_again=True)
    checked.fields.pop("unchecked_lemma", None)
    term = bare_term(label, context.resolver)
    if term in context.sent_terms:
        return _drop(label, raw, "already a known or new term of this step")
    occurrences = locate_added_term(term, context.analysis, context.resolver)
    if not occurrences:
        return _drop(label, raw, "no unit or run of units in the step")
    exceptions = check_quote_exceptions(label, raw.get("exceptions"), [term], occurrences, context)
    item = {
        "term": term,
        **checked.fields,
        "occurrences": [
            {**context.block_span(o.start, o.end), "written": o.written} for o in occurrences
        ],
        **exceptions.fields,
    }
    if notes := length_notes(item):
        item["too_long"] = notes
    return AddedCheck(item, label, checked.problems, checked.dropped + exceptions.dropped)


def check_word(raw: dict, context: StepContext) -> AddedCheck:
    """A word of the words pass: a whole word of the step, read with its fields at every word
    of the same stem (exceptions by quote override). Words inside a name or invented-term unit
    are dropped and logged."""
    if not isinstance(raw.get("word"), str) or not raw["word"].strip():
        return AddedCheck(
            None, "?", dropped=[{"field": "words", "value": raw, "reason": "no word"}]
        )
    label = raw["word"].strip()
    raw = {**raw, "type": "real_word"}  # the words pass lists real words only
    checked = _check_type_and_fields(raw, label, context, null_deletes=False)
    if checked.fatal:
        return AddedCheck(None, label, checked.problems, checked.dropped, ask_again=True)
    fields = checked.fields
    unchecked = fields.pop("unchecked_lemma", None)
    if unchecked is not None:
        if not fields.get("gloss"):
            return _drop(label, raw, "lemma is no headword and there is no gloss")
        fields["lemma"] = unchecked  # a word missing from dictionaries, kept with its gloss
        fields["lemma_not_in_dictionary"] = True
    if not locate_word(label, context.analysis):
        return _drop(label, raw, "not a whole word of the step")
    names = context.name_spans()

    def in_name(occurrence: Occurrence) -> bool:
        return any(start < occurrence.end and occurrence.start < end for start, end in names)

    if all(in_name(o) for o in locate_word(label, context.analysis)):
        return _drop(label, raw, "inside a name or invented term")
    stem = bare_term(label, context.resolver)
    stems: dict[str, str] = {}

    def stem_of(word: str) -> str:
        if word not in stems:
            stems[word] = bare_term(word, context.resolver)
        return stems[word]

    starting = [o for o in _all_words(context) if o.written.startswith(stem)]
    occurrences = [o for o in starting if o.written == label or stem_of(o.written) == stem]
    exceptions = check_quote_exceptions(
        label, raw.get("exceptions"), [label, stem], starting, context
    )
    dropped = checked.dropped + exceptions.dropped
    excepted = {(e["block"], e["start"]): e for e in exceptions.fields["exceptions"]}
    readings = []
    for occurrence in occurrences + [o for o in starting if o not in occurrences]:
        span = context.block_span(occurrence.start, occurrence.end)
        exception = excepted.get((span["block"], span["start"]))
        if occurrence not in occurrences and exception is None:
            continue  # a word with another stem gets a reading only through an exception
        if exception is not None and exception.get("type") != "real_word":
            continue
        if in_name(occurrence):
            dropped.append(
                {"key": label, "field": "reading", "value": occurrence.written,
                 "reason": "inside a name or invented term"}
            )  # fmt: skip
            continue
        source = "exception" if exception else "word" if occurrence.written == label else "stem"
        readings.append(word_reading(occurrence, fields, exception, source, context))
    item = {
        "term": fields.get("lemma") or label,
        "word": label,
        **fields,
        "stem": stem,
        "occurrences": [  # the stem is the written form later steps find the entry by
            {**context.block_span(o.start, o.end), "written": stem, "word": o.written}
            for o in occurrences
            if not in_name(o)
        ],
        **exceptions.fields,
        "readings": readings,
    }
    if notes := length_notes(item):
        item["too_long"] = notes
    return AddedCheck(item, label, checked.problems, dropped)


def check_known_word(raw: dict, context: StepContext) -> AddedCheck:
    """A known word's occurrences that differ from its reading (the words pass's "known"):
    exceptions by quote, each with a word reading when it is a real word."""
    label = raw.get("word").strip() if isinstance(raw.get("word"), str) else "?"
    known = context.known_words.get(label)
    if known is None:
        return _drop(label, raw, "not a known word of this step")
    exceptions = check_quote_exceptions(
        label, raw.get("exceptions"), [label], list(known.words), context
    )
    excepted = exceptions.fields["exceptions"]
    if not excepted:
        return AddedCheck(None, label, exceptions.problems, exceptions.dropped)
    readings = []
    for exception in excepted:
        if exception.get("type") != "real_word":
            continue
        word = next(
            w for w in known.words
            if context.block_span(w.start, w.end)["start"] == exception["start"]
        )  # fmt: skip
        readings.append(word_reading(word, known.fields, exception, "exception", context))
    item = {"term": known.term, "word": label, **exceptions.fields, "readings": readings}
    return AddedCheck(item, label, exceptions.problems, exceptions.dropped)


def word_reading(
    occurrence: Occurrence,
    fields: dict,
    exception: dict | None,
    source: str,
    context: StepContext,
) -> dict:
    """One word's reading: the item's reading fields (an exception's override them), compared
    with Kiwi's units of the word (section 8.4)."""
    span = context.block_span(occurrence.start, occurrence.end)
    reading_fields = {k: fields[k] for k in READING_FIELDS if k in fields}
    if exception is not None:
        reading_fields |= {k: exception[k] for k in EXCEPTION_FIELDS if k in exception}
    comparison = compare_reading(occurrence, reading_fields, context.analysis, context.resolver)
    for name in ("unit_start", "unit_end"):
        if name in comparison:
            comparison[name] += span["start"] - occurrence.start
    return {**span, "word": occurrence.written, **reading_fields, **comparison, "source": source}


def _all_words(context: StepContext) -> list[Occurrence]:
    return [Occurrence(s, e, w) for s, e, w in word_spans(context.analysis.step.text)]


def check_item(sent: SentItem, raw: dict, context: StepContext) -> ItemCheck:
    """Dispatch a keyed item to the known or new rules."""
    if sent.section == "known":
        return check_known(sent, raw, context)
    return check_new(sent, raw, context)


def unknown_fields(raw: dict) -> list[str]:
    """Fields the reply has that no rule knows (logged)."""
    return [name for name in raw if name not in _ITEM_KEYS and name not in FIELDS]
