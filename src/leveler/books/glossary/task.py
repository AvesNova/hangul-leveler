"""The names task plugged into the annotation framework: prepare a step's prompt from the
records before it, and turn a checked reply into the record's accepted items."""

from __future__ import annotations

from dataclasses import dataclass

from leveler.books.annotation.keys import known_key, new_key, occurrence_key
from leveler.books.annotation.reply import ReplyCheck, SentItem
from leveler.books.annotation.run import PreparedStep
from leveler.books.annotation.steps import Step
from leveler.books.annotation.store import sha256_json
from leveler.books.glossary.candidates import (
    DEFAULT_RANK_THRESHOLD,
    KnownForms,
    Occurrence,
    TermInStep,
    analyse_step,
    find_candidates,
    find_known,
    resolver_with_terms,
)
from leveler.books.glossary.entries import Glossary
from leveler.books.glossary.prompt import (
    PROMPT_VERSION,
    PromptItem,
    PromptOccurrence,
    estimate_tokens,
    known_detail,
    new_detail,
    system_prompt,
    user_message,
)
from leveler.books.glossary.validate import StepContext, check_added, check_item
from leveler.text.resolver import Resolver


@dataclass(frozen=True)
class NamesSettings:
    occurrences: str = "markers"  # or "quotes" (section 6.3)
    rank_threshold: int = DEFAULT_RANK_THRESHOLD


def glossary_state(glossary: Glossary) -> dict:
    """Everything the fold produced, for the input hash."""
    return {
        "entries": {
            term: {"patches": entry.patches, "written": entry.written}
            for term, entry in sorted(glossary.entries.items())
        },
        "annotations": glossary.annotations,
        "readings": glossary.readings,
    }


def known_forms(glossary: Glossary) -> dict[str, KnownForms]:
    """How each entry is found in text: its term as a unit (unless keyed by a lemma) and its
    written forms."""
    forms = {}
    for term, entry in glossary.entries.items():
        written = set(entry.written)
        if not entry.keyed_by_lemma:
            written.add(term)
        forms[term] = KnownForms(frozenset(written), by_unit=not entry.keyed_by_lemma)
    return forms


class NamesTask:
    name = "names"
    prompt_version = PROMPT_VERSION

    def __init__(
        self, resolver: Resolver, settings: NamesSettings, initial: list[dict] = ()
    ) -> None:
        self.resolver = resolver
        self.settings = settings
        self.initial = list(initial)
        self.system_prompt = system_prompt(settings.occurrences)

    def glossary(self, records: list[dict]) -> Glossary:
        return Glossary.fold(records, self.initial)

    def prepare(self, step: Step, records: list[dict]) -> PreparedStep:
        glossary = self.glossary([r for r in records if r["step"] < step.number])
        term_set = glossary.term_set(step.number)
        resolver = resolver_with_terms(self.resolver, term_set)
        analysis = analyse_step(step, resolver)
        known = find_known(analysis, known_forms(glossary))
        candidates = find_candidates(
            analysis,
            known,
            set(glossary.entries),
            self.resolver.lexicon,
            self.settings.rank_threshold,
        )
        view = glossary.as_of(step.number)
        occurrences: dict[str, Occurrence] = {}

        def prompt_items(terms: list[TermInStep], key_of, detail_of) -> list[PromptItem]:
            items = []
            for index, term in enumerate(terms):
                key = key_of(index)
                marks = []
                for number, occurrence in enumerate(term.occurrences):
                    mark = occurrence_key(key, number)
                    occurrences[mark] = occurrence
                    marks.append(PromptOccurrence(mark, occurrence.start, occurrence.end))
                items.append(PromptItem(key, term.term, detail_of(term), tuple(marks)))
            return items

        known_items = prompt_items(
            list(known.values()), known_key, lambda t: known_detail(view.entries[t.term])
        )
        new_items = prompt_items(
            list(candidates.values()),
            new_key,
            lambda t: new_detail(len(t.occurrences), t.not_in_dictionary),
        )
        message = user_message(step.text, known_items, new_items, self.settings.occurrences)
        context = StepContext(
            analysis,
            resolver,
            self.resolver.lexicon,
            {term: glossary.entries[term].fields() for term in known},
            occurrences,
            set(known) | set(candidates),
        )

        def described(item: PromptItem, term: TermInStep) -> dict:
            return {
                "key": item.key,
                "term": item.term,
                "written": term.written,
                "occurrences": [
                    {"key": mark.key, **context.block_span(mark.start, mark.end)}
                    for mark in item.occurrences
                ],
            }

        record = {
            "term_set": sorted(term_set),
            "candidates": [
                {
                    **described(item, term),
                    "reasons": sorted(term.reasons),
                    "not_in_dictionary": term.not_in_dictionary,
                }
                for item, term in zip(new_items, candidates.values(), strict=True)
            ],
            "known": [
                {**described(item, term), "line": f"{item.term} | {item.detail}"}
                for item, term in zip(known_items, known.values(), strict=True)
            ],
        }
        sent = [SentItem(i.key, i.term, "known") for i in known_items]
        sent += [SentItem(i.key, i.term, "new") for i in new_items]
        return PreparedStep(
            step,
            message,
            sent,
            record,
            sha256_json(glossary_state(glossary)),
            lambda sent_item, raw: check_item(sent_item, raw, context),
            lambda raw: check_added(raw, context),
            estimate_tokens(self.system_prompt) + estimate_tokens(message),
        )

    def accept(self, prepared: PreparedStep, check: ReplyCheck, records: list[dict]) -> dict:
        """The record's accepted items (fold order: known, new, added) and the terms this step
        adds to the term set."""
        order = {item.key: index for index, item in enumerate(prepared.sent)}
        keyed = sorted(check.accepted.items(), key=lambda pair: order[pair[0]])
        sections = {item.key: item.section for item in prepared.sent}
        added, dropped = resolve_added(check.added)
        check.dropped += dropped
        accepted = {
            "known": [item for key, item in keyed if sections[key] == "known"],
            "new": [item for key, item in keyed if sections[key] == "new"],
            "added": added,
        }
        step = prepared.step.number
        before = self.glossary([r for r in records if r["step"] < step])
        record = {
            "step": step,
            "chapter": prepared.step.chapter,
            "accepted": accepted,
            **prepared.record,
        }
        after = self.glossary([*[r for r in records if r["step"] < step], record])
        terms_added = sorted(after.term_set(step + 1) - before.term_set(step))
        return {
            "accepted": accepted,
            "terms_added": terms_added,
            "fold_log": after.log[len(before.log) :],
        }


def resolve_added(items: list[dict]) -> tuple[list[dict], list[dict]]:
    """Added items without duplicates, and with overlapping occurrences of added terms given to
    the longer term (a multi-word name over a single word); conflicts are logged."""
    dropped: list[dict] = []
    seen: set[tuple[str, str]] = set()
    unique = []
    for item in items:
        identity = ("word", item["word"]) if "word" in item else ("term", item["term"])
        if identity in seen:
            dropped.append({"key": identity[1], "field": "added", "reason": "added twice"})
            continue
        seen.add(identity)
        unique.append(item)
    spans = sorted(
        (
            (o["end"] - o["start"], index, o)
            for index, item in enumerate(unique)
            if "word" not in item
            for o in item["occurrences"]
        ),
        key=lambda entry: -entry[0],
    )
    kept: list[tuple[int, dict]] = []
    for _, index, occurrence in spans:
        clash = next(
            (
                other
                for _, other in kept
                if other["block"] == occurrence["block"]
                and occurrence["start"] < other["end"]
                and other["start"] < occurrence["end"]
            ),
            None,
        )
        if clash is not None:
            dropped.append(
                {
                    "key": unique[index]["term"],
                    "field": "occurrence",
                    "value": occurrence,
                    "reason": "overlaps a longer added term",
                }
            )
            unique[index]["occurrences"] = [
                o for o in unique[index]["occurrences"] if o is not occurrence
            ]
        else:
            kept.append((index, occurrence))
    dropped += _resolve_readings(unique)
    result = []
    for item in unique:
        if "word" not in item and not item["occurrences"]:
            dropped.append(
                {
                    "key": item["term"],
                    "field": "added",
                    "reason": "every occurrence is inside a longer added term",
                }
            )
            continue
        result.append(item)
    return result, dropped


READING_PRIORITY = {"exception": 2, "word": 1, "stem": 0}


def _resolve_readings(items: list[dict]) -> list[dict]:
    """One reading per word: when added words claim the same word, an exception wins over the
    exact written word, which wins over a shared stem (애기 with spelling 얘기 keeps its own
    word; 애기를 with lemma 아기 keeps 애기를 and the other words of stem 애기)."""
    best: dict[tuple[int, int], tuple[int, int]] = {}
    for index, item in enumerate(items):
        for reading in item.get("readings", []):
            place = (reading["block"], reading["start"])
            rank = READING_PRIORITY[reading["source"]]
            if place not in best or rank > best[place][0]:
                best[place] = (rank, index)
    dropped = []
    for index, item in enumerate(items):
        if "readings" not in item:
            continue
        kept = []
        for reading in item["readings"]:
            if best[(reading["block"], reading["start"])][1] == index:
                kept.append(reading)
            else:
                dropped.append(
                    {
                        "key": item["word"],
                        "field": "reading",
                        "value": reading["word"],
                        "reason": "another added word claims this word",
                    }
                )
        item["readings"] = kept
    return dropped
