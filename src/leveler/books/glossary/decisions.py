"""Comparable decisions of isolated runs on one base run (docs/glossary.md section 13.3).

Isolated runs on the same base get the same input at every step, so their answers can be laid
side by side, decision by decision:

- `new`: each new candidate's type; for a real word, with the reading the reader shows
  (`real_word: 아기`).
- `known`: each known term's verdict, `same` or `update`.
- `known_type`: a known term's type after the step, where any run changed it.
- `added`: every name or invented term any run added in the step: its type, or `not added`.
- `occurrence`: at each occurrence of a listed or added term, what the reader shows there
  after exceptions: a type, `part of <longer term>`, or `no entry`.
- `reading`: every space-separated word where some run's reader reading differs from Kiwi's
  (and is not a name or invented term): the reader's content lemmas (`아기`, `은빛 + 고래`), or
  `name <term>` / `invented_term <term>` in a run that has a term there.

An answer is a normalised string (NFC, no surrounding punctuation); None means the run gave
none (unanswered, or never asked). Each run is read through `LoadedRun.glossary_at` and
`reader_step`, as `glossary-compare` reads it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from leveler.books.annotation.steps import Step
from leveler.books.glossary.candidates import word_spans
from leveler.books.glossary.compare import LoadedRun, bare_text
from leveler.books.glossary.entries import TERM_SET_TYPES, Glossary, glossary_passes
from leveler.books.glossary.reader import ReaderStep, reader_step
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

KINDS = ("new", "known", "known_type", "added", "occurrence", "reading")
NOT_ADDED = "not added"
NO_ENTRY = "no entry"
CONTEXT_CHARACTERS = 45  # each side of the word when its sentence is long
_SENTENCE_BOUNDARY = re.compile(r"[.!?…\n]")


@dataclass
class Decision:
    """One decision: where it is, what it is about, and each run's answer (by run id)."""

    id: str
    kind: str
    step: int
    subject: str  # the term or word it is about
    start: int  # step-text offsets of the word shown in context
    end: int
    context: str = ""  # the sentence (or a window) with the word marked 【...】
    detail: dict = field(default_factory=dict)  # e.g. the current note of a known term
    answers: dict[str, str | None] = field(default_factory=dict)


def answer_text(value: str | None) -> str | None:
    return None if value is None else normalise(value).strip()


def reading_of(shown: ReaderStep, start: int, end: int) -> str:
    """The lemmas the reader shows inside a step-text span, joined with ` + `."""
    return " + ".join(normalise(unit.lemma) for unit in shown.units_between(start, end))


def context_of(step: Step, start: int, end: int) -> str:
    """The sentence around a span with the span marked 【...】; a window when it is long."""
    text = step.text
    before = [m.end() for m in _SENTENCE_BOUNDARY.finditer(text, 0, start)]
    sentence_start = before[-1] if before else 0
    after = _SENTENCE_BOUNDARY.search(text, end)
    sentence_end = after.end() if after else len(text)
    sentence_start = max(sentence_start, start - CONTEXT_CHARACTERS)
    sentence_end = min(sentence_end, end + CONTEXT_CHARACTERS)
    head = "…" if sentence_start > 0 and text[sentence_start - 1] not in ".!?…\n" else ""
    tail = "…" if sentence_end < len(text) and text[sentence_end - 1] not in ".!?…\n" else ""
    return (
        head
        + text[sentence_start:start].lstrip()
        + f"【{text[start:end]}】"
        + text[end:sentence_end].rstrip()
        + tail
    )


def _word_around(step: Step, start: int, end: int) -> tuple[int, int]:
    """The space-separated word holding a span (the span itself if none does)."""
    for word_start, word_end, _ in word_spans(step.text):
        if word_start <= start and end <= word_end:
            return word_start, word_end
    return start, end


@dataclass
class _RunStep:
    """One run at one step: its passes, its scoring glossary and its reader view."""

    names: dict
    words: dict
    glossary: Glossary
    shown: ReaderStep


class DecisionTable:
    """The decisions of a set of runs, built step by step."""

    def __init__(self, runs: list[LoadedRun], steps: dict[int, Step], resolver: Resolver):
        self.runs = runs
        self.steps = steps
        self.resolver = resolver
        self.decisions: dict[str, Decision] = {}

    def build(self) -> list[Decision]:
        numbers = sorted({r["step"] for run in self.runs for r in run.records})
        for number in numbers:
            step = self.steps[number]
            views = {
                run.store.run_id: view
                for run in self.runs
                if (view := self._view(run, step)) is not None
            }
            kiwi = reader_step(step, Glossary(), self.resolver)
            self._step_decisions(step, views, kiwi)
        return list(self.decisions.values())

    def _view(self, run: LoadedRun, step: Step) -> _RunStep | None:
        record = next((r for r in run.records if r["step"] == step.number), None)
        if record is None:
            return None
        parts = dict(glossary_passes(record))
        glossary = run.glossary_at(step.number)
        shown = reader_step(step, glossary, self.resolver)
        return _RunStep(parts.get("names") or {}, parts.get("words") or {}, glossary, shown)

    def _add(self, decision: Decision) -> Decision:
        return self.decisions.setdefault(decision.id, decision)

    def _offsets(self, step: Step, occurrence: dict) -> tuple[int, int] | None:
        start = step.offset_of(occurrence["block"], occurrence["start"])
        end = step.offset_of(occurrence["block"], occurrence["end"])
        return (start, end) if start is not None and end is not None else None

    def _step_decisions(self, step: Step, views: dict[str, _RunStep], kiwi: ReaderStep) -> None:
        number = step.number
        listed: dict[str, list[tuple[int, int]]] = {}  # term -> occurrence spans
        for view in views.values():
            for section, kind in (("candidates", "new"), ("known", "known")):
                for item in view.names.get(section, []):
                    spans = [s for o in item["occurrences"] if (s := self._offsets(step, o))]
                    if not spans:
                        continue
                    term = normalise(item["term"])
                    listed.setdefault(term, spans)
                    start, end = spans[0]
                    detail = {"note": item["line"]} if kind == "known" else {"spans": spans}
                    self._add(
                        Decision(f"{kind}|{number}|{term}", kind, number, term, start, end,
                                 context_of(step, start, end), detail)
                    )  # fmt: skip
        added: dict[str, list[tuple[int, int]]] = {}
        for view in views.values():
            for item in (view.names.get("accepted") or {}).get("added", []):
                spans = [s for o in item.get("occurrences", []) if (s := self._offsets(step, o))]
                term = normalise(item["term"])
                for span in spans:
                    if span not in added.setdefault(term, []):
                        added[term].append(span)
        for term, spans in added.items():
            if spans:
                start, end = spans[0]
                self._add(
                    Decision(f"added|{number}|{term}", "added", number, term, start, end,
                             context_of(step, start, end))
                )  # fmt: skip
        for term, spans in {**listed, **added}.items():
            for start, end in spans:
                block, block_start, block_end = step.locate(start, end) or (0, start, end)
                self._add(
                    Decision(f"occurrence|{number}|{term}|{block}:{block_start}-{block_end}",
                             "occurrence", number, term, start, end, context_of(step, start, end))
                )  # fmt: skip
        type_changed = {
            normalise(item["term"])
            for view in views.values()
            for item in (view.names.get("accepted") or {}).get("known", [])
            if "type" in (item.get("patch") or {})
        }
        for term in type_changed & set(listed):
            start, end = listed[term][0]
            self._add(
                Decision(f"known_type|{number}|{term}", "known_type", number, term, start, end,
                         context_of(step, start, end))
            )  # fmt: skip
        for start, end, word in word_spans(step.text):
            plain = reading_of(kiwi, start, end)
            if any(self._changed_reading(view.shown, start, end, plain) for view in views.values()):
                block, block_start, block_end = step.locate(start, end) or (0, start, end)
                self._add(
                    Decision(f"reading|{number}|{block}:{block_start}-{block_end}", "reading",
                             number, normalise(word), start, end, context_of(step, start, end),
                             {"kiwi": plain})
                )  # fmt: skip
        for decision in [d for d in self.decisions.values() if d.step == number]:
            for run_id, view in views.items():
                decision.answers[run_id] = answer_text(self.answer(decision, view, step))

    @staticmethod
    def _changed_reading(shown: ReaderStep, start: int, end: int, plain: str) -> bool:
        units = shown.units_between(start, end)
        if any(unit.fields.get("type") in TERM_SET_TYPES for unit in units):
            return False  # a name or invented term: decided by the other kinds
        return reading_of(shown, start, end) != plain

    def answer(self, decision: Decision, view: _RunStep, step: Step) -> str | None:
        """This run's answer to a decision."""
        accepted = view.names.get("accepted") or {}
        term = decision.subject
        if decision.kind == "new":
            item = _item(accepted.get("new", []), term)
            if item is None:
                return None
            if item.get("type") == "real_word":
                return f"real_word: {self._word_reading(decision, view, step, item)}"
            return item.get("type")
        if decision.kind == "known":
            item = _item(accepted.get("known", []), term)
            return item.get("verdict") if item else None
        if decision.kind == "known_type":
            entry = view.glossary.entries.get(term)
            return entry.fields_after(step.number).get("type") if entry else None
        if decision.kind == "added":
            item = _item(accepted.get("added", []), term)
            return item.get("type") if item else NOT_ADDED
        if decision.kind == "occurrence":
            return occurrence_answer(
                view.shown, decision.start, decision.end, term, view.glossary, step.number
            )
        return word_answer(view.shown, decision.start, decision.end)

    @staticmethod
    def _word_reading(decision: Decision, view: _RunStep, step: Step, item: dict) -> str:
        """The reader reading of a real-word candidate at its first occurrence that no name or
        invented term covers; its lemma (or the term) when every occurrence is covered."""
        for start, end in decision.detail.get("spans", [(decision.start, decision.end)]):
            word_start, word_end = _word_around(step, start, end)
            units = [u for u in view.shown.units if u.start < word_end and word_start < u.end]
            if any(unit.fields.get("type") in TERM_SET_TYPES for unit in units):
                continue
            reading = reading_of(view.shown, word_start, word_end)
            if reading:
                return reading
        return normalise(item.get("lemma") or item["term"])


def _item(items: list[dict], term: str) -> dict | None:
    bare = bare_text(term)
    return next((item for item in items if bare_text(item["term"]) == bare), None)


def occurrence_answer(
    shown: ReaderStep, start: int, end: int, term: str, glossary: Glossary, step: int
) -> str:
    """What the reader shows at a term's occurrence: the type of the unit there (an
    exception's, or the entry's), `part of` a longer name or invented term holding it, else
    the term's entry type, else `no entry`."""
    overlapping = [unit for unit in shown.units if unit.start < end and start < unit.end]
    for unit in overlapping:
        longer = unit.start < start or end < unit.end
        if unit.fields.get("type") in TERM_SET_TYPES and longer and unit.lemma != term:
            return f"part of {normalise(unit.lemma)}"
    for unit in overlapping:
        if unit.fields.get("type"):
            return unit.fields["type"]
    entry = glossary.entries.get(term)
    return (entry.fields_after(step).get("type") if entry else None) or NO_ENTRY


def word_answer(shown: ReaderStep, start: int, end: int) -> str:
    """A word's reader reading; `name 은빛고래 상회` (or `invented_term ...`) when a name or
    invented term covers it or part of it."""
    for unit in shown.units:
        if unit.start < end and start < unit.end and unit.fields.get("type") in TERM_SET_TYPES:
            return f"{unit.fields['type']} {normalise(unit.lemma)}"
    return reading_of(shown, start, end)


def build_decisions(runs: list[LoadedRun], steps: list[Step], resolver: Resolver) -> list[Decision]:
    """Every decision of these runs (isolated runs on one base) with each run's answer."""
    return DecisionTable(runs, {step.number: step for step in steps}, resolver).build()
