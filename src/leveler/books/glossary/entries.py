"""Entries as patch logs, the fold of step records, and the causal view (docs/glossary.md
sections 8.2, 8.3 and 9.1).

Each entry is a list of patches `{"step": N, field: value, ...}`: an absent field is unchanged, a
value sets it, `None` deletes it. The step records are the source of truth; `Glossary.fold`
rebuilds entries, occurrence annotations and word readings from them deterministically. Within a
step the order is: the names pass (known updates, new candidates, added names and invented
terms), then the words pass (new words, then exceptions of known words).

Visibility (`Glossary.as_of(N)`): every field, annotation and reading of step N is visible in
step N, except `description`, which becomes visible one step later. The model sees a whole step,
so a description written in step N may hold a fact revealed at its end.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from leveler.books.annotation.store import record_passes
from leveler.books.glossary.candidates import KnownForms

TYPES = ("name", "invented_term", "real_word", "unsure")
TERM_SET_TYPES = ("name", "invented_term")  # kept whole by the Resolver
FIELDS = ("type", "confidence", "gloss", "description", "lemma", "spelling", "register", "origin")
REQUIRED_FIELDS = {
    "name": ("description",),
    "invented_term": ("gloss", "description"),
    "real_word": (),
    "unsure": (),
}
LAGGING_FIELDS = ("description",)
INITIAL_STEP = 0  # patches of a starting glossary come before step 1


@dataclass
class Entry:
    term: str
    patches: list[dict] = field(default_factory=list)
    written: dict[str, int] = field(default_factory=dict)  # written form -> first step seen
    keyed_by_lemma: bool = False  # an added real word: found by its written forms only

    def fields(self, step: int | None = None) -> dict:
        """The entry's fields as of `step` under the visibility rules; None: everything."""
        state: dict = {}
        for patch in self.patches:
            for name, value in patch.items():
                if name == "step":
                    continue
                lag = 1 if name in LAGGING_FIELDS else 0
                if step is not None and patch["step"] > step - lag:
                    continue
                if value is None:
                    state.pop(name, None)
                else:
                    state[name] = value
        return state

    def fields_after(self, step: int) -> dict:
        """Every field as it stands once step `step` is read (no description lag)."""
        return Entry(self.term, [p for p in self.patches if p["step"] <= step]).fields()

    def first_step(self) -> int:
        return min(patch["step"] for patch in self.patches)

    def type_changes(self) -> int:
        types = [patch["type"] for patch in self.patches if "type" in patch]
        return sum(a != b for a, b in zip(types, types[1:], strict=False))


@dataclass
class GlossaryView:
    """What was known at one step: entry fields, occurrence annotations, word readings."""

    step: int
    entries: dict[str, dict]
    annotations: list[dict]
    readings: list[dict]


def missing_fields(state: dict) -> list[str]:
    """Required fields of the state's type that it lacks."""
    return [name for name in REQUIRED_FIELDS.get(state.get("type"), ()) if not state.get(name)]


def glossary_passes(record: dict) -> list[tuple[str, dict]]:
    """A step record's passes in fold order (names, then words). A glossary-3 record (one call,
    added real words among its "added" items) is read as a names pass and a words pass holding
    those words, which is how they would have come from two calls."""
    passes = record_passes(record)
    names = passes.get("names")
    if names is not None and "words" not in passes:
        accepted = names.get("accepted") or {}
        added = accepted.get("added", [])
        words = [item for item in added if "word" in item]
        if words:
            terms = [item for item in added if "word" not in item]
            names = {**names, "accepted": {**accepted, "added": terms}}
            words_pass = {"task": "words", "accepted": {"words": words, "known": []}}
            return [("names", names), ("words", words_pass)]
    return [(name, passes[name]) for name in ("names", "words") if name in passes]


@dataclass
class Glossary:
    entries: dict[str, Entry] = field(default_factory=dict)
    annotations: list[dict] = field(default_factory=list)
    readings: list[dict] = field(default_factory=list)
    log: list[str] = field(default_factory=list)  # patches dropped by the fold

    @classmethod
    def fold(cls, records: list[dict], initial: list[dict] = ()) -> Glossary:
        """The glossary after `initial` entries (a starting glossary) and the records in step
        order."""
        glossary = cls()
        for item in initial:
            fields = {name: item[name] for name in FIELDS if item.get(name) is not None}
            glossary.patch(item["term"], INITIAL_STEP, fields, [item["term"]])
        for record in sorted(records, key=lambda r: r["step"]):
            glossary.apply(record)
        return glossary

    @classmethod
    def isolated(cls, base_records: list[dict], record: dict, initial: list[dict] = ()) -> Glossary:
        """The glossary of an isolated run at one step (section 13.4): the base run's records
        before the step, then this run's record of it (never its own earlier steps)."""
        before = [base for base in base_records if base["step"] < record["step"]]
        return cls.fold([*before, record], initial)

    def patch(
        self,
        term: str,
        step: int,
        fields: dict,
        written: list[str] = (),
        keyed_by_lemma: bool = False,
    ) -> bool:
        """Append a patch unless the entry would lack its type's required fields."""
        entry = self.entries.get(term)
        candidate = Entry(term, [*entry.patches] if entry else [], keyed_by_lemma=keyed_by_lemma)
        candidate.patches.append({"step": step, **fields})
        lacking = missing_fields(candidate.fields())
        if lacking or "type" not in candidate.fields():
            reason = f"lacks {', '.join(lacking)}" if lacking else "has no type"
            self.log.append(f"step {step}: patch of {term!r} dropped: the entry {reason}")
            return False
        if entry is None:
            entry = self.entries[term] = Entry(term, keyed_by_lemma=keyed_by_lemma)
        entry.patches.append({"step": step, **fields})
        for form in written:
            entry.written.setdefault(form, step)
        return True

    def apply(self, record: dict) -> None:
        """Fold one step record: the names pass, then the words pass."""
        step, chapter = record["step"], record["chapter"]
        for name, part in glossary_passes(record):
            accepted = part.get("accepted") or {}
            if name == "names":
                self._apply_names(part, accepted, step, chapter)
                continue
            for item in accepted.get("words", []):
                self._apply_added(item, step, chapter)
            for item in accepted.get("known", []):  # a known word's differing occurrences
                self._annotate(item, chapter, step, "exception")
                for reading in item.get("readings", []):
                    self.readings.append({"chapter": chapter, "step": step, **reading})

    def _apply_names(self, part: dict, accepted: dict, step: int, chapter: int) -> None:
        """Known updates, then new candidates, then added names and invented terms."""
        known_written = {k["key"]: k.get("written", []) for k in part.get("known", [])}
        new_written = {c["key"]: c.get("written", []) for c in part.get("candidates", [])}
        for item in accepted.get("known", []):
            if item["term"] in self.entries:
                self.entries[item["term"]].written.update(
                    {
                        form: step
                        for form in known_written.get(item["key"], [])
                        if form not in self.entries[item["term"]].written
                    }
                )
            if item.get("verdict") == "update" and item.get("patch"):
                self.patch(item["term"], step, item["patch"])
            self._annotate(item, chapter, step, "exception")
        for item in accepted.get("new", []):
            fields = {name: item[name] for name in FIELDS if item.get(name) is not None}
            self.patch(item["term"], step, fields, new_written.get(item["key"], []))
            self._annotate(item, chapter, step, "exception")
        for item in accepted.get("added", []):
            self._apply_added(item, step, chapter)

    def _apply_added(self, item: dict, step: int, chapter: int) -> None:
        """An added name or invented term (annotated at its occurrences), or a word of the
        words pass (keyed by its lemma, with its word readings)."""
        fields = {name: item[name] for name in FIELDS if item.get(name) is not None}
        written = sorted({o["written"] for o in item.get("occurrences", [])})
        is_word = "word" in item
        if not self.patch(item["term"], step, fields, written, keyed_by_lemma=is_word):
            return
        excepted = {(e["block"], e["start"]) for e in item.get("exceptions", [])}
        if not is_word:
            for occurrence in item.get("occurrences", []):
                if (occurrence["block"], occurrence["start"]) in excepted:
                    continue
                self.annotations.append(
                    {
                        "chapter": chapter,
                        "block": occurrence["block"],
                        "start": occurrence["start"],
                        "end": occurrence["end"],
                        "term": item["term"],
                        "type": item["type"],
                        "confidence": item.get("confidence"),
                        "step": step,
                        "source": "added",
                    }
                )
        self._annotate(item, chapter, step, "exception")
        for reading in item.get("readings", []):
            self.readings.append({"chapter": chapter, "step": step, **reading})

    def _annotate(self, item: dict, chapter: int, step: int, source: str) -> None:
        for exception in item.get("exceptions", []):
            self.annotations.append(
                {
                    "chapter": chapter,
                    **{k: v for k, v in exception.items() if k != "key"},
                    "term": item["term"],
                    "step": step,
                    "source": source,
                }
            )

    def as_of(self, step: int) -> GlossaryView:
        """The causal view for a position in step `step` (section 9.1)."""
        entries = {
            term: entry.fields(step)
            for term, entry in self.entries.items()
            if entry.first_step() <= step
        }
        return GlossaryView(
            step,
            entries,
            [a for a in self.annotations if a["step"] <= step],
            [r for r in self.readings if r["step"] <= step],
        )

    def known_forms(self, step: int | None = None) -> dict[str, KnownForms]:
        """How each entry is found in text, as of `step` (None: everything folded): its term
        as a unit (unless keyed by a lemma) and its written forms."""
        forms = {}
        for term, entry in self.entries.items():
            if step is not None and entry.first_step() > step:
                continue
            written = {f for f, first in entry.written.items() if step is None or first <= step}
            if not entry.keyed_by_lemma:
                written.add(term)
            forms[term] = KnownForms(frozenset(written), by_unit=not entry.keyed_by_lemma)
        return forms

    def term_set(self, step: int) -> frozenset[str]:
        """The Resolver's terms for step `step`: names and invented terms folded before it."""
        return frozenset(
            term
            for term, entry in self.entries.items()
            if not entry.keyed_by_lemma and entry.fields(step - 1).get("type") in TERM_SET_TYPES
        )
