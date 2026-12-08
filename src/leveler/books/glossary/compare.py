"""Compare glossary runs with an expected file in the stress-test format
(`tests/data/glossary_stress/expected.json`): for each expected term and chapter, what each run
said and whether it matches where that is mechanically checkable. Descriptions and glosses are
shown for reading by hand.

Language traps (slang, dialect, typos, rare words) are scored by what the reader shows: every
occurrence's content lemmas, from `reader_step`, must be one of the trap's `reader` readings,
with a gloss where the lemma is not in the dictionary. Their lemma, spelling and register are
secondary checks, reported apart. Story and other traps are checked field by field (type,
verdict, lemma, spelling, register, exceptions found).

An isolated run (section 13.4) is scored step by step on its own glossary for that step: the
base run's records before it plus the run's record of it. Its entry fields are those of the
chapter's last step; its exceptions and word readings are each step's own.

Expected steps are matched to the book's chapters by title. A term is matched to a run's
entry by term, then by written form (an added real word is keyed by its lemma: 킹받네 -> 킹받다).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from leveler.books.annotation.report import usage_totals
from leveler.books.annotation.steps import TITLE_BLOCK, Step, book_steps, chapter_pieces
from leveler.books.annotation.store import RunStore
from leveler.books.blocks import split_chapters
from leveler.books.glossary.candidates import word_spans
from leveler.books.glossary.entries import Entry, Glossary, glossary_passes
from leveler.books.glossary.reader import ReaderStep, reader_step
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

CHECKED_FIELDS = ("lemma", "spelling", "register")
GROUPS = ("all", "language", "story", "other")  # trap groups of the expected file
SECONDARY = "language secondary"  # lemma, spelling, register of language traps
_PUNCTUATION = " .,!?\"'"


@dataclass
class LoadedRun:
    label: str
    store: RunStore
    run: dict
    records: list[dict]
    glossary: Glossary  # every record folded (a sequential run's glossary)
    base_records: list[dict] | None = None  # an isolated run's base run records
    _by_step: dict[int, Glossary] = field(default_factory=dict)

    def glossary_at(self, step: int) -> Glossary:
        """The glossary step `step` is scored on: a sequential run's whole fold (read as of
        the step), an isolated run's base state before the step plus its own record."""
        if self.base_records is None:
            return self.glossary
        if step not in self._by_step:
            record = next(r for r in self.records if r["step"] == step)
            initial = self.run.get("initial_glossary", {}).get("entries", [])
            self._by_step[step] = Glossary.isolated(self.base_records, record, initial)
        return self._by_step[step]

    def marks(self, steps: list[int]) -> list[dict]:
        """Occurrence annotations and word readings of these steps' scoring glossaries; an
        isolated run's only from each step's own record."""
        if self.base_records is None:
            return self.glossary.annotations + self.glossary.readings
        return [
            mark
            for step in steps
            for glossary in [self.glossary_at(step)]
            for mark in glossary.annotations + glossary.readings
            if mark["step"] == step
        ]


def load_run(directory: Path) -> LoadedRun:
    store = RunStore(directory)
    run, records = store.run(), store.records()
    settings = run.get("settings", {})
    isolated = run.get("mode") == "isolated"
    label = (
        f"{settings.get('model')} [{settings.get('reasoning_effort') or '-'}, "
        f"{settings.get('occurrences')}{', isolated' if isolated else ''}] {store.run_id}"
    )
    initial = run.get("initial_glossary", {}).get("entries", [])
    base_records = RunStore(directory.parent / run["base_run"]).records() if isolated else None
    return LoadedRun(label, store, run, records, Glossary.fold(records, initial), base_records)


def bare_text(text: str) -> str:
    return normalise(text).strip(_PUNCTUATION)


def find_entry(term: str, lemma: str | None, glossary: Glossary) -> Entry | None:
    """The run's entry for an expected term: by term, by written form, by a written form that
    starts with it (a word with particles), or keyed by the expected lemma."""
    bare = bare_text(term)
    entries = glossary.entries
    for entry_term, entry in entries.items():
        if bare_text(entry_term) == bare and not entry.keyed_by_lemma:
            return entry
    for entry in entries.values():
        if any(bare_text(form) == bare for form in entry.written):
            return entry
    for entry in entries.values():
        if entry.keyed_by_lemma and any(form.startswith(bare) for form in entry.written):
            return entry
    if lemma and lemma in entries and entries[lemma].keyed_by_lemma:
        return entries[lemma]
    return None


def items_said(term: str, records: list[dict]) -> list[tuple[str, dict]]:
    """(section, item) of every accepted item about `term` in these records: the names pass's
    known, new and added items, the words pass's words and known-word exceptions."""
    bare = bare_text(term)

    def about(item: dict) -> bool:
        word = bare_text(item.get("word", ""))
        return bare_text(item["term"]) == bare or bool(word and word.startswith(bare))

    said = []
    for record in records:
        for name, part in glossary_passes(record):
            accepted = part.get("accepted") or {}
            if name == "names":
                for section in ("known", "new"):
                    items = accepted.get(section, [])
                    said += [(section, i) for i in items if bare_text(i["term"]) == bare]
                said += [("added", i) for i in accepted.get("added", []) if about(i)]
            else:
                said += [("words", i) for i in accepted.get("words", []) if about(i)]
                said += [("known word", i) for i in accepted.get("known", []) if about(i)]
    return said


def locate_quote(quote: str, pieces) -> tuple[int, int, int] | None:
    """(block, start, end) of a quote in a chapter's blocks."""
    for piece in pieces:
        position = piece.text.find(quote)
        if position >= 0:
            return piece.block, piece.start + position, piece.start + position + len(quote)
    return None


def exception_found(expected: dict, chapter: int, pieces, marks: list[dict]) -> str:
    """ "ok", "wrong" (found with other fields), "missed", or "quote not found".

    Any exception annotation or word reading inside the quote counts, whether it came from an
    exception or from a separate added word at that place (애기 with spelling 얘기 next to
    애기를 with lemma 아기). Its type must match; when corrections are expected, its lemma (or
    an acceptable lemma) or its spelling must match one."""
    located = locate_quote(normalise(expected["quote"]), pieces)
    if located is None:
        return "quote not found"
    block, start, end = located
    marks = [
        m
        for m in marks
        if m["chapter"] == chapter and m.get("block") == block
        and start <= m["start"] and m["end"] <= end
        and (m.get("source") == "exception" or "kind" in m)
    ]  # fmt: skip
    lemmas = {expected.get("lemma"), *expected.get("acceptable_lemmas", [])} - {None}
    spelling = expected.get("spelling")
    for mark in marks:
        mark_type = "real_word" if "kind" in mark else mark.get("type")  # readings: real words
        if mark_type != expected.get("type", mark_type):
            continue
        if (
            not (lemmas or spelling)
            or mark.get("lemma") in lemmas
            or (spelling and mark.get("spelling") == spelling)
        ):
            return "ok"
    return "wrong" if marks else "missed"


def judge(expected: dict, entry: Entry | None, step: int, said: list[tuple[str, dict]]) -> dict:
    """Mechanical checks of one expected term against one run."""
    fields = entry.fields_after(step) if entry else {}
    checks: dict[str, bool] = {}
    expected_type = expected.get("type")
    plain_real_word = expected_type == "real_word" and not any(
        k in expected for k in (*CHECKED_FIELDS, "gloss", "exceptions")
    )
    if expected_type in ("name", "invented_term", "real_word", "unsure"):
        if expected.get("not_a_glossary_term") or plain_real_word:
            # saying nothing leaves it to the dictionary, which is right
            checks["type"] = fields.get("type") in (None, "real_word")
        else:
            checks["type"] = fields.get("type") == expected_type
    if "verdict" in expected:
        verdicts = [item.get("verdict") for section, item in said if section == "known"]
        allowed = {expected["verdict"], *expected.get("acceptable", [])}
        checks["verdict"] = bool(verdicts) and all(v in allowed for v in verdicts)
    for name in CHECKED_FIELDS:
        if name in expected:
            allowed = {expected[name], *expected.get(f"acceptable_{name}s", [])}
            checks[name] = fields.get(name) in allowed or any(
                item.get(name) in allowed for _, item in said
            )
    return {"fields": fields, "checks": checks}


def reader_occurrences(
    expected: dict, reader_steps: list[ReaderStep], pieces, resolver: Resolver
) -> list[dict]:
    """Every occurrence of a language trap's word (a word starting with it) in these steps: the
    content lemmas the reader shows, whether they are acceptable, and whether a needed gloss
    is there. An occurrence inside an exception's quote is held to the exception's `reader`."""
    term = normalise(expected["term"])
    quotes = [
        (located, exception["reader"])
        for exception in expected.get("exceptions", [])
        if "reader" in exception
        and (located := locate_quote(normalise(exception["quote"]), pieces)) is not None
    ]
    occurrences = []
    for shown in reader_steps:
        step = shown.step
        for start, end, word in word_spans(step.text):
            if not normalise(word).startswith(term):
                continue
            span = step.locate(start, end)
            acceptable = expected["reader"]
            for (block, quote_start, quote_end), reader in quotes:
                if span and span[0] == block and quote_start <= span[1] and span[2] <= quote_end:
                    acceptable = reader
            units = shown.units_between(start, end)
            lemmas = [unit.lemma for unit in units]
            gloss_missing = [
                unit.lemma
                for unit in units
                if not resolver.lexicon.has_lemma(unit.lemma) and not unit.fields.get("gloss")
            ]
            occurrences.append(
                {
                    "word": word,
                    "lemmas": lemmas,
                    "acceptable": lemmas in acceptable,
                    "gloss_missing": gloss_missing,
                    "glosses": [unit.fields["gloss"] for unit in units if "gloss" in unit.fields],
                }
            )
    return occurrences


def judge_language(
    expected: dict,
    entry: Entry | None,
    step: int,
    said: list[tuple[str, dict]],
    occurrences: list[dict],
) -> dict:
    """A language trap: pass/fail by the reader; lemma, spelling and register as secondary."""
    passed = bool(occurrences) and all(
        o["acceptable"] and not o["gloss_missing"] for o in occurrences
    )
    secondary = {
        name: passed_field
        for name, passed_field in judge(expected, entry, step, said)["checks"].items()
        if name in CHECKED_FIELDS
    }
    fields = entry.fields_after(step) if entry else {}
    return {"fields": fields, "checks": {"reader": passed}, "secondary": secondary}


def _steps_of(run: LoadedRun, markdown: str, cache: dict) -> list[Step]:
    size = run.run.get("settings", {}).get("step_characters")
    if size not in cache:
        cache[size] = book_steps(markdown, size) if size else book_steps(markdown)
    return cache[size]


def compare_runs(
    expected_path: Path, run_directories: list[Path], book: Path | None, resolver: Resolver
) -> str:
    """The per-trap comparison table and per-run totals, as text. `resolver` is the base
    Resolver (lexicon and Kiwi) the reader view is computed with."""
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    runs = [load_run(directory) for directory in run_directories]
    book_path = book or Path(runs[0].run["book"]["path"])
    markdown = normalise(book_path.read_text(encoding="utf-8"))
    chapters = split_chapters(markdown, "")
    titles = [normalise(title).strip() for title, _ in chapters]
    scores = {id(run): {group: [0, 0] for group in (*GROUPS, SECONDARY)} for run in runs}
    steps_by_size: dict = {}
    reader_cache: dict[tuple[str, int], ReaderStep] = {}

    def reader_steps(run: LoadedRun, records: list[dict]) -> list[ReaderStep]:
        steps = _steps_of(run, markdown, steps_by_size)
        shown = []
        for number in sorted({r["step"] for r in records}):
            key = (id(run), number)
            if key not in reader_cache:
                reader_cache[key] = reader_step(
                    steps[number - 1], run.glossary_at(number), resolver
                )
            shown.append(reader_cache[key])
        return shown

    lines = [f"runs: {len(runs)}; expected: {expected_path}"]
    for expected_step in expected["steps"]:
        title = normalise(expected_step["chapter"]).strip()
        if title not in titles:
            lines.append(f"\n## {title}: no such chapter in {book_path}")
            continue
        chapter = titles.index(title)
        pieces = [p for p in chapter_pieces(*chapters[chapter], 10**9) if p.block != TITLE_BLOCK]
        lines.append(f"\n## chapter {chapter}: {title}")
        for term in expected_step["terms"]:
            lines.append(_expected_line(term))
            for run in runs:
                records = [r for r in run.records if r["chapter"] == chapter]
                if not records:
                    lines.append(f"  {run.label}: no step for this chapter")
                    continue
                last_step = max(r["step"] for r in records)
                said = items_said(term["term"], records)
                entry = find_entry(term["term"], term.get("lemma"), run.glossary_at(last_step))
                if "reader" in term:
                    occurrences = reader_occurrences(
                        term, reader_steps(run, records), pieces, resolver
                    )
                    judged = judge_language(term, entry, last_step, said, occurrences)
                    judged["reader"] = occurrences
                    secondary = scores[id(run)][SECONDARY]
                    secondary[0] += sum(judged["secondary"].values())
                    secondary[1] += len(judged["secondary"])
                else:
                    judged = judge(term, entry, last_step, said)
                checks = judged["checks"]
                for exception in [] if "reader" in term else term.get("exceptions", []):
                    marks = run.marks([r["step"] for r in records])
                    result = exception_found(exception, chapter, pieces, marks)
                    checks[f"exception {exception['quote']}"] = result == "ok"
                    if result != "ok":
                        checks[f"exception {exception['quote']}"] = False
                        judged.setdefault("notes", []).append(f"{exception['quote']}: {result}")
                for group in ("all", term.get("group", "other")):
                    scores[id(run)][group][0] += sum(checks.values())
                    scores[id(run)][group][1] += len(checks)
                lines += _run_lines(run.label, entry, judged, said)
    lines.append("\n## totals")
    for run in runs:
        totals = usage_totals(run.records)
        checks = ", ".join(
            f"{group} {passed}/{total}" for group, (passed, total) in scores[id(run)].items()
        )
        failed = [r["step"] for r in run.records if r["status"] == "failed"]
        lines.append(
            f"{run.label}: checks {checks}; tokens in {totals.get('input_tokens', 0):,} "
            f"(cached {totals.get('cached_input_tokens', 0):,}), out "
            f"{totals.get('output_tokens', 0):,} (reasoning {totals.get('reasoning_tokens', 0):,})"
            f"; billed ${totals.get('cost_usd', 0):.5f}; repairs "
            f"{totals.get('attempts_repair', 0)}, full retries "
            f"{totals.get('attempts_full_retry', 0)}; unanswered {totals.get('unanswered', 0)}; "
            f"failed steps {failed or 'none'}"
        )
    return "\n".join(lines)


def _expected_line(term: dict) -> str:
    shown = {
        k: v
        for k, v in term.items()
        if k
        in (
            "group",
            "type",
            "verdict",
            "gloss",
            *CHECKED_FIELDS,
            "acceptable_lemmas",
            "not_a_glossary_term",
            "reader",
        )
    }
    if term.get("exceptions"):
        shown["exceptions"] = [e["quote"] for e in term["exceptions"]]
    return f"- {term['term']}  expected {json.dumps(shown, ensure_ascii=False)}"


def _run_lines(label: str, entry: Entry | None, judged: dict, said: list) -> list[str]:
    fields = judged["fields"]
    marks = "  ".join(
        f"{name} {'ok' if passed else 'X'}" for name, passed in judged["checks"].items()
    )
    how = (
        ", ".join(
            f"{section}:{item.get('verdict') or item.get('type')}"
            + (f"({item['word']})" if "word" in item else "")
            for section, item in said
        )
        or "not asked or added"
    )
    shown = {k: fields[k] for k in ("type", "gloss", *CHECKED_FIELDS) if k in fields}
    exceptions = [
        {k: e.get(k) for k in ("key", "quote", "type", *CHECKED_FIELDS) if e.get(k) is not None}
        for _, item in said
        for e in item.get("exceptions", [])
    ]
    lines = [
        f"  {label}",
        f"      said: {how}; entry {entry.term if entry else '-'} "
        f"{json.dumps(shown, ensure_ascii=False)}",
        f"      checks: {marks or 'none'}",
    ]
    if exceptions:
        lines.append(f"      exceptions: {json.dumps(exceptions, ensure_ascii=False)}")
    if "reader" in judged:
        shown_occurrences = "; ".join(
            f"{o['word']} {o['lemmas']} {'ok' if o['acceptable'] else 'X'}"
            + (f" gloss missing for {o['gloss_missing']}" if o["gloss_missing"] else "")
            for o in judged["reader"]
        )
        lines.append(f"      reader: {shown_occurrences or 'no occurrence found'}")
        secondary = "  ".join(
            f"{name} {'ok' if passed else 'X'}" for name, passed in judged["secondary"].items()
        )
        lines.append(f"      secondary: {secondary or 'none'}")
    for note in judged.get("notes", []):
        lines.append(f"      exception {note}")
    descriptions = [
        item.get("description") or (item.get("patch") or {}).get("description") for _, item in said
    ]
    for description in filter(None, descriptions):
        lines.append(f"      description: {description}")
    return lines
