"""Compare glossary runs with an expected file in the stress-test format
(`tests/data/glossary_stress/expected.json`): for each expected term and chapter, what each run
said and whether it matches where that is mechanically checkable (type, verdict, lemma,
spelling, register, exceptions found). Descriptions and glosses are shown for reading by hand.

Expected steps are matched to the book's chapters by title. A term is matched to a run's
entry by term, then by written form (an added real word is keyed by its lemma: 킹받네 -> 킹받다).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from leveler.books.annotation.report import usage_totals
from leveler.books.annotation.steps import TITLE_BLOCK, chapter_pieces
from leveler.books.annotation.store import RunStore
from leveler.books.blocks import split_chapters
from leveler.books.glossary.entries import Entry, Glossary
from leveler.text.names import normalise

CHECKED_FIELDS = ("lemma", "spelling", "register")
GROUPS = ("all", "language", "story", "other")  # trap groups of the expected file
_PUNCTUATION = " .,!?\"'"


@dataclass
class LoadedRun:
    label: str
    store: RunStore
    run: dict
    records: list[dict]
    glossary: Glossary


def load_run(directory: Path) -> LoadedRun:
    store = RunStore(directory)
    run, records = store.run(), store.records()
    settings = run.get("settings", {})
    label = (
        f"{settings.get('model')} [{settings.get('reasoning_effort') or '-'}, "
        f"{settings.get('occurrences')}] {store.run_id}"
    )
    initial = run.get("initial_glossary", {}).get("entries", [])
    return LoadedRun(label, store, run, records, Glossary.fold(records, initial))


def _bare(text: str) -> str:
    return normalise(text).strip(_PUNCTUATION)


def find_entry(term: str, lemma: str | None, glossary: Glossary) -> Entry | None:
    """The run's entry for an expected term: by term, by written form, by a written form that
    starts with it (a word with particles), or keyed by the expected lemma."""
    bare = _bare(term)
    entries = glossary.entries
    for entry_term, entry in entries.items():
        if _bare(entry_term) == bare and not entry.keyed_by_lemma:
            return entry
    for entry in entries.values():
        if any(_bare(form) == bare for form in entry.written):
            return entry
    for entry in entries.values():
        if entry.keyed_by_lemma and any(form.startswith(bare) for form in entry.written):
            return entry
    if lemma and lemma in entries and entries[lemma].keyed_by_lemma:
        return entries[lemma]
    return None


def items_said(term: str, records: list[dict]) -> list[tuple[str, dict]]:
    """(section, item) of every accepted item about `term` in these records."""
    bare = _bare(term)
    said = []
    for record in records:
        accepted = record.get("accepted") or {}
        for section in ("known", "new"):
            said += [(section, i) for i in accepted.get(section, []) if _bare(i["term"]) == bare]
        for item in accepted.get("added", []):
            word = _bare(item.get("word", ""))
            if _bare(item["term"]) == bare or (word and (word == bare or word.startswith(bare))):
                said.append(("added", item))
    return said


def locate_quote(quote: str, pieces) -> tuple[int, int, int] | None:
    """(block, start, end) of a quote in a chapter's blocks."""
    for piece in pieces:
        position = piece.text.find(quote)
        if position >= 0:
            return piece.block, piece.start + position, piece.start + position + len(quote)
    return None


def exception_found(expected: dict, chapter: int, pieces, glossary: Glossary) -> str:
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
        for m in glossary.annotations + glossary.readings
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


def compare_runs(expected_path: Path, run_directories: list[Path], book: Path | None) -> str:
    """The per-trap comparison table and per-run totals, as text."""
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    runs = [load_run(directory) for directory in run_directories]
    book_path = book or Path(runs[0].run["book"]["path"])
    chapters = split_chapters(normalise(book_path.read_text(encoding="utf-8")), "")
    titles = [normalise(title).strip() for title, _ in chapters]
    scores = {run.label: {group: [0, 0] for group in GROUPS} for run in runs}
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
                entry = find_entry(term["term"], term.get("lemma"), run.glossary)
                judged = judge(term, entry, last_step, said)
                checks = judged["checks"]
                for exception in term.get("exceptions", []):
                    result = exception_found(exception, chapter, pieces, run.glossary)
                    checks[f"exception {exception['quote']}"] = result == "ok"
                    if result != "ok":
                        checks[f"exception {exception['quote']}"] = False
                        judged.setdefault("notes", []).append(f"{exception['quote']}: {result}")
                for group in ("all", term.get("group", "other")):
                    scores[run.label][group][0] += sum(checks.values())
                    scores[run.label][group][1] += len(checks)
                lines += _run_lines(run.label, entry, judged, said)
    lines.append("\n## totals")
    for run in runs:
        totals = usage_totals(run.records)
        checks = ", ".join(
            f"{group} {passed}/{total}" for group, (passed, total) in scores[run.label].items()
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
    for note in judged.get("notes", []):
        lines.append(f"      exception {note}")
    descriptions = [
        item.get("description") or (item.get("patch") or {}).get("description") for _, item in said
    ]
    for description in filter(None, descriptions):
        lines.append(f"      description: {description}")
    return lines
