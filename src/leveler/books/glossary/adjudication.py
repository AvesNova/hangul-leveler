"""Reference agreement, the native speaker's adjudication sheet and its import
(docs/glossary.md section 13.3).

Three reference runs (isolated, on one base run) answer every decision (`decisions.py`). A
decision is `3-0` when all three give the same answer, `2-1` when two do, `split` otherwise (a
reference with no answer counts against agreement). The sheet asks the native speaker about
every 2-1 and split decision, plus a random sample of 3-0 ones mixed in unmarked (agreement
isn't correctness). An occurrence or word whose disagreement only repeats a term's (the
references split the same way) is not asked: her verdict on the term decides it. Options are the
references' answers in plain English, shuffled and
labelled A, B, C ... without model names, then "other".

    <glossary dir>/adjudication/<sheet id>/meta.json        runs, book, seed, counts
    <glossary dir>/adjudication/<sheet id>/decisions.jsonl  every decision, its class
    <glossary dir>/adjudication/<sheet id>/items.jsonl      the sheet's items (which are checks)
    <glossary dir>/adjudication/<sheet id>/sheet.md         what she reads and fills in
    <glossary dir>/adjudication/<sheet id>/quality.jsonl    gloss and description sample
    <glossary dir>/adjudication/<sheet id>/quality.md       ... to rate
    <glossary dir>/adjudication/<sheet id>/verdicts.jsonl   her answers, appended per import
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from leveler.books.annotation.steps import Step, book_steps
from leveler.books.annotation.store import RunStore, now
from leveler.books.glossary.compare import LoadedRun, load_run
from leveler.books.glossary.decisions import (
    KINDS,
    NO_ENTRY,
    NOT_ADDED,
    Decision,
    build_decisions,
    context_of,
)
from leveler.books.glossary.entries import glossary_passes
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

CLASSES = ("3-0", "2-1", "split")
DEFAULT_CHECKS = 30  # 3-0 decisions she checks
DEFAULT_QUALITY_SAMPLE = 20  # glosses, and descriptions, to rate
TYPE_KINDS = ("new", "known_type", "added", "occurrence")
PLAIN = {
    "name": "a name (of a person, place, shop, animal ...)",
    "invented_term": "a word invented for this story's world",
    "real_word": "an ordinary Korean word",
    "unsure": "can't tell from the text so far",
    NOT_ADDED: "not a name or invented word (leave it to the dictionary)",
    NO_ENTRY: "an ordinary word (no glossary note)",
    "same": "nothing new about it in this passage",
    "update": "yes: the passage tells something new about it (its note should change)",
}
ALTERNATIVES = {  # offered next to a unanimous answer, so a check has a real choice
    "new": ("name", "invented_term", "real_word"),
    "known_type": ("name", "invented_term", "real_word"),
    "added": ("name", "invented_term", NOT_ADDED),
    "occurrence": ("name", "invented_term", "real_word", NO_ENTRY),
    "known": ("same", "update"),
}
INSTRUCTIONS = """\
# Glossary check

Thank you for helping! A program reads Korean novels and writes a small glossary for a
learner: who the characters are, which words the author invented, and how to look up unusual
words in a dictionary. Several AI models did this for the same pages and sometimes disagree.
Your answers decide who is right.

Each question shows a sentence from the book with one word marked like 【this】, then a few
options. Write the letter of the best option on the `answer:` line (for example `answer: B`).
If none is right, write `answer: other: ...` with your own answer. A short comment after the
letter is fine (`answer: B 맞아요`). Leave the line empty if you really can't tell.

Some words you will see:

- **name**: what a particular person, place, shop, animal or thing is called.
  Example: 솔미 in 솔미는 아침 일찍 문을 열었다.
- **invented term**: a word the author made up for the story's world, not in any dictionary.
  Example: 꿈병 ("dream bottle") in a story where dreams are sold in bottles.
- **ordinary word** (real word): a normal Korean word, even if it is slang, dialect or misspelt.
  Example: 존맛 in 국물 맛이 진짜 존맛이었다.
- **reading** or **dictionary form** (lemma): the form you would look a word up under, with each
  part of the word separated by +. Example: 애기를 is read as 아기 + 를 (애기 is a spoken form
  of 아기).

The questions are grouped by passage, in reading order. It takes about 30-45 minutes.
"""


def agreement(answers: list[str | None]) -> tuple[str, str | None]:
    """(class, majority answer): `3-0` all equal, `2-1` a strict majority, else `split`."""
    present = [answer for answer in answers if answer is not None]
    if not present:
        return "split", None
    top, count = Counter(present).most_common(1)[0]
    if count == len(answers):
        return "3-0", top
    if count * 2 > len(answers):
        return "2-1", top
    return "split", None


TERM_KINDS = ("new", "added", "known_type")  # decisions an occurrence's type can follow


def follows_term(
    decision: Decision, by_id: dict[str, Decision], reference_ids: list[str]
) -> Decision | None:
    """The term decision of the same step that an occurrence's or a word's disagreement only
    repeats: the references split the same way on both (whoever agrees on the term agrees
    here). The term is the occurrence's own, or a longer term some answer puts the word in
    (`part of 은빛고래 상회`, `name 은빛고래 상회`). Her verdict on the term then decides it."""
    if decision.kind not in ("occurrence", "reading"):
        return None
    terms = [decision.subject] if decision.kind == "occurrence" else []
    for answer in decision.answers.values():
        for prefix in ("part of ", "name ", "invented_term "):
            if answer and answer.startswith(prefix):
                terms.append(answer.removeprefix(prefix))
    pairs = [(a, b) for i, a in enumerate(reference_ids) for b in reference_ids[i + 1 :]]
    for term_name in dict.fromkeys(terms):
        for kind in TERM_KINDS:
            term = by_id.get(f"{kind}|{decision.step}|{term_name}")
            if term is None or agreement([term.answers.get(r) for r in reference_ids])[0] == "3-0":
                continue
            if all(
                (term.answers.get(a) == term.answers.get(b))
                == (decision.answers.get(a) == decision.answers.get(b))
                for a, b in pairs
            ):
                return term
    return None


def plain_answer(kind: str, answer: str) -> str:
    """An answer in plain English for the sheet."""
    if answer.startswith("real_word: "):
        return f"{PLAIN['real_word']}, dictionary form: {answer.split(': ', 1)[1]}"
    if answer.startswith("part of "):
        return f"part of the longer name “{answer.removeprefix('part of ')}”"
    if kind == "reading":
        for term_type in ("name", "invented_term"):
            if answer.startswith(term_type + " "):
                label = "name" if term_type == "name" else "invented word"
                return f"part of the {label} “{answer.split(' ', 1)[1]}”"
        return f"read as {answer}" if answer else "no dictionary reading"
    return PLAIN.get(answer, answer)


def question(decision: Decision) -> str:
    subject = decision.subject
    if decision.kind in ("new", "added"):
        return f"In this story, what is 【{subject}】?"
    if decision.kind == "known":
        note = decision.detail.get("note", "")
        return (
            f"Does this passage tell something new about 【{subject}】? Its note so far: “{note}”"
        )
    if decision.kind == "known_type":
        return f"After this passage, what is 【{subject}】?"
    if decision.kind == "occurrence":
        return f"In this sentence, what is the marked word (the glossary term 【{subject}】)?"
    return f"Which reading of 【{subject}】 is right? (dictionary forms of its parts)"


def load_isolated_runs(glossary_dir: Path, run_ids: list[str]) -> list[LoadedRun]:
    runs = []
    for run_id in run_ids:
        directory = Path(run_id) if Path(run_id).is_dir() else glossary_dir / run_id
        if not RunStore(directory).exists():
            raise SystemExit(f"no run at {directory}")
        runs.append(load_run(directory))
    return runs


def check_same_base(runs: list[LoadedRun], base_id: str) -> None:
    """Every run is isolated on `base_id` (otherwise their inputs differ)."""
    for run in runs:
        if run.run.get("mode") != "isolated" or run.run.get("base_run") != base_id:
            raise SystemExit(f"run {run.store.run_id} is not an isolated run on {base_id}")


def steps_of_base(glossary_dir: Path, base_id: str) -> tuple[list[Step], dict]:
    base = RunStore(glossary_dir / base_id).run()
    markdown = normalise(Path(base["book"]["path"]).read_text(encoding="utf-8"))
    return book_steps(markdown, base["settings"]["step_characters"]), base


def make_sheet(
    glossary_dir: Path,
    base_id: str,
    reference_ids: list[str],
    candidate_ids: list[str],
    resolver: Resolver,
    *,
    seed: int = 1,
    checks: int = DEFAULT_CHECKS,
    quality_sample: int = DEFAULT_QUALITY_SAMPLE,
    book_path: Path | None = None,
) -> tuple[Path, list[str]]:
    """Write a sheet for these reference runs; (its directory, the summary lines)."""
    if len(reference_ids) != 3:
        raise SystemExit("three reference runs are needed")
    references = load_isolated_runs(glossary_dir, reference_ids)
    candidates = load_isolated_runs(glossary_dir, candidate_ids)
    check_same_base(references + candidates, base_id)
    steps, base = steps_of_base(glossary_dir, base_id)
    decisions = build_decisions(references, steps, resolver)
    reference_run_ids = [run.store.run_id for run in references]
    classified = []
    for decision in decisions:
        answers = [decision.answers.get(run_id) for run_id in reference_run_ids]
        if all(answer is None for answer in answers):
            continue  # no reference answered (a candidate settings mismatch): nothing to ask
        group, majority = agreement(answers)
        classified.append((decision, group, majority))
    rng = random.Random(seed)
    unanimous = [entry for entry in classified if entry[1] == "3-0"]
    sampled = {entry[0].id for entry in rng.sample(unanimous, min(checks, len(unanimous)))}
    by_id = {decision.id: decision for decision in decisions}
    following = {
        decision.id
        for decision, group, _ in classified
        if group != "3-0" and follows_term(decision, by_id, reference_run_ids)
    }
    chosen = [
        entry
        for entry in classified
        if (entry[1] != "3-0" and entry[0].id not in following) or entry[0].id in sampled
    ]
    chosen.sort(key=lambda entry: (entry[0].step, entry[0].start, KINDS.index(entry[0].kind)))
    sheet_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    directory = glossary_dir / "adjudication" / sheet_id
    directory.mkdir(parents=True, exist_ok=False)
    items = [
        _item(f"Q{index}", decision, group, majority, reference_run_ids, decision.id in sampled,
              rng)
        for index, (decision, group, majority) in enumerate(chosen, start=1)
    ]  # fmt: skip
    _write_jsonl(directory / "items.jsonl", items)
    _write_jsonl(
        directory / "decisions.jsonl",
        [
            {**asdict(d), "class": group, "majority": majority, "follows_term": d.id in following}
            for d, group, majority in classified
        ],
    )
    (directory / "sheet.md").write_text(format_sheet(items), encoding="utf-8")
    quality = quality_items(references + candidates, steps, rng, quality_sample)
    _write_jsonl(directory / "quality.jsonl", quality)
    (directory / "quality.md").write_text(format_quality(quality), encoding="utf-8")
    counts = {
        kind: Counter(group for d, group, _ in classified if d.kind == kind) for kind in KINDS
    }
    meta = {
        "sheet_id": sheet_id,
        "created": now(),
        "book": str(book_path or base["book"]["path"]),
        "glossary_dir": str(glossary_dir),
        "base_run": base_id,
        "references": reference_run_ids,
        "candidates": [run.store.run_id for run in candidates],
        "seed": seed,
        "checks": len(sampled),
        "following_term": len(following),
        "items": len(items),
        "counts": {kind: dict(counter) for kind, counter in counts.items()},
    }
    (directory / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    lines = [f"{'kind':<11} {'3-0':>5} {'2-1':>5} {'split':>5}"]
    for kind, counter in counts.items():
        lines.append(f"{kind:<11} " + " ".join(f"{counter.get(c, 0):>5}" for c in CLASSES))
    total = Counter(group for _, group, _ in classified)
    lines.append(f"{'all':<11} " + " ".join(f"{total.get(c, 0):>5}" for c in CLASSES))
    lines.append(
        f"sheet: {len(items)} questions ({len(items) - len(sampled)} disagreements, "
        f"{len(sampled)} checks of 3-0; {len(following)} occurrence and word disagreements "
        f"follow a term's and are decided with it); quality sample: {len(quality)} -> {directory}"
    )
    return directory, lines


def _item(
    item_id: str,
    decision: Decision,
    group: str,
    majority: str | None,
    reference_run_ids: list[str],
    check: bool,
    rng: random.Random,
) -> dict:
    answers = [decision.answers.get(run_id) for run_id in reference_run_ids]
    choices = sorted({answer for answer in answers if answer is not None})
    for alternative in ALTERNATIVES.get(decision.kind, ()):
        if len(choices) >= 2:
            break
        if alternative not in choices and not any(c.startswith(alternative) for c in choices):
            choices.append(alternative)
    if decision.kind == "reading" and len(choices) < 2 and decision.detail.get("kiwi"):
        if decision.detail["kiwi"] not in choices:
            choices.append(decision.detail["kiwi"])
    rng.shuffle(choices)
    letters = [chr(ord("A") + index) for index in range(len(choices) + 1)]
    return {
        "id": item_id,
        "decision": decision.id,
        "kind": decision.kind,
        "step": decision.step,
        "subject": decision.subject,
        "context": decision.context,
        "question": question(decision),
        "options": dict(zip(letters, choices, strict=False)),
        "plain": {
            letter: plain_answer(decision.kind, choice)
            for letter, choice in zip(letters, choices, strict=False)
        },
        "other": letters[-1],
        "check": check,
        "class": group,
        "majority": majority,
        "reference_answers": dict(zip(reference_run_ids, answers, strict=True)),
    }


def format_sheet(items: list[dict]) -> str:
    lines = [INSTRUCTIONS]
    step = None
    for item in items:
        if item["step"] != step:
            step = item["step"]
            lines.append(f"\n## Passage {step}\n")
        lines.append(f"### {item['id']}\n")
        lines.append(f"> {item['context']}\n")
        lines.append(item["question"] + "\n")
        for letter, text in item["plain"].items():
            lines.append(f"- {letter}. {text}")
        lines.append(f"- {item['other']}. other: ___\n")
        lines.append("answer: \n")
    return "\n".join(lines)


# --- the gloss and description sample ---------------------------------------------------


def quality_items(runs: list[LoadedRun], steps: list[Step], rng: random.Random, size: int):
    """`size` distinct glosses and `size` distinct descriptions drawn at random from these
    runs, each with the sentence of its first occurrence (quality.jsonl keeps which run)."""
    by_number = {step.number: step for step in steps}
    pool: dict[str, list[dict]] = {"gloss": [], "description": []}
    for run in runs:
        for record in run.records:
            step = by_number[record["step"]]
            for item, spans in _described_items(record):
                for field_name in pool:
                    text = item.get(field_name) or (item.get("patch") or {}).get(field_name)
                    if not text:
                        continue
                    context = ""
                    if spans:
                        start = step.offset_of(spans[0]["block"], spans[0]["start"])
                        end = step.offset_of(spans[0]["block"], spans[0]["end"])
                        if start is not None and end is not None:
                            context = context_of(step, start, end)
                    pool[field_name].append(
                        {"run": run.store.run_id, "step": record["step"], "field": field_name,
                         "term": item.get("word") or item["term"], "text": text,
                         "context": context}
                    )  # fmt: skip
    chosen = []
    for field_name, found in pool.items():
        unique = {(i["step"], i["term"], normalise(i["text"])): i for i in found}
        items = list(unique.values())  # the same note from repeat runs is rated once
        for index, item in enumerate(rng.sample(items, min(size, len(items))), start=1):
            chosen.append({"id": f"{field_name[0].upper()}{index}", **item})
    return chosen


def _described_items(record: dict):
    """(accepted item, its occurrence spans) of a record that may carry a gloss or description."""
    parts = dict(glossary_passes(record))
    names = parts.get("names") or {}
    accepted = names.get("accepted") or {}
    occurrences = {
        item["key"]: item["occurrences"]
        for section in ("candidates", "known")
        for item in names.get(section, [])
    }
    for section in ("new", "known"):
        for item in accepted.get(section, []):
            yield item, occurrences.get(item.get("key"), [])
    for item in accepted.get("added", []):
        yield item, item.get("occurrences", [])
    for item in ((parts.get("words") or {}).get("accepted") or {}).get("words", []):
        yield item, item.get("occurrences", [])


def format_quality(items: list[dict]) -> str:
    lines = [
        "# Glossary notes: quality\n",
        "Each note was written by a program for a learner reading the book. Rate each one:",
        "**wrong** (it says something false or misleading), **usable** (right but clumsy or",
        "vague), or **good**. For descriptions, also say whether it tells something the book",
        "has not said yet by that sentence (a spoiler or an invention): yes or no.\n",
    ]
    for item in items:
        lines.append(f"### {item['id']} (passage {item['step']}): {item['term']}\n")
        if item["context"]:
            lines.append(f"> {item['context']}\n")
        lines.append(f"{item['field']}: {item['text']}\n")
        lines.append("rating (wrong / usable / good): \n")
        if item["field"] == "description":
            lines.append("says something the text so far doesn't (yes / no): \n")
    return "\n".join(lines)


# --- import ------------------------------------------------------------------------------

_ITEM_HEADER = re.compile(r"^###\s+(Q\d+)\s*$")
_ANSWER = re.compile(r"^answer\s*[:：]\s*(.*)$", re.I)
_OTHER = re.compile(r"^(?:other|기타)\s*[:：]?\s*(.*)$", re.I)
_LETTER = re.compile(r"^[(\[]?([A-Za-z])(?:[)\].:：,\-]\s*(.*)|\s+(.*))?$")


def read_answers(sheet_text: str) -> dict[str, str]:
    """The raw text on each item's `answer:` line, by item id."""
    answers: dict[str, str] = {}
    current = None
    for line in sheet_text.splitlines():
        header = _ITEM_HEADER.match(line.strip())
        if header:
            current = header.group(1)
            continue
        answer = _ANSWER.match(line.strip())
        if answer and current is not None and current not in answers:
            answers[current] = answer.group(1).strip()
    return answers


def interpret(raw: str, item: dict) -> dict | None:
    """{"answer": option} or {"other": text}; None for an empty answer. Raises ValueError for
    one that can't be read. Accepts `A`, `a`, `(b)`, `B 맞아요`, `C: 이야기` (C is other),
    `other: 이야기`, and Korean text without a letter (read as other)."""
    text = normalise(raw).strip()
    if not text or text in ("-", "___"):
        return None
    other = _OTHER.match(text)
    if other:
        if not other.group(1).strip(" _"):
            raise ValueError("other without an answer")
        return {"other": other.group(1).strip()}
    letter = _LETTER.match(text)
    if letter:
        chosen = letter.group(1).upper()
        rest = (letter.group(2) or letter.group(3) or "").strip()
        if chosen == item["other"]:
            rest = rest.removeprefix("other").strip(" :：")
            if not rest or rest.strip("_") == "":
                raise ValueError("other without an answer")
            return {"other": rest}
        if chosen in item["options"]:
            return {"answer": item["options"][chosen]}
        raise ValueError(f"no option {chosen}")
    if re.match(r"^[A-Za-z]", text):
        raise ValueError("not an option letter or other: ...")
    return {"other": text}


def import_sheet(sheet_dir: Path, date: str | None = None) -> list[str]:
    """Read the filled sheet.md and append the verdicts to verdicts.jsonl; report lines."""
    items = {item["id"]: item for item in read_jsonl(sheet_dir / "items.jsonl")}
    raw_answers = read_answers((sheet_dir / "sheet.md").read_text(encoding="utf-8"))
    date = date or datetime.now(UTC).date().isoformat()
    verdicts, problems, empty = [], [], []
    for item_id, item in items.items():
        raw = raw_answers.get(item_id)
        if raw is None:
            problems.append(f"{item_id}: no answer line found")
            continue
        try:
            reading = interpret(raw, item)
        except ValueError as error:
            problems.append(f"{item_id}: can't read {raw!r} ({error})")
            continue
        if reading is None:
            empty.append(item_id)
            continue
        verdicts.append(
            {"sheet": sheet_dir.name, "item": item_id, "decision": item["decision"],
             "kind": item["kind"], "step": item["step"], "answer": reading.get("answer"),
             "other": reading.get("other"), "raw": raw, "check": item["check"],
             "by": "native speaker", "date": date, "imported": now()}
        )  # fmt: skip
    with (sheet_dir / "verdicts.jsonl").open("a", encoding="utf-8") as handle:
        for verdict in verdicts:
            handle.write(json.dumps(verdict, ensure_ascii=False) + "\n")
    lines = [
        f"{len(verdicts)} verdicts stored in {sheet_dir / 'verdicts.jsonl'}; "
        f"{len(empty)} left empty; {len(problems)} not read"
    ]
    if empty:
        lines.append(f"empty: {', '.join(empty)}")
    lines += [f"NOT READ {problem}" for problem in problems]
    return lines


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")
