"""A rewrite run: chapters of one book, section by section, into a run directory and the
rewritten book the reader shows.

  <private repo>/rewrites/<book>/<run id>/
      config.json      settings, roles, budget, prompt version, code version
      calls/           every model call (roles.py), a file per section; prompts/ the system prompts
      sections.jsonl   one record per finished section: questions, attempts, the chosen one
                       (`quiz_written`: the quiz the filters saw, after the option repair;
                       `quiz_written_before_option_repair`: as the writer first wrote it)
  <private repo>/books/<book>-rewrite/
      book.md          the run's finished sections in book order, one chapter each
      rewrite.json     source book, run, and each section's id, title, level, lost facts and quiz

A rerun with the same run directory skips the sections already in sections.jsonl, so an
interrupted run resumes. Every file here is written through `leveler.stored`, so a writer
stopped at any moment leaves them usable. A new run (new prompts or settings) can continue an
earlier one: its finished sections, which the owner may already have read, are copied in
unchanged and marked with the run they came from. Sections run in book order, because each one
is given the previous section's final rewrite and is scored after one section's length of the
sections before it, as written (`SectionScorer.units_before`).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from leveler.books.rewritten import REWRITE_FILE, rewritten_slug
from leveler.errors import Refusal
from leveler.paths import git_commit
from leveler.stored import append_jsonl, read_jsonl, write_whole

from .attempt import AS_WRITTEN_ATTEMPT
from .difficulty import Budget, SectionScorer
from .loop import Context, SectionResult, rewrite_section
from .marks import CUE_TAP_SHARE, published
from .mend import mend_quotes
from .plan import PlanSettings
from .planned import PlanArm
from .prepared import fingerprint, load_preparation
from .prompts import PROMPT_VERSION, SCENE_BREAK_LINE
from .roles import Calls, RoleSettings
from .sections import Section, SectionSizes

NEXT_SOURCE_PARAGRAPHS = 2


def section_record(result: SectionResult, budget: Budget, cost: float) -> dict:
    section = result.section
    return {
        "id": section.id,
        "chapter": section.chapter,
        "chapter_title": section.chapter_title,
        "number": section.number,
        "count": section.count,
        "title": section.title,
        "source": list(section.paragraphs),
        "scene_breaks": list(section.breaks),
        "source_difficulty": {
            "eojeol": result.source.eojeol,
            "expected_taps": round(result.source.expected_taps, 2),
            "rate": round(result.source.rate, 3),
        },
        "facts": [
            {**g.to_json(), **({} if audit is None else {"audit": audit.to_json()})}
            for g, audit in zip(result.facts_written, result.fact_audits, strict=True)
        ],
        "quiz_written": [f.to_json() for f in result.quiz_written.questions],
        "quiz_written_before_option_repair": [
            q.to_json() for q in result.quiz_option_repair.written
        ],
        "quiz_option_repair": {
            "flagged": result.quiz_option_repair.flagged,
            "replaced": result.quiz_option_repair.replaced,
        },
        "quiz_names": result.quiz_names,
        "quiz_filter": {
            **result.quiz_written.counts(),
            **result.quiz_option_repair.counts(),
            "masks": result.quiz_written.masks,
        },
        "quiz": [g.question.to_json() for g in result.quiz_answers],
        "quiz_model_answers": [g.answered for g in result.quiz_answers],
        "attempts": [a.summary(budget, result.source) for a in result.attempts],
        "chosen": result.chosen,
        "level": result.level,
        "lost_facts": result.final.failed_facts,
        "plan": result.plan,
        "marked_paragraphs": result.final.paragraphs,
        "paragraphs": published_text(result),
        "cost_usd": round(cost, 4),
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def published_text(result: SectionResult) -> list[str]:
    """The section's paragraphs as published: the final attempt's with its support marks
    removed; of a book read as written, its source paragraphs exactly, braces included (a
    `{word}` of the source is text, not a mark), or ValueError when the attempt is not them."""
    final = result.final
    if final.kind != AS_WRITTEN_ATTEMPT:
        return [published(paragraph) for paragraph in final.paragraphs]
    source = list(result.section.paragraphs)
    if final.paragraphs != source:
        raise ValueError(
            f"section {result.section.id} is read as written, but the text to publish is not its "
            f"source: {len(final.paragraphs)} paragraphs for {len(source)}, the first that differs "
            f"is number {_first_difference(final.paragraphs, source) + 1}"
        )
    return source


def _first_difference(one: list[str], other: list[str]) -> int:
    return next(
        (index for index, (a, b) in enumerate(zip(one, other, strict=False)) if a != b),
        min(len(one), len(other)),
    )


SECTIONS_FILE = "sections.jsonl"


def continue_run(run_dir: Path, earlier: Path) -> int:
    """Copy the earlier run's finished sections into a new run that has none yet, each marked
    `continued_from`; returns how many were copied."""
    target = run_dir / SECTIONS_FILE
    if target.is_file():
        return 0
    records = read_records(earlier / SECTIONS_FILE)
    if not records:
        raise Refusal(f"{earlier} has no finished sections to continue from")
    lines = [
        json.dumps({**record, "continued_from": str(earlier)}, ensure_ascii=False)
        for record in records.values()
    ]
    write_whole(target, "\n".join(lines) + "\n")
    return len(lines)


def read_records(path: Path) -> dict[str, dict]:
    return {record["id"]: record for record in read_jsonl(path)}


def write_book(books_dir: Path, source_slug: str, run_dir: Path, records: list[dict]) -> Path:
    """The rewritten book of the finished sections, in book order."""
    directory = books_dir / rewritten_slug(source_slug)
    directory.mkdir(parents=True, exist_ok=True)
    chapters = [
        f"# {record['title']}\n\n" + "\n\n".join(_with_scene_breaks(record)) for record in records
    ]
    write_whole(directory / "book.md", "\n\n".join(chapters) + "\n")
    info = {
        "source_book": source_slug,
        "run": str(run_dir),
        "sections": [
            {
                "id": r["id"],
                "title": r["title"],
                "level": r["level"],
                "lost_facts": r["lost_facts"],
                "quiz": r["quiz"],
            }
            for r in records
        ],
    }
    write_whole(directory / REWRITE_FILE, json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    return directory / "book.md"


def _with_scene_breaks(record: dict) -> list[str]:
    """The section's published paragraphs with the source's scene-break markers put back, when
    the rewrite has one paragraph per source paragraph (otherwise their places are unknown)."""
    paragraphs = list(record["paragraphs"])
    breaks = record.get("scene_breaks") or []
    if not breaks or len(paragraphs) != len(record["source"]):
        return paragraphs
    shown = []
    for index, paragraph in enumerate(paragraphs):
        if index in breaks:
            shown.append(SCENE_BREAK_LINE)
        shown.append(paragraph)
    return shown


def start_run(run_dir: Path, config: dict, settings_may_change: bool = False) -> None:
    """Create the run directory, or check that an existing one ran with the same settings.
    `settings_may_change`: for a book's reading run, which lasts the whole book while methods
    change under it: the earlier settings go to `config-history.jsonl` and the run carries on."""
    path = run_dir / "config.json"
    config = json.loads(json.dumps(config))  # as it reads back: tuples are lists in the file
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        keys = (
            "book",
            "section_sizes",
            "budget",
            "scoring",
            "roles",
            "prompt_version",
            "plan",
            "retelling",
        )
        changed = [key for key in keys if old.get(key) != config.get(key)]
        if not changed:
            return
        if not settings_may_change:
            raise Refusal(f"{run_dir} ran with different {', '.join(changed)}; use a new run")
        append_jsonl(run_dir / "config-history.jsonl", old)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_whole(path, json.dumps(config, ensure_ascii=False, indent=2) + "\n")


def run_config(
    book: str,
    chapters: list[int],
    section_sizes: SectionSizes,
    budget: Budget,
    roles: dict[str, RoleSettings],
    learner_fingerprint: str,
    plan_settings: PlanSettings,
    retelling: dict,
) -> dict:
    """`plan_settings`: how the sections' vocabulary plans are made. `retelling`: how the
    rewriter works (passes, the reader's level, brief), as the command
    line set it."""
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "prompt_version": PROMPT_VERSION,
        "book": book,
        "chapters": chapters,
        "section_sizes": asdict(section_sizes),
        "budget": asdict(budget),
        "scoring": {"cue_tap_share": CUE_TAP_SHARE},
        "roles": {role: asdict(settings) for role, settings in roles.items()},
        "plan": asdict(plan_settings),
        "retelling": retelling,
        "learner_fingerprint": learner_fingerprint,
    }


def rewrite_sections(
    sections: list[Section],
    scorer: SectionScorer,
    calls: Calls,
    budget: Budget,
    book_title: str,
    names: Callable[[int], tuple[str, ...]],
    plan_arms: dict[str, PlanArm],
    limit: int | None,
    on_finished: Callable[[list[dict]], None],
    progress: Callable[[str], None] = lambda message: print(message, file=sys.stderr),
    prepared_dir: Path | None = None,
) -> list[dict]:
    """Rewrite the sections not yet in the run, in order; returns every finished record.
    `plan_arms`: each section's plan and retelling recipe by section id.
    A section is scored after one section's length of the sections before it
    (`SectionScorer.units_before`): they are finished by then, as written, because sections
    run in order. `prepared_dir`: where stored preparations are looked for (prepared.py; the
    reading run's); a section without a current one prepares itself."""
    path = calls.directory / SECTIONS_FILE
    done = read_records(path)
    previous: tuple[str, ...] = ()
    started = 0
    for index, section in enumerate(sections):
        if section.id in done:
            previous = tuple(done[section.id]["paragraphs"])
            continue
        if limit is not None and started >= limit:
            break
        started += 1
        following = (
            sections[index + 1].paragraphs[:NEXT_SOURCE_PARAGRAPHS]
            if index + 1 < len(sections)
            else ()
        )
        chapter_source = tuple(
            p for other in sections if other.chapter == section.chapter for p in other.paragraphs
        )
        context = Context(
            book_title,
            names(section.chapter),
            previous,
            tuple(following),
            chapter_source,
        )
        section_scorer = scorer.for_chapter(section.chapter)
        units_before = section_scorer.units_before(
            [done[earlier.id]["paragraphs"] for earlier in sections[:index]]
        )
        spent_before = calls.budget.spent
        preparation = (
            None
            if prepared_dir is None
            else load_preparation(prepared_dir, section, fingerprint(calls.roles, context.names))
        )
        progress(f"{section.id} ({section.title}): {section.eojeol} eojeol ...")
        result = rewrite_section(
            calls,
            section_scorer,
            budget,
            section,
            context,
            plan_arms[section.id],
            units_before,
            preparation,
        )
        cost = calls.budget.spent - spent_before + result.prepared_cost
        record = mend_quotes(calls, section_record(result, budget, cost), progress)
        cost = calls.budget.spent - spent_before + result.prepared_cost
        record["cost_usd"] = round(cost, 4)
        append_jsonl(path, record)
        done[section.id] = record
        previous = tuple(record["paragraphs"])
        final = result.final
        progress(
            f"  {result.level}: "
            f"{result.source.rate:.1f} -> {final.difficulty.rate:.2f} taps/100, "
            f"{len(final.problems)} budget problems ({final.kind}), "
            f"{final.failed_facts} lost facts, "
            f"attempt {result.chosen + 1} of {len(result.attempts)}, "
            f"quiz {sum(g.correct for g in result.quiz_answers)}/{len(result.quiz_answers)}, "
            f"${record['cost_usd']:.2f} (run ${calls.budget.spent:.2f}){calls.reuse_note()}"
        )
        on_finished(_finished(sections, done))
    return _finished(sections, done)


def _finished(sections: list[Section], done: dict[str, dict]) -> list[dict]:
    """The finished records in book order, as written. A kept section keeps its title even
    when the rest of its chapter is planned anew: the title is part of the chapter version
    the owner's bookmarks, marks and popup meanings are stored under."""
    return [done[s.id] for s in sections if s.id in done]
