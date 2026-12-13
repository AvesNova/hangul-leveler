"""The editor's pass for naturalness, and how much of it is kept (docs/SPEC.md, the loop, step 7).

The editor sees the source and the chosen attempt, no scores, and replaces whole paragraphs.
The retelling's editor (`RetellingEditor`, the plan arm) sees no source, so that an awkward
phrase is fixed inside the reader's vocabulary and not by the author's word: it gets the
reader's level, the names and the words to keep instead.
Code then decides, paragraph by paragraph:

  1. the edited section is checked on the full budget; if it passes, it is kept whole;
  2. otherwise each edited paragraph responsible for a failure is put back as it was before
     the edit, and the mixed version is checked; it is kept if it passes;
  3. otherwise the pre-edit version stays.

Responsible: the edited paragraphs a dense window or a gloss lies in; for a section
rate outside the band, the edits that moved the rate most, until the estimate is back inside;
for a fact the edit lost, the paragraphs that state it in the source (rewrite and source
paragraphs pair up one to one when their counts are equal; otherwise every edit is blamed).
"Passes" means accepted; when the pre-edit version was itself not accepted, no worse than it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .attempt import Attempt, checked_attempt, paragraphs_of
from .difficulty import Budget, SectionScorer
from .prompts import CHANGES_SCHEMA, EDITOR_SYSTEM, READER, RETELLING_EDITOR_SYSTEM, numbered
from .questions import Question
from .roles import EDITOR, Calls
from .sections import Section

# The editor makes one call per section, more than five minutes apart: an hour-long cache
# keeps its system prompt across sections.
EDITOR_CACHE_TTL = "1h"


@dataclass(frozen=True)
class ParagraphEdit:
    paragraph: int  # from 1, in the pre-edit version
    kept: bool
    reasons: tuple[str, ...] = ()  # why it was put back

    def to_json(self) -> dict:
        return {"paragraph": self.paragraph, "kept": self.kept, "reasons": list(self.reasons)}


@dataclass
class EditResult:
    outcome: str  # unchanged | whole | mixed | reverted
    note: str  # the editor's
    attempts: list[Attempt] = field(default_factory=list)  # the edit, then the mixed version
    chosen: Attempt | None = None  # the version to use; None keeps the pre-edit one
    paragraphs: list[ParagraphEdit] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "outcome": self.outcome,
            "note": self.note,
            "paragraphs": [p.to_json() for p in self.paragraphs],
        }


def assemble(
    before: list[str], replacements: dict[int, list[str]], kept: set[int]
) -> tuple[list[str], list[int]]:
    """The pre-edit paragraphs with the kept replacements, and for each resulting paragraph the
    pre-edit paragraph (from 1) it comes from."""
    paragraphs, origins = [], []
    for number, paragraph in enumerate(before, 1):
        new = replacements[number] if number in kept else [paragraph]
        paragraphs += new
        origins += [number] * len(new)
    return paragraphs, origins


def passes(candidate: Attempt, before: Attempt, budget: Budget) -> bool:
    if candidate.accepted:
        return True
    return (
        not before.accepted
        and candidate.failed_facts <= before.failed_facts
        and candidate.badness(budget) <= before.badness(budget)
    )


def changes_by_paragraph(
    edited: Attempt, origins: list[int], before: Attempt, changed: set[int]
) -> tuple[dict[int, float], dict[int, int]]:
    """Per edited paragraph (from 1): how much the edit changed its expected taps, and its
    length in eojeol."""
    after, earlier = edited.difficulty, before.difficulty
    after_taps, after_eojeol = after.paragraph_taps(), after.paragraph_eojeol()
    before_taps, before_eojeol = earlier.paragraph_taps(), earlier.paragraph_eojeol()
    tap_change = {n: -before_taps[n - 1] for n in changed}
    eojeol_change = {n: -before_eojeol[n - 1] for n in changed}
    for index, origin in enumerate(origins):
        if origin in changed:
            tap_change[origin] += after_taps[index]
            eojeol_change[origin] += after_eojeol[index]
    return tap_change, eojeol_change


def rate_culprits(
    edited: Attempt,
    tap_change: dict[int, float],
    eojeol_change: dict[int, int],
    budget: Budget,
) -> list[int]:
    """The edits that moved the section rate out of the acceptance band, largest move first,
    until putting them back brings the estimated rate inside (estimated from each paragraph's
    expected taps, without rescoring)."""
    too_hard = edited.difficulty.rate > budget.accept.high
    direction = 1 if too_hard else -1
    taps, eojeol = edited.difficulty.expected_taps, edited.difficulty.eojeol
    culprits = []
    for number in sorted(tap_change, key=lambda n: -direction * tap_change[n]):
        rate = 100 * taps / max(eojeol, 1)
        inside = rate <= budget.accept.high if too_hard else rate >= budget.accept.low
        if inside or direction * tap_change[number] <= 0:
            break
        culprits.append(number)
        taps -= tap_change[number]
        eojeol -= eojeol_change[number]
    return culprits


def responsible(
    edited: Attempt,
    origins: list[int],
    before: Attempt,
    changed: set[int],
    source_paragraphs: int,
    budget: Budget,
) -> dict[int, list[str]]:
    """Edited paragraph (from 1) -> why it is put back."""
    tap_change, eojeol_change = changes_by_paragraph(edited, origins, before, changed)
    reasons: dict[int, list[str]] = {}

    def blame(numbers, why: str) -> None:
        for number in sorted(set(numbers) & changed):
            reasons.setdefault(number, []).append(why)

    for problem in edited.problems:
        if problem.kind in ("too_hard", "too_easy"):
            blame(rate_culprits(edited, tap_change, eojeol_change, budget), problem.message)
        elif problem.kind == "glosses":
            blame({origins[p] for p in problem.paragraphs}, problem.message)
        else:  # dense
            # a window can reach into a paragraph whose edit added nothing to it
            inside = {origins[p] for p in problem.paragraphs} & changed
            harder = {n for n in inside if tap_change[n] > 0}
            blame(harder or inside, problem.message)
    for after, earlier in zip(edited.facts, before.facts, strict=True):
        if earlier.correct and not after.correct:
            stated = after.question.paragraphs
            pairs = len(before.paragraphs) == source_paragraphs
            blame(stated if pairs else changed, f"lost fact: {after.question.question}")
    return reasons


@dataclass(frozen=True)
class RetellingEditor:
    reader: str  # the reader's description with their level (level.py)
    names: tuple[str, ...]
    keep: tuple[str, ...]  # the section's words to keep, in dictionary form


def retelling_edit_request(before: Attempt, editor: RetellingEditor) -> list[dict]:
    """The retelling editor's message: the names, the words to keep and the retelling."""
    parts = []
    if editor.names:
        parts.append(f"<names>\n{', '.join(editor.names)}\n</names>")
    if editor.keep:
        parts.append(f"<words_to_keep>\n{', '.join(editor.keep)}\n</words_to_keep>")
    parts.append(f"<rewrite>\n{numbered(before.paragraphs)}\n</rewrite>")
    return [{"role": "user", "content": "\n\n".join(parts)}]


def edit_request(section: Section, before: Attempt) -> list[dict]:
    """The editor's message: the source and the rewrite, nothing about difficulty."""
    content = (
        f"<source_section>\n{numbered(section.paragraphs)}\n</source_section>\n\n"
        f"<rewrite>\n{numbered(before.paragraphs)}\n</rewrite>"
    )
    return [{"role": "user", "content": content}]


def edit_pass(
    calls: Calls,
    scorer: SectionScorer,
    budget: Budget,
    section: Section,
    before: Attempt,
    facts: list[Question],
    retelling: RetellingEditor | None = None,
) -> EditResult:
    """The editor's pass over `before` (the chosen attempt), kept whole, in part or not at all
    on the full `budget`. `retelling`: the editor that works without the source."""
    if retelling:
        system = RETELLING_EDITOR_SYSTEM.format(reader=retelling.reader)
        request = retelling_edit_request(before, retelling)
    else:
        system, request = EDITOR_SYSTEM.format(reader=READER), edit_request(section, before)
    reply = calls.json(
        EDITOR,
        system,
        request,
        section.id,
        CHANGES_SCHEMA,
        system_cache_ttl=EDITOR_CACHE_TTL,
    )
    note = reply["note"]
    replacements = {
        c["paragraph"]: paragraphs_of(c["text"])
        for c in reply["changes"]
        if 1 <= c["paragraph"] <= len(before.paragraphs)
    }
    replacements = {n: new for n, new in replacements.items() if new != [before.paragraphs[n - 1]]}
    if not replacements:
        return EditResult("unchanged", note)
    before = replace(before, problems=before.difficulty.problems(budget))  # the full budget
    changed = set(replacements)

    def check(kept: set[int], kind: str) -> tuple[Attempt, list[int]]:
        paragraphs, origins = assemble(before.paragraphs, replacements, kept)
        attempt = checked_attempt(
            calls, scorer, budget, section.id, [g.question for g in before.facts], paragraphs,
            kind, note,
        )  # fmt: skip
        return attempt, origins

    edited, origins = check(changed, "edit")
    if passes(edited, before, budget):
        kept_all = [ParagraphEdit(n, True) for n in sorted(changed)]
        return EditResult("whole", note, [edited], edited, kept_all)
    reasons = responsible(edited, origins, before, changed, len(section.paragraphs), budget)
    kept = changed - set(reasons)
    if not reasons or not kept:
        why = "the edited section failed: " + "; ".join(
            [p.message for p in edited.problems] + ["a lost fact"] * edited.failed_facts
        )
        reverted = [ParagraphEdit(n, False, tuple(reasons.get(n, [why]))) for n in sorted(changed)]
        return EditResult("reverted", note, [edited], None, reverted)
    mixed, _ = check(kept, "edit_mixed")
    if passes(mixed, before, budget):
        paragraphs = [
            ParagraphEdit(n, n in kept, tuple(reasons.get(n, ()))) for n in sorted(changed)
        ]
        return EditResult("mixed", note, [edited, mixed], mixed, paragraphs)
    still = "the mixed version failed too: " + "; ".join(
        [p.message for p in mixed.problems] + ["a lost fact"] * mixed.failed_facts
    )
    paragraphs = [ParagraphEdit(n, False, tuple(reasons.get(n, [still]))) for n in sorted(changed)]
    return EditResult("reverted", note, [edited, mixed], None, paragraphs)
