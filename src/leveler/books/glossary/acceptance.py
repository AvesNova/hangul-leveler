"""Whether a terms run may become a book's active run (docs/glossary.md section 3.1).

Intake runs with nobody watching, so a run is judged by numbers that code computes, with no
model call. A run is accepted when:
- it was made from the book's present text;
- every step of the book has a successful record (no hole, no stop before the end);
- recurring words that nothing explains are rare. With the run's whole list as the names, a
  content word that matches no dictionary entry and is Hangul only is unexplained; one written
  the same way `RECURRING_USES` times or more in the book is recurring. The uses of the
  recurring unexplained words, per 10,000 content words of the book, may not pass
  `UNEXPLAINED_USES_LIMIT`.

The limit is a tripwire for a list that failed grossly, not a measure of a good list. Measured
on four novels (2026-12-25): 7 to 19 uses per 10,000 with their lists, 207 to 534 with no list
at all. One missed term of moderate frequency (100 uses in a long novel: about 7 per 10,000)
passes; a list that lost a main character does not.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS, Step, book_steps
from leveler.books.glossary.occurrences import (
    resolver_with_terms,
    unexplained_word,
    unmatched_words,
)
from leveler.books.glossary.store import RunStore, now, sha256_text
from leveler.books.glossary.terms import TermList
from leveler.text import tags
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

RECURRING_USES = 3
UNEXPLAINED_USES_LIMIT = 30.0  # uses of recurring unexplained words per 10,000 content words
MOST_USED_KEPT = 30  # the most used recurring unexplained words kept in the record


class RunNotAccepted(RuntimeError):
    """The run failed acceptance: it is kept, and never becomes the active run."""


def unexplained_uses(
    steps: list[Step], terms: TermList, base: Resolver
) -> tuple[Counter[str], int]:
    """How often each unexplained word is written in `steps` with `terms` as the names, and the
    number of content words there (names are not content words)."""
    resolver = resolver_with_terms(
        base, terms.term_set(unmatched_words(base)), terms.invented_set()
    )
    uses: Counter[str] = Counter()
    content_words = 0
    for step in steps:
        for piece in step.pieces:
            for resolved in resolver.resolve(piece.text, prefer_longest=True):
                if resolved.unit.category != tags.CONTENT:
                    continue
                content_words += 1
                word = unexplained_word(piece.text, resolved)
                if word is not None:
                    uses[word] += 1
    return uses, content_words


def check_run(store: RunStore, markdown: str, base: Resolver) -> dict:
    """The acceptance record of a run against the book text `markdown` (normalised): the numbers,
    `passed`, and `failures` saying in words what did not hold. Writes nothing."""
    run = store.run()
    step_characters = run["settings"].get("step_characters", DEFAULT_STEP_CHARACTERS)
    steps = book_steps(markdown, step_characters)
    done = {record["step"] for record in store.records() if record["status"] == "ok"}
    missing = [step.number for step in steps if step.number not in done]
    uses, content_words = unexplained_uses(steps, store.replay(), base)
    recurring = Counter({word: count for word, count in uses.items() if count >= RECURRING_USES})
    recurring_uses = sum(recurring.values())
    rate = 10_000 * recurring_uses / content_words if content_words else 0.0
    failures = []
    if run["book_sha256"] != sha256_text(markdown):
        failures.append("the run was made from another text of the book")
    if missing:
        failures.append(
            f"{len(missing)} of {len(steps)} steps have no successful record "
            f"(the first: step {missing[0]})"
        )
    if rate > UNEXPLAINED_USES_LIMIT:
        failures.append(
            f"{rate:.1f} uses of recurring unexplained words per 10,000 content words "
            f"(limit {UNEXPLAINED_USES_LIMIT:g})"
        )
    return {
        "time": now(),
        "steps": len(steps),
        "steps_done": len(steps) - len(missing),
        "content_words": content_words,
        "recurring_uses": RECURRING_USES,
        "recurring_unexplained_words": len(recurring),
        "recurring_unexplained_uses": recurring_uses,
        "per_10000_content_words": round(rate, 2),
        "limit_per_10000_content_words": UNEXPLAINED_USES_LIMIT,
        "most_used": [list(item) for item in recurring.most_common(MOST_USED_KEPT)],
        "passed": not failures,
        "failures": failures,
    }


def judge_run(store: RunStore, book_path: Path, base: Resolver) -> dict:
    """Check the run against the book's present text, store the record in run.json under
    `acceptance` and return it."""
    markdown = normalise(book_path.read_text(encoding="utf-8"))
    acceptance = check_run(store, markdown, base)
    store.update_run(acceptance=acceptance)
    return acceptance


def acceptance_line(acceptance: dict) -> str:
    """One line for the report and the command's output."""
    verdict = "passed" if acceptance["passed"] else "FAILED: " + "; ".join(acceptance["failures"])
    return (
        f"acceptance {verdict} ({acceptance['steps_done']} of {acceptance['steps']} steps; "
        f"{acceptance['recurring_unexplained_words']} recurring unexplained words, "
        f"{acceptance['recurring_unexplained_uses']} uses in {acceptance['content_words']} "
        f"content words = {acceptance['per_10000_content_words']:g} per 10,000, "
        f"limit {acceptance['limit_per_10000_content_words']:g})"
    )
