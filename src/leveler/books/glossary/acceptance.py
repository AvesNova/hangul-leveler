"""Whether a terms run may be used through a chapter (docs/glossary.md section 3.1).

Intake runs with nobody watching, and a list is made a chapter at a time, so a run is judged
"through chapter C" by numbers that code computes, with no model call. The bar is loose on
purpose: the list has to be a very helpful tool, not perfect. A pattern stops it (a word met
many times that nothing explains); a rare miss is recorded and counted. A run is accepted
through chapter C when:

- it was made from the book's present text;
- every step of chapters 0 to C has a successful record (no hole);
- recurring words that nothing explains are rare in chapters 0 to C. With the run's whole list
  as the names, a content word that matches no dictionary entry and is Hangul only is
  unexplained; one written the same way `RECURRING_USES` times or more in the WHOLE book is
  recurring (counting the whole book is free, and it finds a name met once so far that comes a
  hundred times later). Their uses in chapters 0 to C may not pass `UNEXPLAINED_USES_LIMIT` per
  10,000 content words of those chapters;
- of those uses, the ones of words the recall check (`recall.py`) gave no verdict may not pass
  `UNJUDGED_USES_LIMIT` per 10,000: the recall check asks about exactly those words, so many of
  them unasked means it did not run or did not finish.

A few chapters are a small sample: one loanword written 12 times in a first chapter of 3,700
content words is 32 per 10,000. So both limits are counts of uses allowed in the text judged, and
a text shorter than `SMALLEST_JUDGED_TEXT` content words is allowed what that many words would
be (30 and 3 uses): the same formula at every length, `limit * max(words, 10,000) / 10,000`.

The limit of 30 is a tripwire for a list that failed grossly, not a measure of a good list.
Measured on four novels (2026-12-25): 6 to 16 uses per 10,000 with their lists, 143 to 524 with
no list at all. One missed term of moderate frequency (100 uses in a long novel: about 7 per
10,000) passes; a list that lost a main character does not.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from leveler.books.annotation.steps import Step, book_steps, last_chapter
from leveler.books.glossary.occurrences import (
    resolver_with_terms,
    unexplained_span,
    unmatched_words,
)
from leveler.books.glossary.recall_prompt import VERDICTS
from leveler.books.glossary.store import RunStore, now, recall_verdicts, sha256_text
from leveler.books.glossary.terms import TermList
from leveler.text import tags
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

RECURRING_USES = 3
UNEXPLAINED_USES_LIMIT = 30.0  # uses of recurring unexplained words per 10,000 content words
UNJUDGED_USES_LIMIT = 3.0  # of those, uses of words without a recall verdict, per 10,000
SMALLEST_JUDGED_TEXT = 10_000  # content words: a shorter text is allowed the uses of this many
MOST_USED_KEPT = 30  # the most used recurring unexplained words kept in the record


class RunNotAccepted(RuntimeError):
    """The run failed acceptance through a chapter: it is kept, and is not used that far."""


@dataclass(frozen=True)
class UnexplainedUse:
    """One written use of an unexplained word: where it stands, in piece `piece` of `step`
    (an index into `step.pieces`), at characters `start` to `end` of that piece's text."""

    word: str
    step: Step
    piece: int
    start: int
    end: int


@dataclass(frozen=True)
class BookWalk:
    """One reading of a whole book with a list as the names: every use of an unexplained word,
    in reading order, and the content words of each chapter (names are not content words). The
    one walk that acceptance counts and the recall check takes its questions from."""

    uses: tuple[UnexplainedUse, ...]
    content_words_by_chapter: dict[int, int]

    @property
    def content_words(self) -> int:
        return sum(self.content_words_by_chapter.values())

    def content_words_through(self, chapter: int) -> int:
        """The content words of chapters 0 to `chapter`."""
        return sum(
            count for index, count in self.content_words_by_chapter.items() if index <= chapter
        )

    def recurring(self) -> Counter[str]:
        """Each unexplained word written `RECURRING_USES` times or more in the whole book, with
        its number of uses there."""
        counts = Counter(use.word for use in self.uses)
        return Counter({word: count for word, count in counts.items() if count >= RECURRING_USES})

    def met_through(self, chapter: int) -> Counter[str]:
        """The recurring unexplained words (`recurring`) met in chapters 0 to `chapter`, each
        with its number of uses in those chapters."""
        recurring = self.recurring()
        return Counter(
            use.word for use in self.uses if use.step.chapter <= chapter and use.word in recurring
        )


def walk_unexplained(steps: list[Step], terms: TermList, base: Resolver) -> BookWalk:
    """The walk of `steps` (a whole book's) with `terms` as the names; see `BookWalk`."""
    resolver = resolver_with_terms(
        base, terms.term_set(unmatched_words(base)), terms.invented_set()
    )
    uses: list[UnexplainedUse] = []
    content_words: Counter[int] = Counter()
    for step in steps:
        for index, piece in enumerate(step.pieces):
            for resolved in resolver.resolve(piece.text, prefer_longest=True):
                if resolved.unit.category != tags.CONTENT:
                    continue
                content_words[step.chapter] += 1
                span = unexplained_span(piece.text, resolved)
                if span is not None:
                    uses.append(UnexplainedUse(piece.text[span[0] : span[1]], step, index, *span))
    return BookWalk(tuple(uses), dict(content_words))


def unexplained_uses(
    steps: list[Step], terms: TermList, base: Resolver
) -> tuple[Counter[str], int]:
    """How often each unexplained word is written in `steps` with `terms` as the names, and the
    number of content words there."""
    walk = walk_unexplained(steps, terms, base)
    return Counter(use.word for use in walk.uses), walk.content_words


def allowed_uses(limit_per_10000: float, content_words: int) -> float:
    """The uses a limit allows in a text of `content_words` content words; a text shorter than
    `SMALLEST_JUDGED_TEXT` is allowed what that many words would be (see the module's note)."""
    return limit_per_10000 * max(content_words, SMALLEST_JUDGED_TEXT) / 10_000


def check_run(
    store: RunStore,
    markdown: str,
    base: Resolver,
    through_chapter: int,
    walk: BookWalk | None = None,
) -> dict:
    """The acceptance record of a run through chapter `through_chapter` (0-based) of the book
    text `markdown` (normalised): the numbers, `passed`, and `failures` saying in words what did
    not hold. `walk`: the walk of the whole text with the run's present list, when the caller
    has it. Writes nothing."""
    chapters = last_chapter(markdown) + 1
    if not 0 <= through_chapter < chapters:
        raise ValueError(f"the book has chapters 0 to {chapters - 1}, not {through_chapter}")
    run = store.run()
    steps = book_steps(markdown, run["settings"]["step_characters"])
    judged_steps = [step for step in steps if step.chapter <= through_chapter]
    done = {record["step"] for record in store.records() if record["status"] == "ok"}
    missing = [step.number for step in judged_steps if step.number not in done]
    walk = walk or walk_unexplained(steps, store.replay(), base)
    met = walk.met_through(through_chapter)
    met_uses = sum(met.values())
    content_words = walk.content_words_through(through_chapter)
    verdicts = recall_verdicts(store)
    by_verdict = Counter(verdicts[word] for word in met if word in verdicts)
    unjudged = Counter({word: count for word, count in met.items() if word not in verdicts})
    unjudged_uses = sum(unjudged.values())
    rate = 10_000 * met_uses / content_words if content_words else 0.0
    allowed = allowed_uses(UNEXPLAINED_USES_LIMIT, content_words)
    allowed_unjudged = allowed_uses(UNJUDGED_USES_LIMIT, content_words)
    failures = []
    if run["book_sha256"] != sha256_text(markdown):
        failures.append("the run was made from another text of the book")
    if missing:
        failures.append(
            f"{len(missing)} of {len(judged_steps)} steps have no successful record "
            f"(the first: step {missing[0]})"
        )
    if met_uses > allowed:
        failures.append(
            f"{met_uses} uses of recurring unexplained words in {content_words} content words, "
            f"{rate:.1f} per 10,000 (allowed {allowed:g} uses: {UNEXPLAINED_USES_LIMIT:g} per "
            f"10,000)"
        )
    if unjudged_uses > allowed_unjudged:
        failures.append(
            f"{unjudged_uses} uses of {len(unjudged)} recurring unexplained words have no verdict "
            f"of the recall check (allowed {allowed_unjudged:g} uses: {UNJUDGED_USES_LIMIT:g} per "
            f"10,000)"
        )
    return {
        "time": now(),
        "through_chapter": through_chapter,
        "chapters": chapters,
        "steps": len(judged_steps),
        "steps_done": len(judged_steps) - len(missing),
        "content_words": content_words,
        "book_content_words": walk.content_words,
        "recurring_uses": RECURRING_USES,
        "recurring_unexplained_words": len(met),
        "recurring_unexplained_uses": met_uses,
        "per_10000_content_words": round(rate, 2),
        "limit_per_10000_content_words": UNEXPLAINED_USES_LIMIT,
        "allowed_uses": round(allowed, 2),
        "verdicts": {kind: by_verdict[kind] for kind in VERDICTS},
        "without_verdict": len(unjudged),
        "without_verdict_uses": unjudged_uses,
        "allowed_without_verdict_uses": round(allowed_unjudged, 2),
        "most_used": [list(item) for item in met.most_common(MOST_USED_KEPT)],
        "passed": not failures,
        "failures": failures,
    }


def judge_run(
    store: RunStore,
    book_path: Path,
    base: Resolver,
    through_chapter: int,
    walk: BookWalk | None = None,
) -> dict:
    """Check the run through chapter `through_chapter` against the book's present text, store
    the record in run.json under `acceptance` and return it."""
    markdown = normalise(book_path.read_text(encoding="utf-8"))
    acceptance = check_run(store, markdown, base, through_chapter, walk)
    store.update_run(acceptance=acceptance)
    return acceptance


def acceptance_line(acceptance: dict) -> str:
    """One line for the report and the command's output."""
    verdict = "passed" if acceptance["passed"] else "FAILED: " + "; ".join(acceptance["failures"])
    return (
        f"acceptance through chapter {acceptance['through_chapter']} of chapters 0 to "
        f"{acceptance['chapters'] - 1} {verdict} "
        f"({acceptance['steps_done']} of {acceptance['steps']} steps; "
        f"{acceptance['recurring_unexplained_words']} recurring unexplained words met, "
        f"{acceptance['recurring_unexplained_uses']} uses in {acceptance['content_words']} "
        f"content words = {acceptance['per_10000_content_words']:g} per 10,000, "
        f"allowed {acceptance['allowed_uses']:g} uses; "
        f"{acceptance['without_verdict']} without a recall verdict, "
        f"{acceptance['without_verdict_uses']} uses, "
        f"allowed {acceptance['allowed_without_verdict_uses']:g})"
    )
