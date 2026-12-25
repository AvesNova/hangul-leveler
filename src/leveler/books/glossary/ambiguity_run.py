"""The batches of the ambiguity questions (docs/glossary.md section 3.3).

The flagged words of a text (ㄹ pairs and homograph terms, `ambiguity.py`) are cut into batches of
`BATCH_SIZE` items, each sent with its sentence and a little context, and the model chooses one of
two readings per item. A batch is its step and its number in the step; the items follow from the
terms alone. A reply that is cut off, does not parse or fails gets one more try; then the batch's
record is marked failed. The caller (`rewrite_ambiguity.py`, over the sections of a retold book)
decides which batches to ask and where the records go.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from leveler.books.annotation.steps import Step
from leveler.books.glossary.ambiguity import AmbiguityItem, step_items
from leveler.books.glossary.ambiguity_prompt import (
    AMBIGUITY_PROMPT_VERSION,
    SYSTEM_PROMPT,
    item_label,
    user_message,
)
from leveler.books.glossary.ambiguity_reply import check_ambiguity_reply, parse_ambiguity_reply
from leveler.books.glossary.attempts import ask
from leveler.books.glossary.calls import Budget, Prices
from leveler.books.glossary.store import now
from leveler.books.glossary.terms import TermList
from leveler.rewrite.paid import CallLog
from leveler.rewrite.providers import Provider
from leveler.text.resolver import Resolver

BATCH_SIZE = 7  # items per call: measured with no loss against single items, far cheaper
ATTEMPTS_PER_BATCH = 2  # the first call and one retry
AMBIGUITY_ROLE = "ambiguity"  # the role of the pass's calls in the call log and the ledger
DEFAULT_CONCURRENCY = 8


@dataclass(frozen=True)
class Batch:
    step: Step
    index: int  # in its step, from 1
    items: tuple[AmbiguityItem, ...]


def pending_batches(
    steps: list[Step], terms: TermList, base: Resolver, done: set[tuple[int, int]]
) -> list[Batch]:
    """The batches of the steps without a record (`done`: their (step, batch) numbers): each
    step's items in reading order, `BATCH_SIZE` at a time."""
    batches = []
    for step in steps:
        items = step_items(step, terms, base)
        for index, first in enumerate(range(0, len(items), BATCH_SIZE), start=1):
            if (step.number, index) not in done:
                batches.append(Batch(step, index, tuple(items[first : first + BATCH_SIZE])))
    return batches


def run_batch(
    batch: Batch,
    provider: Provider,
    budget: Budget,
    prices: Prices,
    sleep: Callable[[float], None],
    is_word: Callable[[str], bool],
    params: dict | None,
    log: CallLog,
    label: str,
) -> dict:
    """The record of one batch: its attempts and, when one succeeded, what was accepted and
    dropped. `params` are the per-call settings of the provider. Raises CostCeilingReached before
    the first call when the ceiling could be passed. Each attempt's call is logged to `log`
    under `label` as soon as it returns, and a batch it submits is noted (`attempts.ask`)."""
    budget.check()
    user = user_message(batch.items)
    attempts: list[dict] = []
    for number in range(ATTEMPTS_PER_BATCH):
        attempt = ask(
            "first" if number == 0 else "retry",
            SYSTEM_PROMPT,
            user,
            provider,
            budget,
            prices,
            sleep,
            parse_ambiguity_reply,
            params,
            log=log,
            label=label,
            role=AMBIGUITY_ROLE,
        )
        attempts.append(attempt)
        if attempt["status"] == "ok":
            break
    record = {
        "step": batch.step.number,
        "batch": batch.index,
        "chapter": batch.step.chapter,
        "prompt_version": AMBIGUITY_PROMPT_VERSION,
        "time": now(),
        "status": "failed",
        "items": [
            {"id": item_label(number), **item.to_json()}
            for number, item in enumerate(batch.items, start=1)
        ],
        "accepted": [],
        "problems": [],
        "choices": {},
        "unanswered": len(batch.items),
    }
    last = attempts[-1]
    if last["status"] == "ok":
        checked = check_ambiguity_reply(last.pop("parsed"), batch.items, is_word)
        record.update(
            status="ok",
            accepted=checked.accepted,
            problems=checked.problems,
            choices=dict(checked.choices),
            unanswered=checked.unanswered,
        )
    for attempt in attempts:
        attempt.pop("parsed", None)
    return {**record, "attempts": attempts}
