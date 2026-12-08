"""Free token and cost estimate of a glossary run (docs/glossary.md section 12).

The real prompts are built for every step, with a simulated model: new candidates that look like
names (Kiwi NNP, Latin script, no lexicon match) become names with a description, rare-only ones
become real words, known terms answer "same". So the term set grows and known lines appear as in
a real run. Input tokens are estimated from the prompts (0.70 per Korean character, 0.25 per
ASCII character); output tokens from fixed per-item allowances below, which include the key and
term echo. Reasoning tokens are not estimated: they are billed as output and only real runs
measure them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from leveler.books.annotation.steps import Step
from leveler.books.glossary.prompt import estimate_tokens
from leveler.books.glossary.task import NamesTask

OUTPUT_TOKENS_PER_CALL = 20  # JSON frame
OUTPUT_TOKENS_PER_KNOWN = 15  # key, term echo, "same"
OUTPUT_TOKENS_PER_UPDATE = 30  # extra, for the share that updates
UPDATE_SHARE = 0.15
OUTPUT_TOKENS_PER_NEW_NAME = 45  # key, term, type, confidence, description
OUTPUT_TOKENS_PER_NEW_REAL_WORD = 25  # key, term, type, confidence, maybe a field
ADDED_PER_STEP = 2
OUTPUT_TOKENS_PER_ADDED = 45
SIMULATED_DESCRIPTION = "A character introduced in this passage, described only by what it shows."
_NAME_LIKE = {"nnp", "foreign", "unmatched"}


@dataclass
class StepEstimate:
    step: int
    chapter: int
    characters: int
    known: int
    new: int
    input_tokens: float
    output_tokens: float


@dataclass
class Estimate:
    steps: list[StepEstimate] = field(default_factory=list)

    @property
    def input_tokens(self) -> float:
        return sum(s.input_tokens for s in self.steps)

    @property
    def output_tokens(self) -> float:
        return sum(s.output_tokens for s in self.steps)

    def cost(self, input_per_million: float, output_per_million: float) -> float:
        return (
            self.input_tokens * input_per_million + self.output_tokens * output_per_million
        ) / 1_000_000

    def as_dict(self) -> dict:
        return {
            "steps": len(self.steps),
            "known_lines": sum(s.known for s in self.steps),
            "new_candidates": sum(s.new for s in self.steps),
            "input_tokens": round(self.input_tokens),
            "output_tokens_before_reasoning": round(self.output_tokens),
        }


def estimate_run(steps: list[Step], task: NamesTask) -> Estimate:
    """Token estimate of a run over `steps`, with the simulated model."""
    estimate = Estimate()
    records: list[dict] = []
    system_tokens = estimate_tokens(task.system_prompt)
    for step in steps:
        prepared = task.prepare(step, records)
        candidates = prepared.record["candidates"]
        names = [c for c in candidates if set(c["reasons"]) & _NAME_LIKE]
        known = prepared.record["known"]
        output = (
            OUTPUT_TOKENS_PER_CALL
            + len(known) * (OUTPUT_TOKENS_PER_KNOWN + UPDATE_SHARE * OUTPUT_TOKENS_PER_UPDATE)
            + len(names) * OUTPUT_TOKENS_PER_NEW_NAME
            + (len(candidates) - len(names)) * OUTPUT_TOKENS_PER_NEW_REAL_WORD
            + ADDED_PER_STEP * OUTPUT_TOKENS_PER_ADDED
        )
        estimate.steps.append(
            StepEstimate(
                step.number,
                step.chapter,
                step.characters,
                len(known),
                len(candidates),
                system_tokens + estimate_tokens(prepared.user_message),
                output,
            )
        )
        new = [
            {
                "key": c["key"],
                "term": c["term"],
                "type": "name",
                "confidence": 0.8,
                "description": SIMULATED_DESCRIPTION,
            }
            if c in names
            else {"key": c["key"], "term": c["term"], "type": "real_word", "confidence": 0.9}
            for c in candidates
        ]
        records.append(
            {
                "step": step.number,
                "chapter": step.chapter,
                **prepared.record,
                "accepted": {"known": [], "new": new, "added": []},
            }
        )
    return estimate


def format_estimate(estimate: Estimate, prices: tuple[float, float] | None) -> str:
    """Per-step lines and the totals, with the cost at `prices` ($ per million in, out)."""
    lines = ["step  chapter  characters  known  new  input tokens  output tokens"]
    for s in estimate.steps:
        lines.append(
            f"{s.step:>4}  {s.chapter:>7}  {s.characters:>10}  {s.known:>5}  {s.new:>3}  "
            f"{s.input_tokens:>12,.0f}  {s.output_tokens:>13,.0f}"
        )
    lines.append(
        f"total: {len(estimate.steps)} calls, {estimate.input_tokens:,.0f} input and "
        f"{estimate.output_tokens:,.0f} output tokens before reasoning"
    )
    if prices:
        cost = estimate.cost(*prices)
        lines.append(
            f"cost at ${prices[0]}/${prices[1]} per million: ${cost:.4f} before reasoning "
            f"(default --max-cost: ${10 * cost:.4f})"
        )
    return "\n".join(lines)
