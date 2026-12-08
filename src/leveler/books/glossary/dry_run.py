"""Free token and cost estimate of a glossary run, both passes (docs/glossary.md section 12).

The real prompts are built for every step, with a simulated model. Names pass: new candidates
that look like names (Kiwi NNP, Latin script, no lexicon match) become names with a description,
rare-only ones become real words, known terms answer "same", so the term set grows and known
lines appear as in a real run. Words pass: its real prompt after that names pass, with
`WORDS_PER_THOUSAND_CHARACTERS` words listed. Input tokens are estimated from the prompts (0.70
per Korean character, 0.25 per ASCII character); output tokens from fixed per-item allowances
below, which include the key and term echo. Reasoning tokens are not estimated: they are billed
as output and only real runs measure them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from leveler.books.annotation.steps import Step
from leveler.books.glossary.task import NamesTask, WordsTask

OUTPUT_TOKENS_PER_CALL = 20  # JSON frame
OUTPUT_TOKENS_PER_KNOWN = 15  # key, term echo, "same"
OUTPUT_TOKENS_PER_UPDATE = 30  # extra, for the share that updates
UPDATE_SHARE = 0.15
OUTPUT_TOKENS_PER_NEW_NAME = 45  # key, term, type, confidence, description
OUTPUT_TOKENS_PER_NEW_REAL_WORD = 25  # key, term, type, confidence, maybe a field
ADDED_PER_STEP = 1  # names and invented terms the candidates miss
OUTPUT_TOKENS_PER_ADDED = 45
# Words pass: an assumption, about one casual or misspelt word per few sentences of dialogue;
# the stress story (built to be dense) has about 7 per 1,000 characters.
WORDS_PER_THOUSAND_CHARACTERS = 1.5
OUTPUT_TOKENS_PER_WORD = 35  # word, confidence, lemma, maybe register, spelling or gloss
SIMULATED_DESCRIPTION = "A character introduced in this passage, described only by what it shows."
_NAME_LIKE = {"nnp", "foreign", "unmatched"}


@dataclass
class StepEstimate:
    step: int
    chapter: int
    characters: int
    known: int
    new: int
    input_tokens: dict[str, float]  # pass name -> tokens
    output_tokens: dict[str, float]


@dataclass
class Estimate:
    steps: list[StepEstimate] = field(default_factory=list)

    def input_tokens(self, pass_name: str | None = None) -> float:
        return sum(_tokens(s.input_tokens, pass_name) for s in self.steps)

    def output_tokens(self, pass_name: str | None = None) -> float:
        return sum(_tokens(s.output_tokens, pass_name) for s in self.steps)

    def cost(self, pass_name: str, input_per_million: float, output_per_million: float) -> float:
        return (
            self.input_tokens(pass_name) * input_per_million
            + self.output_tokens(pass_name) * output_per_million
        ) / 1_000_000

    def as_dict(self) -> dict:
        return {
            "steps": len(self.steps),
            "known_lines": sum(s.known for s in self.steps),
            "new_candidates": sum(s.new for s in self.steps),
            **{
                f"{name}_input_tokens": round(self.input_tokens(name))
                for name in ("names", "words")
            },
            **{
                f"{name}_output_tokens_before_reasoning": round(self.output_tokens(name))
                for name in ("names", "words")
            },
        }


def _tokens(per_pass: dict[str, float], pass_name: str | None) -> float:
    return sum(per_pass.values()) if pass_name is None else per_pass.get(pass_name, 0.0)


def estimate_run(steps: list[Step], names: NamesTask, words: WordsTask) -> Estimate:
    """Token estimate of a run over `steps`, both passes, with the simulated model."""
    estimate = Estimate()
    records: list[dict] = []
    for step in steps:
        prepared = names.prepare(step, records)
        candidates = prepared.record["candidates"]
        name_like = [c for c in candidates if set(c["reasons"]) & _NAME_LIKE]
        known = prepared.record["known"]
        names_output = (
            OUTPUT_TOKENS_PER_CALL
            + len(known) * (OUTPUT_TOKENS_PER_KNOWN + UPDATE_SHARE * OUTPUT_TOKENS_PER_UPDATE)
            + len(name_like) * OUTPUT_TOKENS_PER_NEW_NAME
            + (len(candidates) - len(name_like)) * OUTPUT_TOKENS_PER_NEW_REAL_WORD
            + ADDED_PER_STEP * OUTPUT_TOKENS_PER_ADDED
        )
        new = [
            {
                "key": c["key"],
                "term": c["term"],
                "type": "name",
                "confidence": 0.8,
                "description": SIMULATED_DESCRIPTION,
            }
            if c in name_like
            else {"key": c["key"], "term": c["term"], "type": "real_word", "confidence": 0.9}
            for c in candidates
        ]
        names_part = {**prepared.record, "accepted": {"known": [], "new": new, "added": []}}
        partial = {"step": step.number, "chapter": step.chapter, "passes": {"names": names_part}}
        words_prepared = words.prepare(step, [*records, partial])
        words_output = (
            OUTPUT_TOKENS_PER_CALL
            + WORDS_PER_THOUSAND_CHARACTERS * step.characters / 1000 * OUTPUT_TOKENS_PER_WORD
        )
        estimate.steps.append(
            StepEstimate(
                step.number,
                step.chapter,
                step.characters,
                len(known),
                len(candidates),
                {
                    "names": prepared.estimated_input_tokens,
                    "words": words_prepared.estimated_input_tokens,
                },
                {"names": names_output, "words": words_output},
            )
        )
        records.append(partial)
    return estimate


def format_estimate(estimate: Estimate, prices: dict[str, tuple[float, float]] | None) -> str:
    """Per-step lines and the totals per pass, with the cost at `prices` (pass name -> $ per
    million in, out)."""
    lines = ["step  chapter  characters  known  new  names in/out tokens  words in/out tokens"]
    for s in estimate.steps:
        lines.append(
            f"{s.step:>4}  {s.chapter:>7}  {s.characters:>10}  {s.known:>5}  {s.new:>3}  "
            f"{s.input_tokens['names']:>10,.0f}/{s.output_tokens['names']:<8,.0f}  "
            f"{s.input_tokens['words']:>10,.0f}/{s.output_tokens['words']:,.0f}"
        )
    total_cost = 0.0
    for name in ("names", "words"):
        line = (
            f"{name} pass: {len(estimate.steps)} calls, {estimate.input_tokens(name):,.0f} input "
            f"and {estimate.output_tokens(name):,.0f} output tokens before reasoning"
        )
        if prices:
            cost = estimate.cost(name, *prices[name])
            total_cost += cost
            line += f"; at ${prices[name][0]}/${prices[name][1]} per million: ${cost:.4f}"
        lines.append(line)
    if prices:
        lines.append(
            f"total ${total_cost:.4f} before reasoning (default --max-cost: ${10 * total_cost:.4f})"
        )
    return "\n".join(lines)
