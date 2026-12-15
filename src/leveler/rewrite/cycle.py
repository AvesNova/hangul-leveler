"""A retelling as a fixed loop of single-purpose tools (owner's design, 2026-12-15).

Every tool is one model call with one job. Code measures the text, builds each tool's input
and decides whether another cycle runs; it never keeps, refuses, restores or chooses text.

  simplify     writes the whole section again from its lines, each rated for this reader
               (`prose`: the reply is free prose; else one line of JSON per line)
  naturalise   writes the whole section again as natural Korean, without the source
  check facts  reads the original and the retelling, labelled only A and B, and lists the
               differences in content with their kind
  fix facts    only after a serious difference: writes the whole section again with those
               corrected and nothing else changed (`fixer` "replace": quotes each passage
               to change and gives its replacement, and code puts the replacement in the
               quoted passage's place); the check then runs once more

A cycle is simplify, naturalise, check (and fix). Cycles run from the original until the
section's rate is at most `accept_high` with no serious difference open, `max_cycles` at
most; the last text is the retelling whatever its rate.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from leveler.learner.repeat_curve import PlacedUnit

from .attempt import paragraphs_of
from .difficulty import Difficulty, SectionScorer
from .prompts import numbered
from .roles import CHECKER, EDITOR, REWRITER, Calls
from .style import pronoun_rate

# taps per 100 eojeol of a line, outside the words to keep: up to this, the line's rating
RATINGS = ((4.5, "EASY"), (10.0, "A LITTLE HARD"), (20.0, "HARD"), (float("inf"), "MUCH TOO HARD"))
# a sentence ends at . ? ! … with any closing quotes or brackets after it, which stay with it
SENTENCE_END = re.compile(r"([.?!…][\"'”’」』)]*)\s+")
# kinds of difference the fact fixer is called for; the others are recorded only
SERIOUS_KINDS = ("event", "person", "meaning")
DIFFERENCE_KINDS = (*SERIOUS_KINDS, "detail", "nuance", "wording")

SIMPLIFY_SYSTEM = """\
You make a section of a Korean novel readable for this reader by changing as little of it as \
possible:

<reader>
{reader}
</reader>

You are given the section as it stands, one sentence to a line in <rated_lines>, paragraph by \
paragraph. A program that knows exactly which words this reader knows has rated every line:
- EASY: the reader can read this line. Leave it as it is, unless a small change is needed \
for it to join what you rewrote.
- A LITTLE HARD: one word or so is in the reader's way. A small change is enough.
- HARD: several words the reader does not know. Reword it.
- MUCH TOO HARD: the reader would be lost. Tell it again in plain words.

Write out the whole section again, putting your work where the ratings say:
- Change as little as needed. Keep the sentences as they are wherever the reader can read \
them. Where a line is hard, do not just swap its words in place: write the sentence again so \
that it reads naturally with words the reader knows.
- A new word the reader does not know gains nothing. Where a thing has no easy word, say \
what happens in plain words, not a description of the word. A detail that cannot be told \
simply may be told more generally ("a glass knife" for a rare kind of blade).
- Everything must still be told: the same events, speakers, speech levels and facts, in the \
same order. The section must read as one piece of natural Korean prose.
- Names stay as they are. No English.

{reply}"""
SIMPLIFY_REPLY_JSON = (
    "One line stays one line. Reply in JSON: `lines` holds every line in order with its "
    "`line` number and its `text`."
)
SIMPLIFY_REPLY_PROSE = (
    "You may join sentences or split them as the prose needs. Keep the paragraphs: one "
    "paragraph for each paragraph of the section, in the same order, with a blank line "
    "between paragraphs. Reply with the text of the section only: no numbers, ratings, "
    "titles or comments."
)
LINES_SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"line": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["line", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["lines"],
    "additionalProperties": False,
}

NATURALISE_SYSTEM = """\
You are a Korean novelist. You are given a section of a novel in Korean that was retold in \
easy words for this reader, who is still learning the language:

<reader>
{reader}
</reader>

The words are right for this reader, but the prose may be stiff and read like a \
translation: 그 and 그녀 standing for people, English sentence order, subjects repeated where \
Korean leaves them out, the same ending sentence after sentence, explanations where a novel \
would simply tell.

Write the section again as you would have written it yourself: the same moments, in plain, \
natural modern Korean novel prose. That is your whole job.

- Call a person by name or leave the subject out, as Korean does; hardly any 그 or 그녀.
- Keep the words as easy as they are: use the words already in the text, or words this \
reader knows. Do not bring in a literary or rare word because it is the natural one: find \
the natural sentence that does not need it.
- The words listed as words to keep are there on purpose: they stay.
- No harder grammar and no longer sentences than the text has now.
- Every fact and its order, who says what, each speaker's speech level, the names: exactly \
as given. Add nothing and drop nothing. A paragraph stays one paragraph.
- No English.

Reply in JSON: `paragraphs` holds every paragraph of the section in order, each one complete."""
PARAGRAPHS_SCHEMA = {
    "type": "object",
    "properties": {"paragraphs": {"type": "array", "items": {"type": "string"}}},
    "required": ["paragraphs"],
    "additionalProperties": False,
}

CHECK_SYSTEM = """\
You compare two tellings of the same passage of a novel, both in Korean: <text_a> and \
<text_b>, with their paragraphs numbered. One of them may be shorter and written in simpler \
words. That is expected and is not a difference.

List every difference in content between the two, each with its kind:
- `event`: an event, action, line of speech or fact that matters to the story is in one text \
and not in the other;
- `person`: a different person does, says or thinks something;
- `meaning`: the two say different things: another number, place, time, cause or order of \
events, a line of speech that means something else, a statement turned into its opposite;
- `detail`: a detail of description that the story does not depend on is in one text only;
- `nuance`: a character is shown with a somewhat different attitude, feeling or intention;
- `wording`: a plainer or more general word for the same thing ("a knife" for a kind of \
knife).

Do not list: other words that mean the same, a name where the other text has a pronoun, \
sentence order within one moment, paragraphs divided differently, or anything about style. \
When you are not sure that two passages say different things, leave it out.

Reply in JSON: `differences` holds one item per difference with its `kind`, `where` \
(`only_in_a`, `only_in_b` or `changed`), the `paragraph` number in text A (in text B when it \
is only there), and `a` and `b`: in a short English phrase each, what that text says there \
(or "nothing"). `note` says in a sentence how alike the two texts are."""
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "differences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": list(DIFFERENCE_KINDS)},
                    "where": {"type": "string", "enum": ["only_in_a", "only_in_b", "changed"]},
                    "paragraph": {"type": "integer"},
                    "a": {"type": "string"},
                    "b": {"type": "string"},
                },
                "required": ["kind", "where", "paragraph", "a", "b"],
                "additionalProperties": False,
            },
        },
        "note": {"type": "string"},
    },
    "required": ["differences", "note"],
    "additionalProperties": False,
}

FIX_SYSTEM = """\
You correct a retelling of one section of a Korean novel. It was retold in easy words for \
this reader:

<reader>
{reader}
</reader>

You are given the original section in <original>, the retelling in <retelling>, and in \
<errors> the places where a checker found that the retelling tells something else than the \
original, or leaves out or adds something that matters.

Correct each error, so that the retelling tells there what the original tells: in words \
this reader knows, in natural Korean that fits the sentences around it. Change nothing else: \
every other sentence stays exactly as it is, character for character. Names stay as they \
are. No English.

Reply in JSON: `paragraphs` holds every paragraph of the corrected retelling in order, each \
one complete."""


REPLACE_SYSTEM = """\
You correct a retelling of one section of a Korean novel. It was retold in easy words for \
this reader:

<reader>
{reader}
</reader>

You are given the original section in <original>, the retelling in <retelling>, and in \
<errors> the places where a checker found that the retelling tells something else than the \
original, or leaves out or adds something that matters.

Correct each error with a replacement: quote the passage of the retelling that has to change \
(`old`: copied from the retelling exactly, character for character, as short as the \
correction allows but long enough to be found only once: a clause, a sentence or a few \
sentences within one paragraph) and write what stands there instead (`new`). The new passage \
tells what the original tells there, in words this reader knows, in natural Korean that fits \
the sentences around it. To add something that is missing, quote the sentence it belongs \
next to and give that sentence with the addition. Everything you do not quote stays as it \
is. Names stay as they are. No English.

Reply in JSON: `replacements` holds one item per correction with its `old` and its `new`."""
REPLACEMENTS_SCHEMA = {
    "type": "object",
    "properties": {
        "replacements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                "required": ["old", "new"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["replacements"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class CycleSettings:
    prose: bool  # the simplifier replies in free prose (else one line of JSON per line)
    accept_high: float = 4.5  # expected taps per 100 eojeol at which the cycles stop
    max_cycles: int = 4
    fixer: str = "whole"  # "whole": the fact fixer writes the section again; "replace"


@dataclass
class Bench:
    """What the tools of one section work with."""

    calls: Calls
    scorer: SectionScorer
    reader: str  # the reader's description, with the words they know (level.py)
    names: tuple[str, ...]
    keep: frozenset[str]  # lemmas the vocabulary plan keeps: their taps do not rate a line
    section: str  # its id, for the call log
    source: list[str]
    settings: CycleSettings
    randomness: random.Random  # which of the two texts the checker sees as text A
    # the content units within one section's length before the section (units_before)
    units_before: tuple[PlacedUnit, ...]


@dataclass
class Cycled:
    """The retelling and how it came about."""

    paragraphs: list[str]
    steps: list[dict] = field(default_factory=list)  # every text, measured
    checks: list[dict] = field(default_factory=list)  # every fact check
    cycles: int = 0
    stopped: str = ""  # "in range" | "cap"


def sentences(paragraph: str) -> list[str]:
    return [s for s in SENTENCE_END.sub(r"\1\n", paragraph).split("\n") if s.strip()]


def rated_lines(
    scorer: SectionScorer,
    lines: list[list[str]],
    keep: frozenset[str],
    numbers: bool,
    units_before: Sequence[PlacedUnit],
) -> str:
    """The section's lines, paragraph by paragraph, each with the rating of its expected taps
    per 100 eojeol outside the words to keep (`numbers`: and its number in the section), scored
    after `units_before` (the content units within one section's length before the section)."""
    difficulty = scorer.difficulty([" ".join(paragraph) for paragraph in lines], units_before)
    bounds, position = [], 0
    for paragraph in lines:
        for line in paragraph:
            position += len(line.split())
            bounds.append(position)
    taps = [0.0] * len(bounds)
    line = 0
    for word in sorted(difficulty.words, key=lambda word: word.eojeol):
        while line < len(bounds) - 1 and word.eojeol >= bounds[line]:
            line += 1
        if word.lemma not in keep:
            taps[line] += word.tap
    blocks, number = [], 0
    for paragraph in lines:
        block = []
        for text in paragraph:
            eojeol = bounds[number] - (bounds[number - 1] if number else 0)
            density = 100 * taps[number] / max(eojeol, 1)
            rating = next(label for bound, label in RATINGS if density <= bound)
            block.append(f"{f'{number + 1} ' if numbers else ''}{rating}: {text}")
            number += 1
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def _names_part(bench: Bench) -> list[str]:
    return [f"<names>\n{', '.join(bench.names)}\n</names>"] if bench.names else []


def simplify(bench: Bench, paragraphs: list[str]) -> list[str]:
    lines = [sentences(paragraph) for paragraph in paragraphs]
    prose = bench.settings.prose
    system = SIMPLIFY_SYSTEM.format(
        reader=bench.reader, reply=SIMPLIFY_REPLY_PROSE if prose else SIMPLIFY_REPLY_JSON
    )
    view = rated_lines(bench.scorer, lines, bench.keep, not prose, bench.units_before)
    content = "\n\n".join([*_names_part(bench), f"<rated_lines>\n{view}\n</rated_lines>"])
    messages = [{"role": "user", "content": content}]
    if prose:
        return paragraphs_of(bench.calls.text(REWRITER, system, messages, bench.section).text)
    reply = bench.calls.json(REWRITER, system, messages, bench.section, LINES_SCHEMA)
    new = {item["line"] - 1: " ".join(item["text"].split()) for item in reply["lines"]}
    rewritten, number = [], 0
    for paragraph in lines:
        # a line the reply does not give is a line the model left as it was
        rewritten.append(
            " ".join(new.get(number + index) or line for index, line in enumerate(paragraph))
        )
        number += len(paragraph)
    return rewritten


def naturalise(bench: Bench, paragraphs: list[str]) -> list[str]:
    parts = _names_part(bench)
    if bench.keep:
        parts.append(f"<words_to_keep>\n{', '.join(sorted(bench.keep))}\n</words_to_keep>")
    parts.append("<text>\n" + "\n\n".join(paragraphs) + "\n</text>")
    reply = bench.calls.json(
        EDITOR,
        NATURALISE_SYSTEM.format(reader=bench.reader),
        [{"role": "user", "content": "\n\n".join(parts)}],
        bench.section,
        PARAGRAPHS_SCHEMA,
    )
    return _paragraphs(reply)


def check_facts(bench: Bench, paragraphs: list[str]) -> dict:
    """The checker's differences between the original and `paragraphs`, each also told from
    the retelling's side (`retelling`: "left out", "added" or "changed") and marked `serious`
    when the fact fixer is to correct it."""
    original_is_a = bench.randomness.random() < 0.5
    first, second = (bench.source, paragraphs) if original_is_a else (paragraphs, bench.source)
    content = f"<text_a>\n{numbered(first)}\n</text_a>\n\n<text_b>\n{numbered(second)}\n</text_b>"
    reply = bench.calls.json(
        CHECKER, CHECK_SYSTEM, [{"role": "user", "content": content}], bench.section, CHECK_SCHEMA
    )
    original, retelling = ("a", "b") if original_is_a else ("b", "a")
    differences = []
    for difference in reply["differences"]:
        where = difference["where"]
        differences.append(
            {
                **difference,
                "retelling": "changed"
                if where == "changed"
                else "left out"
                if where == f"only_in_{original}"
                else "added",
                "original_says": difference[original],
                "retelling_says": difference[retelling],
                "serious": difference["kind"] in SERIOUS_KINDS,
            }
        )
    return {"original": original, "differences": differences, "note": reply["note"]}


def _fix_request(bench: Bench, paragraphs: list[str], errors: list[dict]) -> str:
    listed = "\n".join(
        f"- ({error['retelling']}, paragraph {error['paragraph']}) the original: "
        f"{error['original_says']}; the retelling: {error['retelling_says']}"
        for error in errors
    )
    return (
        "\n\n".join(_names_part(bench) + [f"<original>\n{numbered(bench.source)}\n</original>"])
        + f"\n\n<retelling>\n{numbered(paragraphs)}\n</retelling>\n\n<errors>\n{listed}\n</errors>"
    )


def replace_passages(
    paragraphs: list[str], replacements: list[dict]
) -> tuple[list[str], list[dict]]:
    """`paragraphs` with each replacement's `new` in the place of its `old`, and the
    replacements that could not be placed: an `old` that no paragraph has, or that is found
    more than once. Spaces are compared as single spaces."""
    paragraphs = [" ".join(paragraph.split()) for paragraph in paragraphs]
    unplaced = []
    for replacement in replacements:
        old, new = (" ".join(replacement[key].split()) for key in ("old", "new"))
        found = [index for index, paragraph in enumerate(paragraphs) if old and old in paragraph]
        if len(found) != 1 or paragraphs[found[0]].count(old) != 1:
            unplaced.append(replacement)
            continue
        paragraphs[found[0]] = paragraphs[found[0]].replace(old, new)
    return [paragraph for paragraph in paragraphs if paragraph], unplaced


def fix_facts_by_replacement(
    bench: Bench, paragraphs: list[str], errors: list[dict]
) -> tuple[list[str], list[dict]]:
    """The fact fixer as quoted passages and their replacements, placed by code; a passage
    that cannot be found is asked for once more. Returns the text and what was still not
    placed."""
    system = REPLACE_SYSTEM.format(reader=bench.reader)
    messages = [{"role": "user", "content": _fix_request(bench, paragraphs, errors)}]
    reply = bench.calls.text(REWRITER, system, messages, bench.section, REPLACEMENTS_SCHEMA)
    fixed, unplaced = replace_passages(paragraphs, json.loads(reply.text)["replacements"])
    if unplaced:
        quoted = "\n".join(f"- {item['old']}" for item in unplaced)
        again = (
            "These quoted passages are not in the retelling exactly once, so they could not "
            f"be replaced:\n{quoted}\n\nThe retelling as it stands now is below. Give those "
            "replacements again, each `old` copied exactly from it.\n\n"
            f"<retelling>\n{numbered(fixed)}\n</retelling>"
        )
        messages += [
            {"role": "assistant", "content": reply.text},
            {"role": "user", "content": again},
        ]
        reply = bench.calls.text(REWRITER, system, messages, bench.section, REPLACEMENTS_SCHEMA)
        fixed, unplaced = replace_passages(fixed, json.loads(reply.text)["replacements"])
    return fixed, unplaced


def fix_facts(bench: Bench, paragraphs: list[str], errors: list[dict]) -> list[str]:
    content = _fix_request(bench, paragraphs, errors)
    reply = bench.calls.json(
        REWRITER,
        FIX_SYSTEM.format(reader=bench.reader),
        [{"role": "user", "content": content}],
        bench.section,
        PARAGRAPHS_SCHEMA,
    )
    return _paragraphs(reply)


def _paragraphs(reply: dict) -> list[str]:
    return [" ".join(text.split()) for text in reply["paragraphs"] if text.strip()]


def unchanged_share(before: list[str], after: list[str]) -> float:
    """The share of `after`'s eojeol in sentences that `before` has word for word."""
    earlier = {line for paragraph in before for line in sentences(paragraph)}
    lines = [line for paragraph in after for line in sentences(paragraph)]
    same = sum(len(line.split()) for line in lines if line in earlier)
    return same / max(sum(len(line.split()) for line in lines), 1)


def cycle_retelling(bench: Bench) -> Cycled:
    result = Cycled(list(bench.source))

    def step(kind: str, cycle: int, paragraphs: list[str]) -> Difficulty:
        difficulty = bench.scorer.difficulty(paragraphs, bench.units_before)
        result.steps.append(
            {
                "kind": kind,
                "cycle": cycle,
                "rate": round(difficulty.rate, 2),
                "expected_taps": round(difficulty.expected_taps, 2),
                "eojeol": difficulty.eojeol,
                "pronouns_per_100_eojeol": round(pronoun_rate(paragraphs), 2),
                "unchanged_share": round(unchanged_share(result.paragraphs, paragraphs), 3),
                "paragraphs": paragraphs,
            }
        )
        result.paragraphs = paragraphs
        return difficulty

    def check(cycle: int, after: str) -> list[dict]:
        found = check_facts(bench, result.paragraphs)
        result.checks.append({"cycle": cycle, "after": after, **found})
        return [difference for difference in found["differences"] if difference["serious"]]

    step("original", 0, result.paragraphs)
    for cycle in range(1, bench.settings.max_cycles + 1):
        result.cycles = cycle
        step("simplify", cycle, simplify(bench, result.paragraphs))
        difficulty = step("naturalise", cycle, naturalise(bench, result.paragraphs))
        serious = check(cycle, "naturalise")
        if serious:
            if bench.settings.fixer == "replace":
                fixed, unplaced = fix_facts_by_replacement(bench, result.paragraphs, serious)
                result.checks[-1]["replacements_not_placed"] = unplaced
            else:
                fixed = fix_facts(bench, result.paragraphs, serious)
            difficulty = step("fix", cycle, fixed)
            serious = check(cycle, "fix")
        if difficulty.rate <= bench.settings.accept_high and not serious:
            result.stopped = "in range"
            return result
    result.stopped = "cap"
    return result
