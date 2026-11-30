"""Every prompt the rewrite pipeline sends.

The system prompt (rules + the reader's level) is the same for every chunk of
a run, so providers can cache it. The source chunk always goes in the user
message, between <source> and </source>. Conditions:

  level-only   system prompt + the passage
  plan         + the words to avoid, the words that may stay (teach), and the
                 names/terms to keep exactly
  feedback     plan, then after each rejected attempt `feedback_message` with
               the scorer's verdict, as a further user turn
  best-of-n    N independent `plan` requests

PROMPT_VERSION is a hash of the templates below; it is logged with every run,
so changing any wording here is visible when runs are compared.
"""

from __future__ import annotations

import hashlib
import json
import re

from .check import Criteria, Verdict
from .plan import AVOID, TEACH, ChunkPlan

LEVEL_ONLY, PLAN, FEEDBACK, BEST_OF_N = "level-only", "plan", "feedback", "best-of-n"
CONDITIONS = (LEVEL_ONLY, PLAN, FEEDBACK, BEST_OF_N)

SYSTEM = """\
You rewrite passages of Korean fiction for an adult learner of Korean, so that \
they can read the story with the vocabulary they already have.

The reader: {level}

Rules for the rewrite:
- Replace words the reader is unlikely to know with common words or short \
paraphrases that they will know. Simplify vocabulary first; simplify sentence \
structure only where that helps understanding.
- Keep every event, every speaker and every fact of the passage, in the same \
order. Do not summarise, skip or merge anything.
- Add nothing: no new details, no explanations, glosses, notes or commentary.
- Keep proper nouns (names of people, places, organisations) and invented or \
fantasy terms exactly as written, even when they are rare.
- Keep the narrative voice, point of view and tense. In dialogue, keep who is \
speaking, and keep each speaker's speech level (반말, 해요체, 합쇼체 and so on) \
and tone.
- Write natural, modern Korean, the way a contemporary novel is written, not \
stiff textbook sentences.
- Keep the paragraph breaks of the original, and keep dialogue inside its \
quotation marks.
- Keep roughly the original length. Paraphrases may make it a little longer, \
but not much.

The passage is given between <source> and </source>. Reply with the rewritten \
Korean text only: no title, no tags, no comments or explanations before or after it."""

LEVEL = (
    "they know roughly the {n:,} most common Korean words. Grammar (particles, "
    "endings, common auxiliary verbs) is not a problem for them; vocabulary is. "
    "Words much rarer than the {n:,} most common are probably unknown to them."
)

TASK = "Rewrite the passage below for this reader."

AVOID_BLOCK = """\
Words to avoid. The reader probably does not know these (dictionary forms; \
avoid every inflected form as well). Replace each one with a common word or a \
short paraphrase:
{words}"""

TEACH_BLOCK = """\
Words you may keep. The reader is learning these, so use them where the \
original does:
{words}"""

KEEP_BLOCK = """\
Names and terms to keep exactly as written:
{words}"""

SOURCE = "<source>\n{text}\n</source>"

FEEDBACK_HEAD = "An automatic check of your rewrite found problems:"
FB_COVERAGE = (
    "- Vocabulary: {cov:.1%} of the content words are known to the reader; "
    "the target is at least {target:.0%}."
)
FB_UNKNOWN = (
    "  These words in your rewrite are probably still unknown to the reader "
    "(dictionary form, times used): {words}"
)
FB_COVERAGE_OK = (
    "- Vocabulary is fine ({cov:.1%} known, target {target:.0%}); keep it at this level."
)
FB_LENGTH = (
    "- Length: your rewrite has {n} words (eojeol), {ratio:.2f} times the original's "
    "{m}; it should be between {lo:.2f} and {hi:.2f} times. {hint}"
)
FB_NAMES = "- Missing names or terms that must appear exactly as written: {words}"
FB_KOREAN = "- The rewrite must be written in Korean."
FEEDBACK_TAIL = (
    "Revise your rewrite to fix these problems while following all the rules: keep "
    "every event, speaker and fact. Reply with the complete revised Korean text only."
)

MAX_FEEDBACK_WORDS = 30

PROMPT_VERSION = hashlib.sha256(
    json.dumps(
        [SYSTEM, LEVEL, TASK, AVOID_BLOCK, TEACH_BLOCK, KEEP_BLOCK, SOURCE]
        + [FEEDBACK_HEAD, FB_COVERAGE, FB_UNKNOWN, FB_COVERAGE_OK, FB_LENGTH, FB_NAMES]
        + [FB_KOREAN, FEEDBACK_TAIL],
        ensure_ascii=False,
    ).encode()
).hexdigest()[:12]


def system_prompt(level_n: int) -> str:
    return SYSTEM.format(level=LEVEL.format(n=level_n))


def _bullets(words: list[str]) -> str:
    return "\n".join(f"- {w}" for w in words)


def user_message(condition: str, text: str, plan: ChunkPlan) -> str:
    parts = [TASK]
    if condition != LEVEL_ONLY:
        if avoid := plan.lemmas(AVOID):
            parts.append(AVOID_BLOCK.format(words=_bullets(avoid)))
        if teach := plan.lemmas(TEACH):
            parts.append(TEACH_BLOCK.format(words=_bullets(teach)))
        if keep := plan.must_keep:
            parts.append(KEEP_BLOCK.format(words=_bullets(keep)))
    parts.append(SOURCE.format(text=text))
    return "\n\n".join(parts)


def feedback_message(v: Verdict, plan: ChunkPlan, criteria: Criteria) -> str:
    lines = [FEEDBACK_HEAD]
    if "coverage" in v.failed:
        lines.append(FB_COVERAGE.format(cov=v.coverage, target=criteria.target_coverage))
        if v.unknown:
            shown = v.unknown[:MAX_FEEDBACK_WORDS]
            words = ", ".join(f"{u['lemma']} ({u['count']})" for u in shown)
            if len(v.unknown) > len(shown):
                words += f", and {len(v.unknown) - len(shown)} more"
            lines.append(FB_UNKNOWN.format(words=words))
    else:
        lines.append(FB_COVERAGE_OK.format(cov=v.coverage, target=criteria.target_coverage))
    if "length" in v.failed:
        hint = "Make it shorter." if v.length_ratio > 1 else "Do not leave anything out."
        lines.append(
            FB_LENGTH.format(
                n=v.eojeol,
                ratio=v.length_ratio,
                m=plan.eojeol,
                lo=criteria.min_length_ratio,
                hi=criteria.max_length_ratio,
                hint=hint,
            )
        )
    if v.missing:
        lines.append(FB_NAMES.format(words=", ".join(v.missing)))
    if "korean" in v.failed:
        lines.append(FB_KOREAN)
    lines += ["", FEEDBACK_TAIL]
    return "\n".join(lines)


_FENCE = re.compile(r"^```[\w-]*\n(.*?)\n```$", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)
_TAGS = re.compile(r"</?(source|rewrite|output)>")


def clean_output(raw: str) -> str:
    """Strip what models add around the text despite the instructions: a
    reasoning block (<think>, local models), a code fence, echoed tags."""
    text = _THINK.sub("", raw).strip()
    if m := _FENCE.match(text):
        text = m.group(1).strip()
    return _TAGS.sub("", text).strip()


def prompt_hash(system: str, messages: list[dict]) -> str:
    blob = json.dumps({"system": system, "messages": messages}, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]
