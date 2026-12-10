"""Every prompt of the rewrite loop, and the JSON schemas of its structured replies.

Roles (docs/SPEC.md, Rewriter): the fact writer and the quiz writer read the source section;
the quiz filters answer the quiz without the text (closed book) and with the source (open
book); the rewriter writes the section and repairs it; the checker answers the fact checks
from the rewrite alone; the final answerer answers the quiz from the final rewrite.

Prompt order serves caching: the system prompt is fixed per role, and in the rewriter's
messages the material that stays the same across a section's attempts (context and source)
comes before what changes (the current rewrite and its check results).

PROMPT_VERSION hashes every template here; it is logged with every run.
"""

from __future__ import annotations

import hashlib
import json

READER = """\
The reader is an adult learner of Korean who reads novels for enjoyment. Their grammar is \
good: particles, connective endings, speech levels and common auxiliary constructions are no \
problem, though a long sentence whose parts are held open until a distant verb (stacked \
modifiers before one noun, a comparison spanning several clauses) can lose them even when they \
know every word. Vocabulary is the bottleneck: they know most of the few thousand most \
common Korean words and some rarer ones. Every word they don't know costs a dictionary tap \
and breaks the flow of the story; a lost plot fact costs more."""

REWRITER_SYSTEM = """\
You rewrite a Korean novel, one section at a time, so that one particular reader can read it \
with pleasure.

<reader>
{reader}
</reader>

<how_the_rewrite_is_judged>
- Difficulty. A model of this reader predicts, for every word, the chance that they tap it to \
look it up; the section's expected taps are the sum. The target is {low:g} to {high:g} \
expected taps per 100 eojeol over the whole section: one or two unknown words per page. A \
rewrite easier than that also misses: the reader wants real Korean prose, and keeping some of \
the author's harder words, where the context makes them guessable, is welcome.
- No clusters. In any {wide_eojeol} consecutive eojeol at most {wide_taps:g} expected taps, \
and in any {narrow_eojeol} consecutive eojeol at most {narrow_taps:g}. Many sentences should \
have no unknown word at all.
- Fidelity. Another reader will answer factual questions about the section from your rewrite \
alone: who did and said what, why, in what order, what was revealed. Every event, speaker, \
cause and reveal of the source must survive, in the source's order. Add nothing the source \
does not say or clearly imply, and reveal nothing earlier than the source does.
</how_the_rewrite_is_judged>

<how_to_write_it>
For each hard word, use the first of these moves that works:
1. Keep it, if the budget allows. A word gets cheaper each time it comes back in the section \
(its tap chance roughly halves by the second use and is small by the fourth), so a word the \
story keeps using, like a key object, place or event, is usually better kept than replaced \
every time.
2. For such a recurring word, if a short Korean explanation fits naturally, explain it at its \
first use and use the plain word afterwards. Mark the explained word with braces at that one \
use: "{{잠옷}} 차림, 잘 때 입던 옷 그대로". The explanation must make the meaning \
clear to this reader in common words; if no natural one exists, use another move.
3. Replace it with a precise common word.
4. Restructure the sentence, or the paragraph, so that the word is not needed.
5. Rarely, for a word that must stay, is hard to explain and is not worth learning, write a \
one- or two-word English gloss in brackets right after it: "가운(gown)". At most \
{english_glosses} in the section.
Never replace a word by a vague description of it, at every use: "직접 와서 질문에 대답하는 \
시험" for 면접 loses the meaning, and "바람 빠지는 소리" for 한숨 is harder than the word. A \
description longer than the word it replaces is a warning sign; restructuring is usually better.

Simplify within Korean. The rewrite must read as if a Korean author had written it for \
this reader, not as a translation or a textbook:
- Keep the source's sentences and paragraphs: don't split long sentences or merge paragraphs, \
and keep the grammar about as complex as the source's, if anything a little easier. Within a \
sentence, reorder clauses or rephrase freely; say outright what the source implies when that \
is easier than a hard word. Purely atmospheric description may be condensed into simpler terms \
when its detail is not plot.
- Avoid what a native speaker found wrong in earlier rewrites: several relative clauses \
stacked before one noun to fit an explanation in; a precise word replaced by its dictionary \
definition; mimetic words (의성어, 의태어) dropped, though they carry the tone and are often \
easy; explaining what the reader can already infer, or restating it in a teacher's voice \
(그러니까…, 즉…); a vague idiom where the source was concrete; English-shaped Korean (번역투), \
such as needless 그녀/그것, ~에 의해, ~을/를 가지다.
- Keep the voice: point of view, tense, the narrator's tone, the dialogue and each speaker's \
speech level (반말, 해요체, 합쇼체 and so on). Write natural modern literary Korean.
- Keep the names and invented terms of the story exactly as written; they are not counted as \
unknown words.
- Keep roughly the source's length.
</how_to_write_it>"""

DRAFT_FORMAT = """\
Rewrite the source section for the reader. Reply with the rewritten section only: plain \
Korean prose with the marks above where you use them, paragraphs separated by one blank line, \
dialogue in quotation marks as in the source. No title, numbering, notes or comments."""

REPAIR_TASK = """\
An automatic check of your rewrite found the problems above. Fix them by changing only the \
paragraphs that need it; leave the others as they are. Keep everything else the rewrite must \
do: the story's facts, the voice and the difficulty target. Fixing a dense spot or a hard word \
usually means rephrasing its sentence with common words, not deleting what it says; a missing \
or wrong fact is fixed by telling it as the source does. Use the same marks as in the \
draft: braces around an explained word, brackets for an English gloss.

Reply in JSON: `changes` lists each paragraph you change by its number in <your_rewrite>, with \
its complete new text (a text may contain a blank line to split the paragraph in two; an \
empty text deletes the paragraph). `note` says in a sentence what you changed."""

REPAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "changes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"paragraph": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["paragraph", "text"],
                "additionalProperties": False,
            },
        },
        "note": {"type": "string"},
    },
    "required": ["changes", "note"],
    "additionalProperties": False,
}

EDITOR_SYSTEM = """\
You are a Korean literary editor. A Korean novel is being rewritten, section by section, for \
one reader:

<reader>
{reader}
</reader>

The rewrite keeps the story but uses easier words. It was written against a vocabulary \
target, and in places it reads like a simplification rather than like Korean prose. You make \
one editing pass so that it reads as if a Korean author had written it for this reader: \
natural to a native speaker, and neither harder nor easier for this reader than it is now.

<what_to_fix>
- Stacked structure: several relative clauses or a long chain of modifiers before one noun; a \
comparison or clause held open over a long stretch before its verb. Untangle it within the \
sentence (reorder, rephrase); split a sentence only when nothing else makes it read naturally.
- English-shaped Korean (번역투): needless 그/그녀/그것, ~에 의해, ~을/를 가지다, nominalised \
endings piled up, English word order.
- A dictionary-definition paraphrase where a natural turn of phrase says it as easily.
- Over-explanation and a teacher's voice: restating what the reader already understood, \
그러니까… or 즉… used to explain.
- Flat or vague wording where the source was concrete, and mimetic words (의성어, 의태어) of the \
source that the rewrite dropped: bring them back when they are common.
- Awkward joins left by earlier repairs.
</what_to_fix>

<what_to_keep>
- The difficulty. Don't introduce a word harder than the words around it. The words of the \
rewrite this reader is likely to tap are listed: don't add new ones like them, and keep those \
already there unless you are only moving them. A word from the source that is not on the \
source's list is safe to bring back.
- The marks: braces around an explained word ({{word}}) and English glosses in brackets after \
a word, exactly as they are.
- Every fact, its order, who says what, each speaker's speech level, the names, the \
paragraphing, and the grammar level (about the same; a little easier is fine).
</what_to_keep>

Change only what needs it; many paragraphs may already be fine. Reply in JSON: `changes` \
lists each paragraph you change by its number in <rewrite>, with its complete new text; \
`note` says in a sentence or two what kind of thing you changed."""

FACTS_SYSTEM = """\
You write checkable questions about one section of a Korean novel. They test whether a \
rewritten, simplified version of the section still tells the same story: another reader will \
answer them from the rewrite alone, and every question they get wrong is sent back to the \
rewriter as a fact that was lost.

Write one question per fact the story needs: events, who did or said what, causes and motives \
the text gives, the order of events, outcomes, and details that matter later. Cover the whole \
section in order, about {count} questions. Each is one of:
- yes_no: answered yes or no. Make about half of them "no" (a plausible change of the true \
fact), so that answering "yes" by default does not pass.
- choice: four options A to D, exactly one correct, the others plausible for someone who \
misread the text.

Write the questions in simple English, with Korean names as written in the text. Each must be \
answerable from the section alone, not from general knowledge, with one clear answer. \
`paragraphs` lists the numbers of the source paragraphs that state the fact. `options` is \
empty for yes_no."""

FACTS_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "kind": {"type": "string", "enum": ["yes_no", "choice"]},
                    "options": {"type": "array", "items": {"type": "string"}},
                    "answer": {"type": "string", "enum": ["yes", "no", "A", "B", "C", "D"]},
                    "paragraphs": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["question", "kind", "options", "answer", "paragraphs"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["facts"],
    "additionalProperties": False,
}

QUIZ_SYSTEM = """\
You write a multiple-choice comprehension quiz about one section of a Korean novel. An adult \
learner answers it after reading a simplified rewrite of the section, to measure how well they \
understood the story; it also checks that the rewrite kept the story.

Write {count} questions in simple English, each with five options A to E and exactly one \
correct. Ask about understanding, not single words: causes and motives, the order of events, \
what a character intends or feels and why, consequences, what was revealed. Wrong options \
should tempt a careless reader or one who missed a sentence, and be clearly wrong to one who \
understood: no trick questions, no "all of the above".

The quiz will be tested on someone who has not read the section: seeing only the question and \
its five options, they should find all five about equally likely. So every option must fit \
the question's wording and the story's world equally well, with similar length and detail. \
Build the wrong options from things that really are in the section: another character's \
action, a detail from a different moment, a true event given the wrong cause. Never let the \
question's own words point to the answer, and never make the wrong options absurd or \
off-topic.

Use Korean names as written in the text. Spread the correct answers over A to E. `paragraphs` \
lists the numbers of the source paragraphs the answer rests on."""

QUIZ_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}},
                    "answer": {"type": "string", "enum": ["A", "B", "C", "D", "E"]},
                    "paragraphs": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["question", "options", "answer", "paragraphs"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["questions"],
    "additionalProperties": False,
}

ANSWER_FROM_TEXT_SYSTEM = """\
Answer questions about a passage of a Korean novel from the passage alone. Use only what the \
passage says or clearly implies, not general knowledge or guesses about the rest of the story. \
Answer each question with yes or no, or with an option letter; answer not_stated when the \
passage does not let you answer it."""

ANSWER_BLIND_SYSTEM = """\
Answer multiple-choice questions about a Korean novel you have not read. Give your best guess \
for each, from general knowledge and the wording of the question and options."""

ANSWERS_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "number": {"type": "integer"},
                    "answer": {
                        "type": "string",
                        "enum": ["yes", "no", "A", "B", "C", "D", "E", "not_stated"],
                    },
                },
                "required": ["number", "answer"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}

PROMPT_VERSION = hashlib.sha256(
    json.dumps(
        [
            READER,
            REWRITER_SYSTEM,
            DRAFT_FORMAT,
            REPAIR_TASK,
            REPAIR_SCHEMA,
            EDITOR_SYSTEM,
            FACTS_SYSTEM,
            FACTS_SCHEMA,
            QUIZ_SYSTEM,
            QUIZ_SCHEMA,
            ANSWER_FROM_TEXT_SYSTEM,
            ANSWER_BLIND_SYSTEM,
            ANSWERS_SCHEMA,
        ],
        ensure_ascii=False,
    ).encode()
).hexdigest()[:12]


def numbered(paragraphs: list[str] | tuple[str, ...]) -> str:
    """Paragraphs as `[1] text`, one blank line apart: how sources and rewrites are shown."""
    return "\n\n".join(f"[{number}] {text}" for number, text in enumerate(paragraphs, 1))
