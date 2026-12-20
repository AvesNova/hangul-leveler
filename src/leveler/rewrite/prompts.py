"""Every prompt of the rewrite loop, and the JSON schemas of its structured replies.

Roles (docs/SPEC.md, Rewriter): the fact writer and the quiz writer read the source section
(the quiz writer also evens out the options of questions whose answer stands out by length);
the quiz filters answer the quiz without the text (closed book) and with the source (open
book); the rewriter writes the section and repairs it; the checker answers the fact checks
from the rewrite alone; the final answerer answers the quiz from the final rewrite.

Prompt order serves caching (loop.py): the system prompt is fixed per role for a run, and in
the rewriter's messages what is shared by every section of a chapter (the book and its names)
comes first, then the section (context and source), then what changes with each attempt (the
current rewrite and its check results). Every rewriter call uses the same reply schema, because
the schema is part of the cached prefix.

PROMPT_VERSION hashes every template here; it is logged with every run.
"""

from __future__ import annotations

import hashlib
import json

SCENE_BREAK_LINE = "* * *"  # as book files mark a scene break

READER = """\
The reader is an adult learner of Korean who reads novels for enjoyment. Their grammar is \
good: particles, connective endings, speech levels and common auxiliary constructions are no \
problem, though a long sentence whose parts are held open until a distant verb (stacked \
modifiers before one noun, a comparison spanning several clauses) can lose them even when they \
know every word. Vocabulary is the bottleneck: they know most of the few thousand most \
common Korean words and some rarer ones. Every word they don't know costs a dictionary tap \
and breaks the flow of the story; a lost plot fact costs more."""

CHANGES_SCHEMA = {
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

# --- the plan arm (planned.py): code chooses the words, the rewriter writes the prose --------

READER_LEVEL = """\
By how common a word is in Korean (frequency rank in a large corpus), the share of words they \
know is about: {bands}. Rarer words they mostly do not know. A Sino-Korean or loan word is not \
easier for them than its rank suggests unless it is close to an English word.

Examples from a model fitted on this reader's quiz answers and dictionary taps.
Words they almost surely know: {known}.
Words they may or may not know (about even odds): {edge}.
Words they almost surely do not know: {unknown}."""

KNOWN_WORDS = """\
The words this reader knows, from the same model: every common Korean word it gives a chance \
of {bound:.0%} or more of being known, in dictionary form, in bands from the surest to the \
least sure, the surest first within a band. This list is the reader's vocabulary: a word that \
is not on it (and is not a name) the reader probably does not know.

{bands}"""

PLAN_REWRITER_SYSTEM = """\
You retell a Korean novel, one section at a time, for one particular reader.

<reader>
{reader}
</reader>

<the_task>
Think of a storyteller who knows this story by heart and tells it to one listener, in the \
words that listener knows. You are not editing the source text, and nothing is gained by \
leaving its wording untouched: you tell the same story anew, in natural Korean this reader \
reads with ease. Sentences of the source with their hard words swapped for easy ones are a \
failure even when every word is known, because a patched text reads badly. Build each \
sentence from the vocabulary the reader has.

What must survive is the story, not the author's style:
- The plot. Every event, cause and reveal of the source, in the source's order; who did and \
said what, and why. Another reader will answer factual questions about the section from your \
retelling alone. Add nothing the source does not say or clearly imply, and reveal nothing \
earlier than the source does.
- The characters. What each one is like and how each one talks: a bitter, crude, cruel or \
mocking character stays exactly that, with the same speech level (반말, 해요체, 합쇼체 and so \
on) and the same edge to their lines. What is spoken in the source is spoken in your \
retelling, by the same speaker. Never make a character blander or kinder than the source does.
- The world. The names and invented terms of the story exactly as written (they are not \
counted as unknown words), and the details of the setting that the story builds on.
- The point of view and the tense.
What need not survive: the author's sentence shapes, rhythm, imagery and choice of words. \
Ornate or atmospheric description is told plainly and may be shorter, as long as the reader \
still sees what it shows.
</the_task>

<vocabulary>
A model of this reader predicts, for every word, the chance that they tap it to look it up. \
The target is {low:g} to {high:g} expected taps per 100 eojeol: one or two unknown words per \
page. You cannot see that model, so with each section you are told what it says:
- Words to keep. Hard words the book keeps using, chosen for this reader to learn by meeting \
them. Each of them appears in your retelling, at the point of the story where the source uses \
it. Do not explain or gloss them.
- Words the reader probably does not know. The other hard words of the source. This is \
information about the reader, not a list of edits: tell the story so that it does not need \
these words. Where one of them has a common word that means the same and the sentence around \
it is already easy, that word is the simplest way; more often the sentence is told \
differently. A few may stay where nothing else says it: a concrete noun whose identity \
carries the image (an object, a garment, a food, an animal, a plant, a tool), a mimetic or \
onomatopoeic word (의성어, 의태어), a word a line of dialogue turns on. The reader can look up \
one or two words a page. List each one you left in `kept_words`, with the reason in a few \
words.
- Every other word of the source is one this reader knows.
The words you bring in yourself must be words this reader surely knows (see the examples \
above); when unsure, choose the plainer word. A synonym about as rare as the word it stands \
for gains nothing.
Never put a description in place of a word. A native speaker who read earlier rewrites found \
this is what made them harder to read than the original: descriptive clauses stacked before \
one noun ("마당의 낙엽을 긁어모을 때 쓰는, 끝이 여러 갈래로 갈라진 긴 도구를 들고" where "갈퀴를 \
들고" says it), a definition longer and vaguer than the word it replaces, and a mimetic word's \
sound or motion lost ("빗방울이 창문을 톡톡 두드렸다" turned into "빗방울이 창문에 가볍게 여러 \
번 부딪쳤다"). Keeping the word, or telling the moment another way, is better. Never add \
English to the text.
</vocabulary>

<the_prose>
- Write natural modern Korean, as a Korean author would for this reader: not a textbook, not \
a translation. No English-shaped Korean (번역투), such as needless 그녀/그것, ~에 의해, ~을/를 \
가지다.
- The sentences are yours: split, join and reorder them as the telling needs. Keep the grammar \
no harder than the source's.
- One paragraph for each paragraph of the source, in the same order, telling what that \
paragraph tells (the checks compare them paragraph by paragraph).
- Don't explain what the reader can infer, and no teacher's voice (그러니까…, 즉…).
- About the source's length, or somewhat shorter where description is told plainly. Never pad.
</the_prose>"""

TRANSLATED_SOURCE = """\

<the_source_is_a_translation>
The source is a Korean translation of an English novel, so the source itself is \
translated-sounding in places: frequent 그 and 그녀, English sentence shapes, English idioms \
carried over word for word. Do not carry these into the retelling. As in a novel written in \
Korean, call a character by name or leave the subject out, and say an idiom the way Korean \
says it.
</the_source_is_a_translation>"""

CLOSED_LIST = """\


<only_the_reader's_words>
Write with this reader's vocabulary only. Every noun, verb, adjective and adverb of your \
retelling is one of: a word on the list of words this reader knows, a name or invented term \
of the story, a word to keep. Before a word goes in, ask whether it is on that list; if it \
is not, the sentence is told with words that are. The few words of the source you leave in \
on purpose (and list in `kept_words`) are the only exception.
</only_the_reader's_words>"""

GUESSABLE_KEEPS = """\


<meeting_a_word_to_keep>
The reader learns a word to keep by meeting it where the story gives its meaning away. So \
where a word to keep first appears, tell the moment so that what happens right before or \
after shows what it means: what the thing is used for, what the action does, how someone \
reacts to it, all from what the source itself tells there. Around it use only the easiest \
words. This is not a gloss or a definition, and nothing is added that the source does not say.
</meeting_a_word_to_keep>"""

AVOID_WORDS = """\
Words this reader does not know that earlier retellings brought in. Do not use any of them:
"""

REDRAFT_TASK = """\
Above is your first retelling of the section, and the words in it that a program modelling \
this reader found too hard, by paragraph. Do not patch it. Now that you know which words \
this reader lacks, tell the whole section again from the source, from the first sentence, so \
that it never needs those words. Everything else asked of a retelling holds as before.

Reply in JSON: `changes` holds the whole new retelling, one item per paragraph in order, \
numbered from 1; `kept_words` lists every word from the reader's unknown words that is in \
it, with the reason; `note` says in a sentence what you told differently."""

PLAN_DRAFT_FORMAT = """\
Retell the source section for the reader: plain Korean prose, dialogue in quotation marks. \
Reply in JSON: `changes` holds the whole retelling, one item per paragraph in order, numbered \
from 1, each with its complete text (no title, numbering or comments in the text); \
`kept_words` lists each word from the reader's unknown words that you left in (dictionary \
form as listed) with the reason; `note` says in a sentence or two what was hardest to tell \
simply."""

PLAN_REPAIR_TASK = """\
An automatic check of your retelling found the points above. Fix them by changing only the \
paragraphs that need it; leave the others as they are, and keep everything else the retelling \
must do. A word the reader does not know is removed by telling its sentence another way or \
with a plainer word, not by describing it; a missing or wrong fact is fixed by telling it as \
the source does. No English in the text.

Reply in JSON: `changes` lists each paragraph you change by its number in <your_rewrite>, with \
its complete new text; `kept_words` lists every word from the reader's unknown words that is \
in the retelling after your changes, with the reason; `note` says in a sentence what you \
changed."""

PLAN_CHANGES_SCHEMA = {
    "type": "object",
    "properties": {
        "changes": CHANGES_SCHEMA["properties"]["changes"],
        "kept_words": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"word": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["word", "reason"],
                "additionalProperties": False,
            },
        },
        "note": {"type": "string"},
    },
    "required": ["changes", "kept_words", "note"],
    "additionalProperties": False,
}

# --- the one-job passes (retelling.py: ease, fix) --------------------------------------------

EASE_TASK = """\
One job now: make your retelling easier to read. A program that models what this reader \
knows found the words above in it, listed by paragraph: words the reader does not know, and \
less-known words that stand too close together. Tell each of those moments without the \
listed word: with an everyday word the reader knows, or by telling the sentence another way. \
Do not describe the word, and do not put another uncommon word in its place.

Change only the paragraphs listed, and nothing else in them: every fact, who says what, each \
speaker's speech level, the names and the words to keep stay exactly as they are. A paragraph \
stays one paragraph. No English in the text.

Reply in JSON: `changes` lists each paragraph you change by its number in <your_rewrite>, with \
its complete new text; `kept_words` is an empty list; `note` says in a sentence what you \
changed."""

FIX_TASK = """\
One job now: mend the points above, which an automatic check of your retelling found. For \
each one, read the source paragraphs it names and the same moment in your retelling. If your \
retelling already tells it as the source does, change nothing for that point. If it does \
not, change the fewest words that mend it: add or correct the one thing that is missing or \
wrong, in the reader's words, and leave the rest of the sentence and the paragraph as they \
are. Do not copy the source's sentence: most of its wording is words this reader does not \
know (the vocabulary plan lists them). A word from that list comes in only when the point is \
that very word, such as the name of the thing a question asks for. No English in the text.

Reply in JSON: `changes` lists each paragraph you change by its number in <your_rewrite>, with \
its complete new text (none, if every point was already right); `kept_words` lists each \
unknown word you had to bring in, with the point it is needed for; `note` says in a sentence \
what you changed, or why nothing needed changing."""

# --- the naturalness pass (retelling.py) and its code referee (referee.py) ---------------

NATURAL_SCHEMA = {
    "type": "object",
    "properties": {
        "paragraphs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "paragraph": {"type": "integer"},
                    "versions": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["paragraph", "versions"],
                "additionalProperties": False,
            },
        },
        "note": {"type": "string"},
    },
    "required": ["paragraphs", "note"],
    "additionalProperties": False,
}

NATURAL_SYSTEM = """\
You are a Korean novelist. You are given a section of a novel in Korean that was written in \
easy words for a reader who is still learning the language. The words are right for this \
reader, but the prose is stiff and reads like a translation: 그 and 그녀 standing for people, \
English sentence order, subjects repeated where Korean leaves them out, the same ending \
sentence after sentence, explanations where a novel would simply tell.

Write every paragraph again as you would have written it yourself: the same moment, in \
plain, natural modern Korean novel prose. That is your whole job.

- Call a person by name or leave the subject out, as Korean does; hardly any 그 or 그녀.
- Keep the words as easy as they are: use the words already in the text, or everyday words \
at least as common. Do not bring in a literary or rare word because it is the natural one: \
find the natural sentence that does not need it. A program scores every paragraph against \
what this reader knows and keeps the old paragraph where yours is harder.
- The words listed as words to keep are there on purpose: they stay.
- No harder grammar and no longer sentences than the text has now.
- Every fact and its order, who says what, each speaker's speech level, the names: exactly \
as given. Add nothing and drop nothing. A paragraph stays one paragraph, under its number.
- A word in {braces} is marked on purpose: keep it and its braces. No English.

Reply in JSON: `paragraphs` holds one item for every paragraph in order, with its number and \
its `versions` (one version, each the complete paragraph); `note` says in a sentence what you \
changed most."""

POLISH_TASK = """\
This time only the paragraphs numbered {numbers} are written again: they were changed after \
the rest was finished. The other paragraphs are final and are given so that you hear the \
voice around them. `paragraphs` holds only the paragraphs named here."""

# the sentence of NATURAL_SYSTEM that is left out when code keeps no old paragraph
NATURAL_REFEREE = (
    " A program scores every paragraph against what this reader knows and keeps the old "
    "paragraph where yours is harder."
)
assert NATURAL_REFEREE in NATURAL_SYSTEM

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
correct. Ask about understanding, not single words. Most questions should ask about \
specific things in this section that common sense cannot work out: who did or said what, what \
happened next or in what order, what a character chose, found or learned, which of two similar \
moments happened. At most a quarter may ask why someone acted or felt as they did, and only \
where the section gives a reason a sensible guess would miss. Wrong options \
should tempt a careless reader or one who missed a sentence, and be clearly wrong to one who \
understood: no trick questions, no "all of the above".

The quiz will be tested on someone who has not read the section: seeing only the question and \
its five options, they should find all five about equally likely. So every option must fit \
the question's wording and the story's world equally well, with similar length and detail. \
Build the wrong options from things that really are in the section: another character's \
action, a detail from a different moment, a true event given the wrong cause. Never let the \
question's own words point to the answer, and never make the wrong options absurd or \
off-topic.

Use Korean names as written in the text. Spread the correct answers over A to E. Each \
`question` and each option is final text as the learner will see it, with no false starts, \
self-corrections or notes. `paragraphs` \
lists the numbers of the source paragraphs the answer rests on. `names` lists every name, \
invented word and title of the story exactly as you spelled them in the questions and options \
(the closed-book test replaces them with placeholders)."""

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
        },
        "names": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["questions", "names"],
    "additionalProperties": False,
}

QUIZ_OPTIONS_SYSTEM = """\
You repair multiple-choice comprehension questions about one section of a Korean novel. An \
adult learner answers them after reading a simplified rewrite of the section. In each question \
you are given, the correct option is clearly longer than the four wrong ones, so someone who \
has not read the section can pick it by its length alone.

Rewrite the five options of each question so that all five have similar length and detail and \
none stands out. You may shorten the correct option, lengthen the wrong ones, or both. The \
question itself stays as it is. Keep the meaning of the correct option and keep it under the \
same letter: it must still be the one correct answer, with nothing added that the section \
does not state. Keep every wrong option wrong, tempting to a careless reader and clearly \
wrong to one who understood. Build what you add to a wrong option from things that really are \
in the section: another character's action, a detail from a different moment, a true event \
given the wrong cause. Never make a wrong option absurd or off-topic.

Write in simple English and spell names as the questions spell them. Each option is final \
text as the learner will see it, with no false starts, self-corrections or notes. Reply with \
every question you were given, under its `number`: its five `options` in order A to E and its \
`answer` letter, which does not change. `names` lists every name, invented word and title of \
the story exactly as you spelled them in the options (the closed-book test replaces them with \
placeholders)."""

QUIZ_OPTIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "number": {"type": "integer"},
                    "options": {"type": "array", "items": {"type": "string"}},
                    "answer": {"type": "string", "enum": ["A", "B", "C", "D", "E"]},
                },
                "required": ["number", "options", "answer"],
                "additionalProperties": False,
            },
        },
        "names": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["questions", "names"],
    "additionalProperties": False,
}

ANSWER_FROM_TEXT_SYSTEM = """\
Answer questions about a passage of a Korean novel from the passage alone. Use only what the \
passage says or clearly implies, not general knowledge or guesses about the rest of the story. \
Answer each question with yes or no, or with an option letter; answer not_stated when the \
passage does not let you answer it."""

ANSWER_BLIND_SYSTEM = """\
Answer multiple-choice questions about a story that has never been published, so you cannot \
have read it; its names and invented words are placeholders. Give your best guess for each, \
from general knowledge and the wording of the question and options."""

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


# What can be changed in the retelling's instructions, by name (`--brief`):
#   translated-source  a note that the source is a translation whose pronouns and sentence
#                      shapes are not to be carried over
#   no-referee         the naturalness pass's paragraphs are all taken: code neither keeps an
#                      old paragraph that was easier nor puts back one that lost a fact
# Experiment switches of 2026-12-20 (each goes, with the losing option, once decided):
#   closed-list        the rewriter writes with the words on the known-words list only
#   guessable-keeps    a word to keep is first met where the story gives its meaning away
#   avoid-list         a request after the draft lists the unknown words that earlier versions
#                      of the section brought in, as words not to use
#   avoid-list-book    every rewriter request lists those of the sections written before
#   stretches-only     an `ease` is sent the words of the stretches over the 50-eojeol cap
#                      only, not of the places over the 8-eojeol cap (two or three hard words
#                      in one clause, which random placement gives about once a section)
BRIEF_PARTS = (
    "translated-source",
    "no-referee",
    "closed-list",
    "guessable-keeps",
    "avoid-list",
    "avoid-list-book",
    "stretches-only",
)


PROMPT_VERSION = hashlib.sha256(
    json.dumps(
        [
            READER,
            CHANGES_SCHEMA,
            READER_LEVEL,
            KNOWN_WORDS,
            PLAN_REWRITER_SYSTEM,
            PLAN_DRAFT_FORMAT,
            PLAN_REPAIR_TASK,
            EASE_TASK,
            FIX_TASK,
            CLOSED_LIST,
            GUESSABLE_KEEPS,
            AVOID_WORDS,
            REDRAFT_TASK,
            POLISH_TASK,
            PLAN_CHANGES_SCHEMA,
            TRANSLATED_SOURCE,
            NATURAL_SCHEMA,
            NATURAL_SYSTEM,
            FACTS_SYSTEM,
            FACTS_SCHEMA,
            QUIZ_SYSTEM,
            QUIZ_SCHEMA,
            QUIZ_OPTIONS_SYSTEM,
            QUIZ_OPTIONS_SCHEMA,
            ANSWER_FROM_TEXT_SYSTEM,
            ANSWER_BLIND_SYSTEM,
            ANSWERS_SCHEMA,
        ],
        ensure_ascii=False,
    ).encode()
).hexdigest()[:12]


def numbered(paragraphs: list[str] | tuple[str, ...], breaks: tuple[int, ...] = ()) -> str:
    """Paragraphs as `[1] text`, one blank line apart: how sources and rewrites are shown.
    `breaks`: indices (from 0) of paragraphs with a scene break before them, shown as a line
    of its own (`* * *`) without a number."""
    shown = []
    for index, text in enumerate(paragraphs):
        if index in breaks:
            shown.append(SCENE_BREAK_LINE)
        shown.append(f"[{index + 1}] {text}")
    return "\n\n".join(shown)
