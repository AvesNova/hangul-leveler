# Learner models: evidence, the choice for the quiz answers, the terms for earlier uses

Two learner models are in use ([SPEC §3](SPEC.md#3-learner-model) describes both). The
three-class model reads the quiz answers alone and serves the results page and
`leveler learner check`. The continuous strength model reads the quiz answers and the reading
together and serves the reader, the scorer, the retelling, the general quiz's draw and the study
blocks. This document lists the evidence, says why the quiz answers are read with three classes, and
explains the terms of the strength model for a word's earlier uses.

## 1. Evidence

| Source | Observed | Reads | Status |
|---|---|---|---|
| Quiz first tap | unknown / familiar / guess / known (older answers: know / familiar / new), response time | self-report, word alone, now | collected |
| Quiz second tap | unknown / known after the meaning is shown (older answers: match / miss after know, recognized / unrecognized after the others) | recall or recognition, self-judged | collected |
| Multiple choice | right or wrong | recognition, plus guessing | early logs only; no longer asked or used |
| Made-up words | answers to non-words | tendency to claim knowledge | collected |
| Repeats | same word on another occasion | variation between occasions | collected |
| Meaning shown | reveal, gloss | an exposure (learning), not a measurement | recorded |
| Flashcard reviews | answers over days and weeks | recall against time | collected (the study log) |
| Reader taps, undo, reading time | tap, "just checking" or no tap for each content word and each name or invented word of a page read; seconds per page | understanding in context, and a separate flow measure | collected |
| Comprehension questions | answers about a section | many words at once | collected; no model reads them |
| Star (learn later), flags | intent, data quality | not knowledge | collected |
| Listening, conversation | unobserved | exposures | not observable |

## 2. Outcome of the quiz-model comparison (2026-12-03)

**Adopted for the quiz answers: the three-class model** (unknown, learning, known). It was compared
with one fixed known/unknown state per word and with a continuous strength per word, both since
deleted in that form, by 5-fold cross-validation over words and by predicting repeated answers. The
strength model in use now is a later one that also reads the reading evidence. Why, from the
comparison on the owner's answers (three buttons at the time):

- Held-out words: three classes were best or tied on every channel and every subset. On the
  self-grade they beat the continuous strength by about 0.03 log-likelihood per answer; on the first
  tap the three models were within noise.
- Repeats (fit without any repeat answer, predict each repeat's first tap): chi-square 13 on 6
  degrees of freedom (p about 0.04), against 48 for the continuous strength and 47 for the
  yes/no state.
- Calibration: out of fold, the three-class probabilities were calibrated in every bin tested.
- The continuous strength was far slower to fit (about 25 times for one fit) for no gain there.

## 3. Fit rule of the three-class model

The three-class model assumes a word's class never changes and that occasions are independent
given the class. A reveal can teach the word, so answers after it come from a possibly different
class. Every fit, check and bootstrap therefore uses each real word's occasions up to and including
its first occasion that showed the meaning (its first tap came before the reveal, its second tap
right after); later occasions stay in the log untouched (`occasions.fittable_observations`,
SPEC §3).

## 4. Earlier uses: the repeat count and the lasting count (joint fit)

For an occurrence m, k is the number of uses of the same word within one section's length of
text before m (`REPEAT_WINDOW_EOJEOL` = 750 eojeol, the retelling's configured section size, the
same for every book), read or not, section and chapter breaks ignored
(`repeat_curve.repeat_counts`, the one count of the fit, the rewrite loop and the reader); counts
above `REPEAT_COUNT_CAP` read as the cap. A use read a page ago still helps, so the window counts
read uses as well as unread ones.

u, the lasting count, is the number of earlier meetings of the word, in any book and at any
distance, that passed without an opening (neither a lookup nor a "just checking"). It has no cap and
does not fade. Every reading outcome is read at its own k and u:

    logit P(no tap at m | s) = (a + δ_book) + shift · log(1 + k) + h · log(1 + u)
                                            + b · (1 + k)^decay · s

and shift, h (`RepeatCurve.lasting`) and decay are parameters of the static model, fitted with the
thresholds, offsets, slope and lexical coefficients on one likelihood
(`learner/strength_models.py`). The penalty pulls all three to 0; `(1 + k)^decay` keeps the slope's
sign. k says what was used a moment ago, u what was learnt by reading: without u, every new
section starts a word again as if its meetings in the sections before had left nothing, and the
forecast of a long book stays too high.

What u counts (`learner/lasting_count.py`, the one count of the fit and of every forecast):

- a meeting counts as opened only once that is known: an outcome of the log is read at the count as
  of when its page was shown, when the page's own outcomes, and openings that became known only
  later, were not known. Until then the meeting counts as passed;
- a use shown with an inline English gloss counts as passed: nothing was opened;
- text not read yet: u = the meetings passed in all text read so far + the uses in the text
  between the last place read before m and m, each counted as passed. Unread text that lies before
  the last place read was skipped and counts for nothing, and a use that was read is in the
  first number only, so no use counts twice. What was read comes from the same evidence the
  learner was fitted on (`TextRead`), by book, chapter and page group. The reader and the rewrite loop
  hand the units before a section, each marked read or not, to one function
  (`StrengthLearner.forecast_reading`); the retelling knows how much of a section was read by its place
  in the source, which the writer's records give for each section of the retold book, so the chapters
  may be cut in any way (`Library.read_shares`);
- a word asked about on its own, outside any text: u as of now, k = 0;
- a compound is read from its parts' strengths at the counts of the compound itself.

Both counts are required wherever a reading forecast is computed: leaving u out is an error, not
"never met".

Why one likelihood: a book is mostly repeats, and repeats are mostly not tapped. Fitting the static
model as if every reading outcome were a first meeting would move the book offset and the word prior
toward "easy". In the joint fit a repeat is never read as a first meeting, and a no-tap at a high k
(decay < 0) says less about the word's strength than one at a first meeting, so ten untapped repeats
of a word do not count as ten independent proofs that it is known.

The lasting credit works the same way, and across sections. A word's own untapped meetings do two
things: as evidence they raise its strength s, and as a count they raise the forecast directly
through h. These are not the same proof counted twice, because both are in the one likelihood: a
no-tap at a high u was already likely by h · log(1 + u), whatever s, so it moves s less than a no-tap
at a first meeting does. What h picks up is the part of "met before, so not opened" that holds for
all words alike; what is left to s is how a word differs from that.

### A book's own words

The names and invented words of a book, as its term list gives them, are words of this model like any
other, in a category of their own (`learner/own_words.py`; owner, 2027-01-01). An own word is a place
the reader's analysis tags as a name: a listed name, invented word or alias, a name the words call found, or an
unknown word of a title. It is identified by the source book and the term as listed, so a retold
book and its source share it, another book's word of the same form is another word, and an alias is
a word of its own.

Its prior mean has two numbers, one for books the reader had read before, in any language, and one for the
others: two more columns of the lexical design, 1 for the category and 0 otherwise, under the same
ridge penalty as every other coefficient (`features.LexicalDesign`). An own word is 0 in every dictionary
column, the missing-rank column included, and takes no part in the scaling of the rank. Everything
else is what every word has: one likelihood, its own strength, the book's offset, k and u. Nothing
treats a first meeting apart from later ones; the repeat terms and the lasting credit carry that,
and a name passed without an opening is evidence as a word is.

Whether a book was read before is the reader's own answer, asked once per book before its first
page (`books/read_before.py`, SPEC §6). There is no default: a forecast or a fit that needs the answer
of a book without one raises and names the book.

Own words are in every reading forecast: the page's and the logged baselines, the text scorer, the
retelling's plan and checks. They are nowhere else: no card, no study item, no quiz item, no memory,
and in no count or list of words known.

Assumptions that could be wrong: a name is learnt faster than the shared repeat terms allow (it is
explained once, and the story keeps saying who it is), so first meetings are forecast too seldom
opened and the next few too often; the two numbers are of few books each, and the second rests on
little reading, so it is mostly the penalty's pull towards the other words' level until more books are
read; one number covers names, invented words and aliases alike, though a transparent invented
compound is no name; "read before" is one yes or no, whatever the years since or the language. A
name that the analysis finds and the term list does not hold is identified by its first morpheme, so
it can be cut short, and becomes another word once it is listed. A changed term list starts a name
again as never met where it is listed under another form than in the records of what was read.

### The fit

Fit (`learner/rolling_origin.py`): the reading evidence is the book texts in reading order
(`reading_occasions`), which give each outcome its k and u. The app fits once on all evidence; the
check (`leveler learner pages`) replays the log: every page turn is a present, the static model
is fitted only on evidence known before it (each fit warm-started from the previous one, fits
cached on disk by their design), and each later occurrence up to `SECTIONS_AHEAD` sections
ahead is forecast at its k, and at its u as of the present, by the fit made before the present.

The search is Newton's method within the slope bounds (`learner/bounded_newton.py`): with under a
hundred parameters the exact Hessian (`learner/strength_likelihood.py`, which has the maths) is
affordable, and a warm start is done in about four evaluations. It ends within about 1e-5
posterior standard deviations of the optimum.

Assumptions that could be wrong: k knows distance only through the window's hard edge and does not
know time; u never fades, so a word passed once a year ago counts like one passed last week; a
meeting without an opening counts as a pass even if the word was not noticed or was guessed wrong; h
is one number for all words; a use ahead counts as passed although some will be opened, which makes
forecasts far ahead a little too easy; the reader's text in the replay is the pages read (a chapter
as long as the furthest page group read in it), so text skipped is not counted; repeats of one word
in one book are independent given its strength (no within-book learning or forgetting beyond what k
and u carry).
