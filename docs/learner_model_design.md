# Learner model design: evidence, decisions, candidates

The quiz-model comparison below was recorded on 2026-12-03 after validation batch 1 and repeat
batch 1 (docs/validation_plan.md). The repeats showed that one fixed known/unknown state per word
cannot explain the answers: "familiar"
words came back 13 know / 25 familiar / 13 new, where the yes/no model predicted
31 / 15 / 4. This document says what the model must do and which candidates are tested.
The later reading target and comparison plan are in [SPEC §3](SPEC.md#reading-target-and-model-comparison).

## 1. Evidence

| Source | Observed | Reads | Status |
|---|---|---|---|
| Quiz first tap | know / familiar / new, response time | self-report, word alone, now | collected |
| Self-test grade | knew / half / no idea, after the meaning is shown | recall, self-judged | collected |
| Multiple choice | right or wrong | recognition, plus guessing | early logs only; no longer asked or used |
| Made-up words | answers to non-words | tendency to claim knowledge | collected |
| Repeats | same word on another occasion | variation between occasions | collected |
| Meaning shown | reveal, gloss | an exposure (learning), not a measurement | recorded |
| Flashcard reviews | grades over days and weeks | recall against time | future |
| Reader taps, undo, reading time | effective tap on a completed page; seconds per page | binary understanding in context and a separate flow measure | collecting |
| Comprehension questions | chapter answers | many words at once | future |
| Star (learn later), flags | intent, data quality | not knowledge | collected |
| Listening, conversation | unobserved | exposures | not observable |

## 2. Decisions the model serves

Book coverage and the rewriter need P(understood in this sentence, at reading time). Quiz choice
needs how uncertain each word is. Spaced repetition needs recall against time and the effect of a
review. A daily time budget needs expected seconds and gain per item. Progress needs Σθ over time
with a range. Teach-word choice needs the value of learning a word.

## 3. Requirements

1. A continuous strength per word, with its uncertainty.
2. One hidden state, many measurement channels, each with its own error model.
3. Variation between occasions separate from differences between words; readings taken on the same
   occasion share that occasion's state.
4. Time (later): exposures raise strength, it decays without them (FSRS-style forgetting curve),
   plus a slowly drifting overall level (immersion, disuse).
5. Context as a shift on the reading (word alone, in a sentence).
6. A prior for unseen words from their features (rank, KRDict facts; later word parts).
7. Selection-aware reading evidence (taps happen because a word is unknown).
8. Fast updates after an answer, refits now and then.
9. Interpretable.

Ruled out: the yes/no model (fails 1 and 3), neural sequence models (one learner; fails 9), FSRS
as is (no feature prior, one channel; its forgetting curve is borrowed for 4).

## 4. Candidates

All share a latent layer (word strength) and a measurement layer (one link per channel).

### A. Continuous strength (static), the main candidate

- Word strength s_w = β·x_w + u_w, u_w ~ N(0, σ_u²). x_w: the current feature encoding (standardised
  ln rank, one-hot KRDict facts). Made-up words share one strength s_made_up (a fitted constant).
- Occasion o of word w (one presentation in a quiz): momentary familiarity m_o = s_w + e_o,
  e_o ~ N(0, σ_e²). All readings of that occasion are read off m_o; given m_o they are independent.
- Channels (logistic links; the first tap's loading is fixed at 1 to set the scale):
  - first tap, ordered new < familiar < know: P(tap ≥ k) = σ(m_o − τ_k), τ_1 < τ_2;
  - self-grade, ordered no_idea < half < knew: P(grade ≥ k) = σ(λ_grade·m_o − κ_k), κ_1 < κ_2.
  (An early design also had a multiple-choice channel; multiple choice is no longer asked, so no
  model uses it.)
- σ_e is identified because repeats on different occasions disagree more than readings on the same
  occasion; σ_u because words differ beyond their features.
- θ_w, the probability of recognising w on a random occasion: θ_w = E_e[σ(λ_grade·(s_w + e) − κ_2)]
  (recall: a self-grade "knew"). Also reported: P(first tap = know) and P(knew) + ½·P(half).
  Headline = Σθ_w over the top-100k KRDict content lemmas.
- Fitting: maximum marginal likelihood, integrating u_w and each e_o by Gauss–Hermite quadrature,
  L2 penalty on β chosen by cross-validation as now. Posterior of u_w per word gives E[θ_w] and
  Var[θ_w] (for quiz choice).

### C. Three classes, the baseline

Each word is in one class: unknown, learning, known. Class probabilities from the features
(ordered logit on β·x_w). Given the class, each channel's answer has its own probabilities
(estimated), independent across channels and occasions. Made-up words are in "unknown". θ_w is
P(knew | class) averaged over the word's class posterior.

### Yes/no, the reference

The model that was in use before the comparison (one fixed known/unknown state per word). Deleted after the comparison.

## 5. Tests

Models are fitted to all vocabulary answers, general and validation. Which word a quiz asked
depended only on features and on the model, not on the outcome, so the selection can be ignored
for the likelihood, and most self-grades come from the validation quiz. Every evaluation
prediction is out of fold: 5-fold cross-validation over words (a word's answers stay together,
made-up words are split over folds too), the L2 strength re-chosen inside each training fold.

1. **Held-out words:** log-likelihood per answer on the held-out words, per channel (first tap,
   and self-grade for A and C), for all answers and for the validation answers
   among them; compared with paired fold differences.
2. **Repeats:** fit on all answers except the repeat answers, predict each repeat answer from the
   word's earlier answers; the transition table and its chi-square. A second version keeps the
   repeats of other words in the fit, so an occasion-to-occasion parameter can be learned.
3. **Calibration:** out-of-fold predicted against observed self-grade "knew", first tap, in bins of predicted probability; for all answers and for the validation
   answers only (the validation answers remain a test set in the cross-validation sense).
4. **Headline:** Σθ with a bootstrap range (resampling words) from a final fit on all answers,
   for each model.

The validation batch already informed this design, so its calibration check is not fully fresh;
a second validation batch confirms whichever model is adopted.

## 6. Outcome (2026-12-03)

**Adopted: C, the three-class model** (unknown, learning, known), now the one learner model
(SPEC §3). **Deleted:** A (continuous strength), the yes/no model and all the scaffolding that
only compared them.

Why, from the comparison on the owner's answers (numbers stay in the private report):

- Held-out words: C was best or tied on every channel and every subset. On the self-grade it beat
  A by about 0.03 log-likelihood per answer (about 0.04 on the validation answers), and on
  multiple choice by about 0.016 (a channel since removed); on the first tap the three models were within noise. Against the
  yes/no model C was slightly ahead on the first tap and within noise behind on multiple choice;
  the yes/no model has no self-grade channel.
- Repeats (fit without any repeat answer, predict each repeat's first tap): C's chi-square was
  13 on 6 degrees of freedom (p about 0.04), against 48 for A and 47 for the yes/no model. C
  reproduces most of the repeat structure from the other answers alone.
- Calibration: out of fold, C's first-tap "know", self-grade "knew" and forced-choice
  probabilities were calibrated in every bin tested; A missed on the forced choice.
- Headline: C and A gave totals whose bootstrap ranges overlap; the yes/no model gave a clearly
  higher total, outside C's range. The choice rests on the tests above, not on the number.
- A costs far more (one fit about 25 times slower, the strength choice minutes instead of
  seconds) for no gain.

Not decided by the comparison and left open: whether "learning" should carry time (forgetting,
the class changing between occasions), which is for the flashcard work, and a second validation
batch to confirm the calibration on fresh answers.

## 7. Fit rule until a time model exists (2026-12-03)

The three-class model assumes a word's class never changes and that occasions are independent
given the class. A reveal (the self-test; in old logs also multiple choice) can teach the word, so answers after it
come from a possibly different class. Until a time model exists, every fit, check and bootstrap
uses each real word's occasions up to and including its first occasion that showed the meaning
(its first tap came before the reveal, its self-grade right after); later
occasions stay in the log untouched as the corpus for that time model (`occasions.fittable_observations`,
SPEC §3). The "repeats" check above is now the later-answer check on unrevealed later answers.
The rule goes away with knowledge tracing on the three classes with an FSRS-style forgetting curve.

## 8. Reading comparison (2026-12-05)

Keep the shipped quiz model as a baseline. Its current score estimates Know followed by Match
on an isolated self-test. For reading,
the outcome is whether an occurrence was understood in context, including understanding by
inference. An effective tap on a completed page records not understood. Other eligible occurrences
on completed pages count as understood. Preserve gloss exposures, including those followed by undo.

Use the score directly as a baseline and compare it with a simple calibration fitted on previous
stories. Then test whether joint quiz responses, finer hidden levels, or features such as known word
parts and sentence context improve predictions on held-out stories. Historical self-grades were
converted once and identified as recoded in the current format. The `Know / Familiar / New`
quiz distinguishes matched recall from recognition after seeing the meaning.
See [SPEC §4](SPEC.md#quiz-design).

Judge candidates on held-out probability error, calibration, ranking, and expected lookups per
page and hardest paragraph. Inspect obvious text-analysis failures separately. Time and story
comprehension are separate checks on the reading experience. To measure learnability, test a
sample later in a fresh sentence without its cue. Keep personal results in the private repo.

## 9. Scoring window and repeat readouts (2026-12-10)

The rewriter must score a whole chapter before any taps in it, so the chapter is the scoring
window: it is scored when its first page is shown, from quiz answers and reading outcomes
completed before then (`reading_evidence.ScoringWindow`; the reader's logged baseline and
`leveler learner pages` use the same window). A word's later appearances in the chapter have
unknown outcomes at that moment. Their reading readout is tied to the first appearance's by two
fitted numbers (`strength_models.LOG_APPEARANCE`):

    logit P(no tap | s, appearance k) = (a₁ + shift · log k) + b₁ · k^decay · s

Training reading outcomes carry their appearance number in the chapter and are evidence only
from the chapter's start, so the fitted readout of appearance k is already averaged over the
unknown outcomes of the earlier ones (tapped: the gloss was seen; not tapped: probably known).
The penalty pulls shift and decay to 0 (a repeat reads like a first appearance); `k^decay` keeps
the slope's sign. The scorer sums P(no tap) along a word's appearances in the scored text, so
repeating a new word costs less each time instead of full price.

Assumption that could be wrong: in the strength posterior, the outcomes of one word within a
chapter are treated as independent given its strength, though the later ones depend on the
earlier. Compared on the owner's reading log, chapter by chapter, against no repeat readout and
against three free groups (first, second, later): the curve and the groups were tied and both
clearly better than none; the curve extrapolates without a cut-off (private notes,
`level-scorer-validation-2026-12-10`).
