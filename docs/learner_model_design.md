# Learner model design: evidence, decisions, candidates

Written 2026-12-03 after validation batch 1 and repeat batch 1 (docs/validation_plan.md). The
repeats showed that one fixed known/unknown state per word cannot explain the answers: "not sure"
words came back 13 know / 25 not sure / 13 don't know, where the yes/no model predicted
31 / 15 / 4. This document says what the model must do and which candidates are tested.

## 1. Evidence

| Source | Observed | Reads | Status |
|---|---|---|---|
| Quiz first tap | know / not sure / don't know, response time | self-report, word alone, now | collected |
| Self-test grade | knew / half / no idea, after the meaning is shown | recall, self-judged | collected |
| Multiple choice | right or wrong (version 3 offers "I don't know", 4 is forced) | recognition, plus guessing | collected |
| Made-up words | answers to non-words | tendency to claim knowledge | collected |
| Repeats | same word on another occasion | variation between occasions | collected |
| Meaning shown | reveal, gloss | an exposure (learning), not a measurement | recorded |
| Flashcard reviews | grades over days and weeks | recall against time | future |
| Reader taps, reading time | tapped or not; seconds per page | in-context understanding (taps are selective) | future |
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
  - first tap, ordered dont_know < unsure < know: P(tap ≥ k) = σ(m_o − τ_k), τ_1 < τ_2;
  - self-grade, ordered no_idea < half < knew: P(grade ≥ k) = σ(λ_grade·m_o − κ_k), κ_1 < κ_2;
  - multiple choice, per version v: P(right) = g_v + (1 − g_v)·σ(λ_mc·m_o − ρ_v).
- σ_e is identified because repeats on different occasions disagree more than readings on the same
  occasion; σ_u because words differ beyond their features.
- θ_w, the probability of recognising w on a random occasion: θ_w = E_e[σ(λ_grade·(s_w + e) − κ_2)]
  (recall: a self-grade "knew"). Also reported: P(first tap = know) and P(knew) + ½·P(half).
  Headline = Σθ_w over the top-100k KRDict content lemmas.
- Fitting: maximum marginal likelihood, integrating u_w and each e_o by Gauss–Hermite quadrature,
  L2 penalty on β chosen by cross-validation as now. Posterior of u_w per word gives E[θ_w] and
  Var[θ_w] (for quiz choice).

### C. Three classes, the baseline

Each word is in one class: unknown, partly known, known. Class probabilities from the features
(ordered logit on β·x_w). Given the class, each channel's answer has its own probabilities
(estimated), independent across channels and occasions. Made-up words are in "unknown". θ_w is
P(knew | class) averaged over the word's class posterior.

### Yes/no, the reference

The current model, kept only until the comparison is done, then deleted.

## 5. Tests

Fitted on general-quiz answers only; validation answers are never fitted.

1. **Held-out words:** 5-fold cross-validation over words (each word's answers stay together),
   log-likelihood per answer on held-out words, per channel (first tap, multiple choice, and
   self-grade for A and C). Compared with paired fold differences.
2. **Repeats:** fit without the repeat answers, predict each repeat answer from the word's first
   answer; the transition table and its chi-square.
3. **Validation calibration:** predicted against observed self-grade "knew", first tap and
   multiple choice on the validation answers, in bins of predicted probability.
4. **Headline:** Σθ with a bootstrap range (resampling words), for each model.

The validation batch already informed this design, so its calibration check is not fully fresh;
a second validation batch confirms whichever model is adopted.
