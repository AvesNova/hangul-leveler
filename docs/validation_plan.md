# Validation batch 1: analysis plan

Written 2026-12-03, before looking at the batch. The analysis follows this plan; anything else is
reported as exploratory.

## Data

- **Batch:** validation answers drawn with the smooth rank target and a 6% made-up share
  (`selection.parameters.made_up_share == 0.06`, validation purpose). The batch counts only if it
  has at least 500 answers, all of them in the private repository (pushed).
- **Model:** the learner model fitted to general answers only, as the app uses it. Validation
  answers are never fitted, so the batch is held out.
- **Pooled:** where stated, earlier validation answers (equal-per-band draw) are added for more
  data. Their selection differs, but the comparisons below condition on the model's P(known), not
  on the draw.
- **Intervals:** Wilson 95% intervals for proportions; profile-likelihood or bootstrap intervals
  for fitted rates.

## Questions

1. **Calibration of P(known).** Self-test path, real words. Outcome: self-grade "knew" (primary);
   "knew" + ½·"half" (secondary). Bins of P(known): [0, 0.1), [0.1, 0.3), [0.3, 0.7),
   [0.7, 0.9), [0.9, 1]. Report n, mean P, observed rate, interval; a chi-square over bins
   (observed against expected counts). Also by rank band, because the draw depends on rank.
   Calibrated if the bins' intervals cover the mean P and the chi-square is not significant at 5%.
2. **What "not sure" means.** First answer "not sure": self-test grades (knew / half / no idea)
   and multiple-choice accuracy. The model treats "not sure" as mostly known (posterior about 0.9);
   check that P(knew or half | not sure) is at least 0.5 with its interval.
3. **Guess rate of forced multiple choice (no "I don't know").** Fit P(correct) =
   P(known)·(1 − slip) + (1 − P(known))·guess by maximum likelihood on the batch's multiple-choice
   answers; report guess and slip with intervals. Compare with the general quiz's fitted guess rate.
4. **Self-test against multiple choice as the everyday check.** For each path: median time per
   word (from the screen timeline), and how well the model's P(known) predicts the outcome
   (area under the ROC curve). Decision rule: if the self-test's area is at least that of multiple
   choice (intervals overlapping or better) and it is faster, switch the general quiz to self-test.
5. **False "know".** Rate of "know" on made-up words (all answers ever) and on real words past rank
   20k in validation; for the latter, how many were confirmed by the follow-up.

## Exploratory (no tests)

Time of day; first-tap response time against answer and P(known); option position when wrong;
flagged items; the overall known-words estimate before and after the batch.

# Repeat batch 1: analysis plan

Written 2026-12-03 (181 repeat answers counted, outcomes not yet looked at).

## Data

General-quiz answers with selection design `repeat_unrevealed_by_last_answer`: words answered
once before with no follow-up, asked again 14 to 61 hours later. Each pair is (first answer, repeat
answer); the repeat may have a self-test or multiple-choice follow-up.

## Questions

1. **Transitions.** The 3×3 table of first answer against repeat answer, with the share of
   unchanged answers per row (Wilson intervals).
2. **Does the yes/no model explain the repeats?** The current model (one fixed known/unknown state
   per word, fitted to first answers only, i.e. with the repeat answers removed) predicts the repeat
   answer's distribution for each first answer: P(K | first answer) and the fitted answer rates.
   Compare predicted with observed per row (chi-square). If "not sure" words switch between "know"
   and "don't know" more than predicted, and "know"/"don't know" words stay as predicted, that
   supports a θ in between for middle words.
3. **Self-test on repeats.** For repeats with a self-test, the grades by first answer and by repeat
   answer.

## Exploratory

Agreement against gap (narrow range here); first-tap time on repeats against first answers.
