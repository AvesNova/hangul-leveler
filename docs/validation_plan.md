# Reading-to-quiz validation

The developer validation quiz self-tests every card and records the reveal grade. While eligible
reading probes remain, each draw is a three-way mixture. First, a fixed focus share (35%, raised for
now) goes to rank bands where the model needs information: 25% to ranks 10,000 to 30,000 (few
confirmations so far) and 10% to ranks 30,001 to 100,000 (the far tail, where the curve is
extrapolated): words uniform within each band, from the same unanswered, glossed pool. The
remaining 65% is split as before, 75% targeted and 25% broad (about 49% reading, 16% broad
overall).
The targeted branch
balances populated groups defined by tapped versus untapped and delay under a day, one to seven
days, or seven days and longer. The broad branch samples unanswered words with the smooth rank
target. A component with no available word hands its share to the others. Focus bands are the
`focus_bands` of the validation quiz type; the shares apply per slot. The log records the branch (`reading`, `focus` or `broad`), the effective `reading_share`,
`focus_share` and `broad_share`, each component's probability for the item, the `focus_bands`, the
item's per-slot selection probability (the exact mixture sum, for reweighting), and any eligible
reading outcome and its time. A word is eligible for a targeted probe after a completed page and
until a later quiz presents it. All cards need a bank gloss. The app currently targets
`the-hand-in-the-darkness`. Pre-reading probes belong to a separate collection.

Run the first spatial comparison without an explicit temporal term using a cutoff chosen before
inspecting the test outcomes:

```sh
uv run leveler learner compare --book the-hand-in-the-darkness \
  --cutoff 2026-12-06T00:00:00+09:00 --report /tmp/learner-comparison.md
```

The command fits the following models using earlier events. It replays quiz-only, reading-only
and joint word histories and reports log loss and calibration on the same later events by target,
history, delay and validation branch.

- The direct predictors fit separate logistic heads with some shared lexical coefficients.
- The two-class and three-class models fit separate categorical response profiles with a lexical
  prior over classes.
- The three-point and continuous strength models use the same categorical response curves with a
  single lexical strength. The Gaussian prior is integrated by three-point and 17-point quadrature,
  respectively, giving a controlled comparison of latent resolution.
- The coupled model fits separate Gaussian strengths with channel-specific lexical means and a
  learned residual correlation. The report includes the fitted correlation. The report
describes the logged sample. Historical chapters must match the recorded version to recover their
lemmas, and the initial evaluator uses original quiz responses so later corrections cannot enter
earlier histories. Further comparisons will add temporal models and uncertainty estimates
that account for repeated words and passages.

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
  data. Their selection differs, but the comparisons below condition on the model's θ, not
  on the draw.
- **Intervals:** Wilson 95% intervals for proportions; profile-likelihood or bootstrap intervals
  for fitted rates.

## Questions

1. **Calibration of θ.** Self-test path, real words. Outcome: self-grade "knew" (primary);
   "knew" + ½·"half" (secondary). Bins of θ: [0, 0.1), [0.1, 0.3), [0.3, 0.7),
   [0.7, 0.9), [0.9, 1]. Report n, mean P, observed rate, interval; a chi-square over bins
   (observed against expected counts). Also by rank band, because the draw depends on rank.
   Calibrated if the bins' intervals cover the mean P and the chi-square is not significant at 5%.
2. **What "familiar" means.** First answer "familiar": self-test grades (knew / half / no idea)
   and multiple-choice accuracy. The model treats "familiar" as mostly known (posterior about 0.9);
   check that P(knew or half | familiar) is at least 0.5 with its interval.
3. **Guess rate of forced multiple choice (no "I don't know").** Fit P(correct) =
   θ·(1 − slip) + (1 − θ)·guess by maximum likelihood on the batch's multiple-choice
   answers; report guess and slip with intervals. Compare with the general quiz's fitted guess rate.
4. **Self-test against multiple choice as the everyday check.** For each path: median time per
   word (from the screen timeline), and how well the model's θ predicts the outcome
   (area under the ROC curve). Decision rule: if the self-test's area is at least that of multiple
   choice (intervals overlapping or better) and it is faster, switch the general quiz to self-test.
5. **False "know".** Rate of "know" on made-up words (all answers ever) and on real words past rank
   20k in validation; for the latter, how many were confirmed by the follow-up.

## Exploratory (no tests)

Time of day; first-tap response time against answer and θ; option position when wrong;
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
2. **Does the earlier yes/no model explain the repeats?** The current model (one fixed known/unknown state
   per word, fitted to first answers only, i.e. with the repeat answers removed) predicts the repeat
   answer's distribution for each first answer: P(K | first answer) and the fitted answer rates.
   Compare predicted with observed per row (chi-square). If "familiar" words switch between "know"
   and "new" more than predicted, and "know"/"new" words stay as predicted, that
   supports a θ in between for middle words.
3. **Self-test on repeats.** For repeats with a self-test, the grades by first answer and by repeat
   answer.

## Exploratory

Agreement against gap (narrow range here); first-tap time on repeats against first answers.
