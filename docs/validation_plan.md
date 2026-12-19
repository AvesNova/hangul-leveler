# Reading-to-quiz validation

The developer validation quiz shows every real word with its reveal and records both taps. A
slot is a made-up word with the usual chance (6%, no reveal); otherwise it is drawn from a
four-part mixture, set while the four buttons have few answers:

| Component | Share of real-word slots | Words | Within the component |
|---|---|---|---|
| retest | 30% | last answered on the old three buttons | balanced over (that answer, meaning ever shown) |
| reading | 30% | read in any book and not quizzed since | balanced over (outcome, delay) |
| focus | 12% ranks 500 to 1,999; 8% ranks 2,000 to 4,999 | never answered | uniform within each band |
| broad | 20% | never answered | the smooth rank target |

- **Retest.** The same word answered on both scales ties the four buttons to the three: its
  strength is already pinned by the old answer, so the new answer says what the new buttons
  mean at that strength, and each retested word is one whose old answer is no longer needed.
  The six strata (know / familiar / new, each with the meaning shown before or not) are drawn
  equally, which raises the share of old "familiar" answers (a tenth of the pool, a third of
  the draws) and of words whose meaning was never shown (a clean repeat; after a reveal the
  repeat also measures what the reveal taught). A word leaves the component once it has an
  answer on the four buttons.
- **Reading.** The strata are the reading outcome (no tap, check, tap) by the delay since it
  (under a day, one to seven days, seven days and longer), drawn equally, so the rare checks
  and taps are asked far above their share of the words read. A word is eligible after a
  completed page and until a later quiz presents it.
- **Focus.** The bands are the ranks where this learner's answers are most mixed: the middle
  answers (familiar, guess) are the rarest and are given there most.
- **Broad.** Keeps every never-answered word's chance above zero over the whole rank range.

A component, or a focus band, with no available word is dropped and the remaining shares are
scaled up in proportion. A word can belong to several components (a word answered on the old
buttons and read since is a retest and a reading probe); its recorded per-slot selection
probability is the exact mixture sum, for reweighting. The shares are the `mixture` of the
validation quiz type and apply per slot. The log records the drawn `branch` (`retest`,
`reading`, `focus` or `broad`), each component's effective share (`retest_share`, ...) and its
probability for the item (`retest_probability`, ...), the numbers of populated strata
(`retest_strata`, `reading_strata`), the `focus_bands`, what the log said of the word's earlier
answers (`last_answer`, `last_answer_scale`, `meaning_shown_before`, `earlier_answer_count`,
`hours_since_last_answer`), and any eligible reading outcome with its book and time. All cards
need a bank gloss. A word the reader's word lanes track is in no branch. Pre-reading probes
belong to a separate collection.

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
- **Model:** the learner model as the app fits it, on general and validation answers alike
  (validation answers are most of the self-grades; SPEC §3). Checks on validation answers use
  word-level cross-validation: the words tested are held out of that fit.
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
   (multiple choice, asked in early logs, is no longer asked or used). The model treats "familiar" as mostly known (posterior about 0.9);
   check that P(knew or half | familiar) is at least 0.5 with its interval.
3. **False "know".** Rate of "know" on made-up words (all answers ever) and on real words past rank
   20k in validation; for the latter, how many were confirmed by the follow-up.

## Exploratory (no tests)

Time of day; first-tap response time against answer and θ; option position when wrong;
flagged items; the overall known-words estimate before and after the batch.

# Repeat batch 1: analysis plan

Written 2026-12-03 (181 repeat answers counted, outcomes not yet looked at).

## Data

General-quiz answers with selection design `repeat_unrevealed_by_last_answer`: words answered
once before with no follow-up, asked again 14 to 61 hours later. Each pair is (first answer, repeat
answer); the repeat may have a self-test follow-up.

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
