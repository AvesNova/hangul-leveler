# Card lead-time experiment: analysis plan and stopping rule

Written 2026-12-21, before any comparison of the arms, and agreed with the owner that day. The
analysis follows this plan; anything else is reported as exploratory.

## Design (as built: `src/leveler/lanes/settings.py`, `lanes/assignment.py`)

Each reading section has 6 tracked words per lane. Lanes B and C are words in the section's text
that get flashcards. For each of those 12 words one draw decides when its first card comes:

- with probability 0.2 in the block after its section (`first_card: "after"`);
- otherwise with a lead L of 0, 2, 4 or 6 sections (`first_card: "lead"`, `lead_sections`),
  uniform among the leads still possible when the section is assigned (`L <= sections_before`):
  the card is first shown in the block before section T - L is read, T being the word's section.

Lane D (in the text, no cards) is the natural no-card comparison. Every draw is logged with its
probability in the `assignment` events of `reader/word_lanes.jsonl`.

## Primary question

Does the lead change how often the reader opens the word's gloss when the word is met?

- **Unit:** a lane B or C word with `first_card: "lead"`, of a section that counts (below).
- **Outcome:** Y = 1 when its gloss was opened (a lookup or a check) at its first meeting in its
  own section, else 0.
- **Model:** logit P(Y = 1) = logit(p) + a_s + g * L, where p is the word's forecast tap chance
  logged at assignment (fixed before the outcome), L its lead in sections, and a_s one intercept
  per set of leads that was possible for its section (`sections_before` 0-1: {0}; 2-3: {0, 2};
  4-5: {0, 2, 4}; 6 and more: all four). The strata keep the comparison inside words that had
  the same draw. Words of the first stratum have one possible lead and carry no information on g.
- **Statistic:** z = g_hat / SE(g_hat), maximum likelihood, SE from the observed information.

## Looks and stopping

A section counts once it was assigned under this design with a lead possible
(`sections_before` not null) and the reader has finished it. There are four looks, after 15, 30,
45 and 60 counted sections, and no comparison of outcomes by arm between them.

1. **A difference.** Stop at look k if |z| reaches the bound b_k = 2.024 * sqrt(4 / k): 4.05,
   2.86, 2.34, 2.02 (O'Brien-Fleming bounds for four looks). The chance of stopping for a
   difference when there is none is 5% over the whole experiment, two-sided; testing at 1.96 at
   each of four looks would make it about 13%. The bounds assume equal information between
   looks; the first sections have fewer words with every lead possible, which makes the early
   looks, if anything, harder to pass.
2. **No difference worth having.** Let D be the fitted difference in opening probability
   between lead 6 and lead 0 at the mean forecast of the units. Stop at look k if the interval
   D_hat +/- b_k * SE(D_hat) (delta method) lies within +/- 0.10. The lead is then chosen by the
   secondary outcomes.
3. **The maximum.** At 60 counted sections the experiment stops whatever z is, and the result
   is reported with its interval.

Rough sizes, assuming an opening chance near 0.4 and every lead possible from the start (9.6
units a section): the standard error of D is about 0.42 / sqrt(sections), so stopping for a
difference needs |D| of about 0.44 at 15 sections, 0.22 at 30, 0.15 at 45 and 0.11 at 60.

When the experiment stops, the draw is replaced by what was decided from it (one lead, or a
narrower draw), with the owner.

## Secondary outcomes (reported at each look; none stops the experiment)

- A card before the meeting (any lead) against none (`after` words and lane D), same outcome.
- Lane B against lane C.
- Every later meeting of the word. One curve over all meetings of words with a card:
  logit P(open) = logit(model forecast for that meeting) + f(state of the word's card at the
  meeting), the state being its FSRS retrievability and stability. The state depends on the
  reader's own answers, so this curve is observational; the randomized lead is the check on it.
- The delayed probe (1 to 7 days) by arm.
- Seconds spent on the word's cards, before the meeting and in all, by arm.

## Between looks

Allowed: counts of units per arm and stratum, checks that events are logged and well formed,
anything that does not tabulate an outcome by arm. Not allowed: outcomes by lead, by
`first_card` or by lane.
