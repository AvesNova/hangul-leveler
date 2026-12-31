# Reading-to-quiz validation

The developer validation quiz shows every real word with its reveal and records both taps. A
slot is a made-up word with the usual chance (6%, no reveal); otherwise it is drawn from a
four-part mixture (the first batch of four-button answers, 2026-12-19, was drawn with 30%
retest and 30% reading; every answer records the shares it was drawn with):

| Component | Share of real-word slots | Words | Within the component |
|---|---|---|---|
| retest | 10% | last answered on the old three buttons | balanced over (that answer, meaning ever shown) |
| reading | 50% | read in any book and not quizzed since | balanced over (outcome, delay) |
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
  and taps are asked far above their share of the words read. A word is eligible once its
  text was read and until a later quiz presents it.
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
need a bank gloss. A word the study blocks have in hand is in no branch. Pre-reading probes
belong to a separate collection.
