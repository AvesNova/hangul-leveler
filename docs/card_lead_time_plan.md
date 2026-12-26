# Card lead-time experiment: analysis plan and stopping rule

Written 2026-12-21, before any comparison of the arms, and agreed with the owner that day. The
analysis follows this plan; anything else is reported as exploratory. The analysis is
`leveler learner lead-time-look` (`src/leveler/lanes/lead_time_analysis.py`), written the same
day on made-up data, before any section of the experiment had been read; the definitions marked
"as built" below were fixed then.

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
  own section, else 0. As built: the meetings are the reading reviews of the scheduler
  (`lanes/reading_reviews.py`); the first meeting is the occurrence of the word in its section
  whose earliest review is first, and it is opened when any review of that occurrence is a tap
  or a check. A unit with no meeting in a counted section is an error, not a missing value
  (but for a word that is not in its section's per-word record, which is left out and counted:
  amendment of 2026-12-25 on the distinct word).
- **Model:** logit P(Y = 1) = logit(p) + a_s + g * L, where p is the word's forecast tap chance
  logged at assignment (fixed before the outcome), L its lead in sections, and a_s one intercept
  per set of leads that was possible for its section (`sections_before` 0-1: {0}; 2-3: {0, 2};
  4-5: {0, 2, 4}; 6 and more: all four). The strata keep the comparison inside words that had
  the same draw. Words of the first stratum have one possible lead and carry no information on g.
- **Statistic:** z = g_hat / SE(g_hat), maximum likelihood, SE from the observed information.
- **When there is no estimate (as built).** A stratum whose units all have one outcome is left
  out of the fit and named in the report: its intercept runs to infinity and its units say
  nothing about g. If g still has no maximum-likelihood estimate (the lead separates the
  outcomes, or one lead only among the units that can inform it), the look reports "not
  estimable" and the experiment continues; at the last look it stops without an estimate.

## Looks and stopping

A section counts once it was assigned under this design with a lead possible
(`sections_before` not null) and the reader has finished it. As built: "under this design"
means the assignment's logged settings hold `lead_sections` (the assignments made before the
experiment do not, and never count), and "finished" is the first word block opened at the end
of the section (`block_start` with trigger `section_end`), whose time orders the sections. A
look uses exactly the first 15, 30, 45 or 60 counted sections, so the command gives the same
answer however many sections have been read since, and running it again is not another look.
Before 15 counted sections it reads no outcome at all. There are four looks, after 15, 30,
45 and 60 counted sections, and no comparison of outcomes by arm between them.

1. **A difference.** Stop at look k if |z| reaches the bound b_k = 2.024 * sqrt(4 / k): 4.05,
   2.86, 2.34, 2.02 (O'Brien-Fleming bounds for four looks). The chance of stopping for a
   difference when there is none is 5% over the whole experiment, two-sided; testing at 1.96 at
   each of four looks would make it about 13%. The bounds assume equal information between
   looks; the first sections have fewer words with every lead possible, which makes the early
   looks, if anything, harder to pass.
2. **No difference worth having.** Let D be the fitted difference in opening probability
   between lead 6 and lead 0. As built: the mean, over the fitted units that could have drawn
   more than one lead, of sigmoid(logit(p) + a_s + 6 g) - sigmoid(logit(p) + a_s), each unit
   with its own forecast and its stratum's intercept. Stop at look k if the interval
   D_hat +/- b_k * SE(D_hat) (delta method) lies within +/- 0.10. The lead is then chosen by the
   secondary outcomes.
3. **The maximum.** At 60 counted sections the experiment stops whatever z is, and the result
   is reported with its interval.

Rough sizes, assuming an opening chance near 0.4 and every lead possible from the start (9.6
units a section): the standard error of D is about 0.42 / sqrt(sections), so stopping for a
difference needs |D| of about 0.44 at 15 sections, 0.22 at 30, 0.15 at 45 and 0.11 at 60.

### What the rules do, by simulation

Made-up experiments of 60 sections (12 timed words a section, forecasts uniform between 0.1 and
0.7, the first six sections with 0 to 5 sections before them and the rest with 6), 1,500 per
row. "Stopped for a difference" is cumulative over the looks.

| g per section | true D | by look 1 | by look 2 | by look 3 | by look 4 | mean sections read |
|---|---|---|---|---|---|---|
| 0.00 | 0.000 | 0.0% | 0.5% | 1.6% | 5.2% | 59.7 |
| 0.05 | 0.064 | 0.0% | 2.0% | 9.2% | 21.9% | 58.3 |
| 0.10 | 0.129 | 0.0% | 11.0% | 39.8% | 65.2% | 52.4 |
| 0.15 | 0.193 | 0.6% | 31.5% | 78.1% | 95.0% | 43.5 |
| 0.20 | 0.254 | 1.3% | 62.6% | 95.8% | 99.8% | 36.0 |
| 0.30 | 0.362 | 10.5% | 95.6% | 100% | 100% | 29.1 |
| -0.10 | -0.119 | 0.0% | 8.4% | 35.0% | 60.7% | 53.5 |
| -0.20 | -0.215 | 0.5% | 52.0% | 90.8% | 99.1% | 38.5 |

The false-stop rate with no effect is 5.2% (4.8% in the test's 2,000 experiments). Rule 2 never
fired in any row: at look 4 the interval's half-width is about 0.108, wider than the margin of
0.10, and it is wider still at the earlier looks. As the plan stands, the experiment therefore
ends early only for a difference, and otherwise at 60 counted sections with an interval of
about +/- 0.11 on D.

When the experiment stops, the draw is replaced by what was decided from it (one lead, or a
narrower draw), with the owner.

## Secondary outcomes (reported at each look; none stops the experiment)

- A card before the meeting (any lead) against none (`after` words and lane D), same outcome.
- Lane B against lane C.
- Every later meeting of the word (not built yet: it needs the card's retrievability at each
  meeting and a forecast for each later meeting). One curve over all meetings of words with a
  card: logit P(open) = logit(model forecast for that meeting) + f(state of the word's card at the
  meeting), the state being its FSRS retrievability and stability. The state depends on the
  reader's own answers, so this curve is observational; the randomized lead is the check on it.
- The delayed probe (1 to 7 days) by arm.
- Seconds spent on the word's cards, before the meeting and in all, by arm. From 2026-12-24 a
  card screen's time leaves out the time the page was hidden (`hidden_ms`); earlier answers count
  it whole, a few of them hours long. The change is by date and not by arm, and was made before
  any look.

## Between looks

Allowed: counts of units per arm and stratum, checks that events are logged and well formed,
anything that does not tabulate an outcome by arm. Not allowed: outcomes by lead, by
`first_card` or by lane.

## Amendments

### 2026-12-25: the back of a card shows the meaning the coming sections use

Made on 2026-12-25 KST at N = 8 counted sections, before the first look (look 0: the analysis
has read no outcome), and without reading any outcome.

- **What changed.** Until this change the back of every card showed the first three
  dictionary meanings of the word's dictionary form, chosen by spelling alone (the `gloss`
  logged at assignment). With it the back shows the meaning in context stored for the word's
  next use in the text ahead of the reader, the text a tap on that word will show on the page,
  followed by at most one clearly different meaning of a later use ahead. A word whose uses
  are all behind the reader (or whose uses ahead have no stored meaning) shows the meaning of
  its last use: the stored meaning of its latest use behind the reader that has one, and that
  one alone, so a card reviewed after the word's last use still says what the book said. Only
  a word with no stored meaning for any use in the written text (it is not in the book, or its
  sections' meanings are missing) shows the dictionary meanings as before. The dictionary
  meanings stay on the card, under "Definitions". As built: `src/leveler/app/card_back.py`;
  README, "The back of a card".
- **Every lane alike.** The rule looks at the word and the written text of the book, never at
  the lane, the lead or `first_card`, and it applies to every card from the same moment. What
  it gives differs with the text: a word of lanes B and C is in the text, so its card shows a
  meaning from the text before and after its last use; a lane A word (not in the book) has no
  use there and keeps the dictionary meanings.
- **Why.** The owner flagged three times that a card taught one meaning of a word and the
  book then used another: the back had been written without looking at the text.
- **What is logged.** The `item_shown` line of every card shown since the change has a
  `card_back` field: the text shown, its source (`meaning_in_context` for coming uses,
  `meaning_in_context_of_last_use` or `dictionary`) and, when it is not a coming use's, why
  (`fallback`). The first such line dates the change in the log.
  Lines of cards shown before have no such field; those cards showed the `gloss` of the word's
  assignment. No line was rewritten.
- **What did not change.** Lane assignment, the draw of the lead, which sections count, the
  scheduler and its grades, the logging of reviews, and every definition in this plan. The
  change is by date and not by arm.

### 2026-12-25: a card is of one distinct word, not of a spelling

Made on 2026-12-25 KST at N = 9 counted sections, before the first look (look 0: the analysis
has read no outcome), and without reading any outcome.

- **What changed.** Until this change a tracked word was a spelling: its card, its reviews by
  reading and its first meeting counted every word written so. With it a tracked word is one
  distinct word of the dictionary (`src/leveler/text/lexicon/words.py`; two different words
  that share a spelling are two, the senses and forms of one word are one), and every text
  that is read has a per-word record that says which distinct word each position is
  (`src/leveler/books/word_record.py`). The lanes log names a word by its distinct word's
  identity; a card still shows the spelling.
- **The words already assigned.** Each got one identity, by a rule that reads the word, its
  section and that section's record and nothing else: a word from a section's text is the
  distinct word of the first position of that section's record whose dictionary form is the
  word's spelling; a word from outside the book is the most basic word of its spelling and
  word class (the dictionary's level, then its order). For a word that is the only one of its
  spelling nothing changes; a word whose spelling several distinct words share is now a card
  of one of them.
- **A word that is not in its section's record is left out of the looks, and counted.** The
  analysis at assignment can have read a word in a section that the section's record says is
  not there (a form of another word, or the text cut otherwise). Such a word keeps its card, as
  the most basic word of its spelling, but the card taught a word that does not stand in its
  section, so there is no meeting to measure. The owner decided on 2026-12-25, before any look
  (look 0), that such a word is left out of the primary analysis and of every secondary table,
  and that every look report states how many were left out (one number, not by lead, first
  card or lane). The rule reads the section's record and the assignment only, never an answer,
  a tap or any other outcome (`lead_time_analysis.words_not_in_their_record`). Every other
  unit with no meeting in a counted section is still an error that stops the look.
- **A section is assigned once its text has its record.** From this change a written section
  offers words to track only once its text has its per-word record, so a word drawn from a
  section's text is a word of that section's record. A section without one is skipped
  (`assignment_skipped`, reason `section_has_no_word_record`) and assigned by a later block
  once it has it, as a section that was not written yet is.
- **Meetings.** A meeting of a tracked word, for the scheduler's reviews by reading and for
  the first meeting of this plan, is an occurrence of its distinct word. An occurrence of
  another word of the same spelling is no meeting and no review. The reviews by reading
  already logged stay with the card they were given to.
- **Every lane alike.** The rules look at the word, its spelling and the record of the text,
  never at the lane, the lead or `first_card`, and they apply to every tracked word from the
  same moment.
- **Why.** The owner decided that every distinct word is tracked on its own: two words that
  share a spelling are learned separately, and a card of one says nothing of the other.
- **What is logged.** The conversion rewrote every name of a word in
  `reader/word_lanes.jsonl` from the spelling to the identity and changed nothing else in any
  line; the log as it was is kept beside the conversion script in the private repository's
  commit tagged `format-v7`. The answers the word blocks wrote to the learner's log got the
  key `distinct_word`. The conversion prints how many of each it changed when it is run.
- **What did not change.** Lane assignment, the draw of the lead, which sections count, the
  scheduler, its grades and every card's memory, and the logged outcomes. The change is by
  date and not by arm.

### 2026-12-26: the word block decides each item one item ahead

Made on 2026-12-26 KST at N = 9 counted sections, before the first look (look 0: the analysis
has read no outcome), and without reading any outcome.

- **What changed.** Until this change the server decided each item of a word block when the
  answer to the item before it arrived, and the page waited for that reply before showing it.
  With it the page holds the item after the one on show and shows it at the tap: each item is
  decided when the answer to the item two before it arrives (the first two when the block
  starts), while the item before it is on show and unanswered (`src/leveler/lanes/block.py`,
  "One item ahead"; README, "The word block"). After a probe item or an extra item on show the
  ordinary rule decides. After a card on show it decides too when another card is showable
  (step 1): spacing holds the card on show back whatever its answer, so the draw is the same
  for every answer. When no other card is showable the item ahead is drawn whatever the
  answer: a card that is better early, let through by spacing and not due within the waiting
  window, uniformly (reason `better_early_ahead`); else a due probe item, uniformly
  (`spacer_ahead`); else an extra item (`extra_ahead`). A probe item that is not due yet is
  never drawn. When no extra item can be had either (an empty pool, or no learner model) the
  item is decided at the card's answer as before, and the page waits.
- **The end of a block is decided at the answer to its last item.** When the rule gives
  nothing after the item on show, nothing is sent after it; the page waits for the reply to
  its answer, and at that answer the rule decides again. So a card that fell due or became
  better early while that item was on screen is shown in the block as before the change, and
  a block open when the change was deployed cannot end early. A block whose last item is a
  card ends with one filler after it.
- **What the replay says.** A replay of the log as it stood (22 blocks, 1478 card answers,
  1812 items shown; pooled, by no lane, lead or `first_card`), each decision made on the
  logged state at the moment it would now be made: of the 1478 decisions after a card on show,
  1331 are the draw of step 1, 105 send a better-early card ahead, 16 a probe item and 26 an
  extra item; the fallback never occurs (the extra pool held at least 23,574 words). Every
  card sent ahead as better early was shown later in the same block anyway. A filler sent ahead
  where the block really had none adds an item: 16 in all (0.9 % of the 1812 items; 0.8 a block
  on average over the 20 blocks with a card, at most 2), 11 of them before a block's end. In 36
  decisions the better-early card takes the place of a filler the block really showed, which
  can save an item. The replay does not follow how one change moves the items after it.
- **The page.** At the tap the page shows the item it holds and sends the answer in the
  background; it is at most one item beyond what the server has taken, and an item answered
  before then waits, marked, with "Saving…" after 0.3 seconds. Answers, corrections and Later
  wait in one ordered outbox in the browser (separate for the dev view), sent in order and
  again after 1 s doubling to 15 s, without limit, until the server takes them; flags have a
  queue of their own and hold nothing back. Later closes the block at once and is sent behind
  what waits. Once a send has failed, inside a block or while one opens, the panel says that
  the server cannot be reached and offers to go on reading, until a send succeeds. A block
  opens only once the outbox is empty. So an entry that keeps getting a server error (5xx) is
  sent again without end and holds every entry behind it, and every block after it needs "Go
  on reading" until the server is fixed; such a block is skipped with that sign on the panel.
- **What cannot happen in normal use takes one path.** An answer, correction or Later that
  the server refuses for good (4xx), an answer or correction this page waits on that another
  tab sent while this page was not sending it itself, or an answer this browser cannot store,
  shows a notice that stays until the reader dismisses it, and the block stops on this page
  without its end: reading goes on and the block is not asked for again. The server still has
  the block open: opening the same section's block again (a reload at its end) takes it up at
  the item the server has on show, which can be one whose answer the server refused (it was not
  saved) but never one whose answer it took; the next block that opens ends it as another
  block started, and what was left in it stays due. A refused entry is dropped by the page and kept by the server, with
  the reason, in `reader/refused_word_block_requests.jsonl` (one refused before it reaches the
  block, for a malformed body, is only in the server's console); the entries behind it are
  still sent in order, each handled the same way. An error once a request is recorded is a
  server error (500), not a refusal.
- **The first screen of every item ignores taps for 600 ms**, and any tap whose press began
  before the item appeared; the 250 ms guard on the second screen is gone.
- **Every lane alike.** The rule looks at the items of the block, never at the lane, the lead
  or `first_card`, and it applies to every block from the same moment. The change is by date
  and not by arm.
- **What is logged.** An `item_shown` line is now written when the item is decided and sent,
  one item before it is on screen: its time is the time of the answer to the item two before
  it, and in the log it comes before the answer line of the item before it. When an item was
  on screen, and for how long, is in its answer's screen times from the phone as before, so
  `seconds_on_screen` keeps its meaning. A `block_end` line's `showings` counts the items the
  server knows were on screen: up to the item named by Later, or the item on show when another
  block started. An item held ahead then was not shown, and the state drops it from its block
  (`Showing.withdrawn`): it is no showing anywhere, in the lead-time analysis neither, its word
  is no extra word if it was an extra item, and the health check counts such items
  (`items_held_ahead_never_shown`). The count can be wrong in two ways, both rare. An item
  held ahead that the page did show while the answer before it never reached the server counts
  as not shown. And when the reader goes on reading while the request that opens a block is
  still under way, the server may open a block the page never shows: its first item counts as
  on screen when the next block replaces it, and if that item is an extra item its word stays
  used. In every block before this change `showings` equals the number of items shown, so no
  line was rewritten. The reasons `better_early_ahead`, `spacer_ahead` and `extra_ahead` date
  the change in the log.
- **Answers that arrive late.** A card's review is timed when its answer reaches the server,
  as before. With the end confirmed by the server, an answer normally arrives within a
  reconnect of its tap; one that arrives late (the reader left with Later and the answer was
  still waiting, or the phone went on reading offline) is timed at its arrival, which can put a
  card review after a reading that really came later than it. Such answers can be found in the
  log from the line's time against the phone's `answered_at` in its screen times.
- **The candidate list of extra items** is rebuilt in the background after a fit or a new
  section; until then the previous list is served, without the words the book uses now. A
  rebuild that fails is raised at the next draw.
- **What did not change.** Lane assignment, the draw of the lead, which sections count, the
  scheduler and its grades, the fields of the answer and review lines and when a review is
  timed (at the answer's arrival, as above), and every definition in this plan.

### 2026-12-26: the sections so far are a trial run, and their data is opened

Decided by the owner on 2026-12-26 KST at N = 10 counted sections, before any comparison of the
arms: look 0 had read no outcome, and nobody had tabulated one by lead, by `first_card` or by
lane.

- **Why.** The experiment estimates what an early card is worth, and that number belongs to one
  card design. Since the experiment began the back of the card, the item a card stands for and
  the rule of the word block have changed (the three amendments above), and the front of the
  card and the meanings step are about to change. An estimate over such sections is an average
  over designs that will not exist.
- **What changes.** Every section counted under this plan so far, and every section read until
  a new plan is written, is a trial run. Its outcomes may be looked at freely, by arm, to find
  faults in the data path and the analysis and to decide what the real experiment should test.
  The looks, bounds and stopping rules above no longer apply to these sections: nothing is
  stopped or concluded from them under this plan. No date is set for the real experiment; it
  starts when the card design, the item definition and the meanings step are settled, under a
  plan written before its first section is read.
- **What must hold later.** No outcome of a trial section enters the analysis of the real
  experiment. Its units are words first assigned after its plan is written. The trial data may
  shape that plan (what is compared, how many sections, which outcome), which is what a trial
  is for; it is not evidence in it.
- **What an analysis of the trial data is worth.** At N = 10 the plan's rough size gives a
  standard error of D of about 0.42 / sqrt(10) = 0.13, so only a very large difference would
  show; a difference seen here is a reason to test, not a result. The reader is also the
  subject, and knowing a trial result could change how the reader taps; while reading, the
  reader cannot tell which lead a word drew.
- **The command.** `leveler learner lead-time-look` still reads outcomes only from 15 counted
  sections on and only at the four looks. Analyses of the trial data are run with the functions
  of `lanes/lead_time_analysis.py` from outside the command and are reported as exploratory.
  The command is rewritten with the new plan.

### 2026-12-26: one review per meeting, and cards put right

Made on 2026-12-26 KST during the trial run (the amendment above), whose data is open.

- **One meeting is one review.** Until this change every tap on an occurrence was a review of its
  own, so an occurrence tapped twice and then marked "just checking" gave the scheduler Again and
  then Hard. Now an occurrence gives one review, by the reader's last mark on it, as the learner
  model reads it (`lanes/reading_reviews.py`): no tap or an undo Good, "just checking" Hard, a tap
  Again, timed at the first tap after the last undo.
- **What it changes in this plan's outcome.** A first meeting is opened when its one review is a
  tap or a check. That differs from before only where a word was tapped more than once and the last
  mark was an undo: before, the earlier tap still counted as opened; now the meeting is not opened.
- **A meeting is reviewed once**, at the first block after it. Before, a tap made on it later in
  the same section added a review.
- **Marks made after that block still count for "opened".** The outcome of this plan is read from
  the whole reading log when an analysis runs: a first meeting the reader looks up after a block
  took it in as not tapped, before opening another chapter, is opened here, though the scheduler
  keeps the Good it was given.
- **A unit of the text is one meeting.** Where an older analysis had cut one word into several
  stored occurrences, they are one meeting now, as in the learner model. A unit that counts as a
  content word now and did not when its page was shown is a first meeting too, as the learner
  model already had it; in the trial data none of these is a tracked word in its assigned section.
- **Cards can be put right by a line of their own** (`card_repair`, `lanes/state.py`): the word a
  card stands for, its dictionary meaning, its memory without the reviews that were of another
  word, or its closing. Such a card can have a second "first" card, after its reviews of another
  word were left out; the learner's observation log gets a word's first finished card only, so
  nothing from the second. An analysis over trial data must read these lines; the real experiment's
  words are assigned after them.
- **What did not change.** What an untapped occurrence counts as, the grades, the scheduler, lane
  assignment, the draw of the lead and which sections count.
