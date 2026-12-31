# hangul-leveler: specification (V0)

The quiz, the reader (retold books and books read as written), the retelling loop, the preparation
of a book ahead of its reader and study blocks of flashcards are running. Personal
results, book texts and book-specific annotations live in the private data repository.

## 1. Goal

Help the learner enjoy books they want to read in Korean and acquire vocabulary along the way.
The project also provides a portfolio of applied ML and LLM post-training work.

**V0 is done when** the learner finishes a rewritten chapter of a chosen book on their phone,
understands the story (checked with held-out questions), and reports that it was enjoyable to read.

### Scope

| V0 | V1 (next) | Later |
|---|---|---|
| Book intake | Flashcards before each chapter (spaced repetition, FSRS-style) | Knowledge over time (hidden Markov model of learning and forgetting) |
| Learner model (dictionary-feature, latent-class) | Naturalness judge, validated against a native speaker's ratings | Retesting words once evidence ages |
| Pre-chapter quiz | | Meaning-space (embedding) features, once there is much more data |
| Rewriter (§5) | | English direction (Korean speakers reading English) |
| Reader with tap-for-meaning | | Training a small model for the rewriter (SFT, then RL) |
| Comprehension questions | | |
| "Words for this chapter" preview page (lightweight stand-in for flashcards) | | All-round vocabulary trainer (§11) |

### V0 in detail

**End-to-end flow, for the first chapters of the target book:**

1. **Learner model ready.** Fit from quiz evidence and calibrate for reading on the reader's
   observations (§3).
2. **Book intake.** Split the source into chapters, check the text and record the book
   (`docs/intake.md`); the term list and each word's meaning in place are made later, piece by
   piece (§4, `docs/preparation.md`).
3. **Pre-chapter quiz** (not built). At a scheduled transition, the reader starts a short quiz
   about the upcoming chapter and returns to reading when finished.
4. **Generation.** The server prepares a wanted book ahead of the reader (`leveler app
   --prepare`); the same steps can be run from the command line. Intake, prompts, writing, checks
   and bounded retries run autonomously (§5, `docs/preparation.md`).
5. **Reading.** The reader resumes at the last position and records taps. Flashcards have a page
   of their own (README, "Study blocks").
6. **After the chapter.** Ask the held-out comprehension questions and collect a brief note on
   how it felt.

V0 serves one learner over Tailscale, keeps a small library and prepares one wanted book at a
time. Offline reading and a validated naturalness judge are later work.

**Milestones and done-criteria:**

Each milestone is proposed to the owner before it is built (see `CLAUDE.md`). The app comes
early (M3) so every later step can be tried on the phone as it will be used.

| Milestone | Done when | Status |
|---|---|---|
| M1 Restructure | Package layout of §2 in place; behaviour unchanged; tests and lint green | done |
| M2 Learner model | Existing answers converted once into the observation log; dictionary-feature prior inside the latent-class model (ports `scripts/vocab_latent.py` and the features of `cv_ab.py`, private repo); reproduces `cv_ab.py`'s cross-validation results; calibration checked on held-out answers; returns the recall probability θ and the total-known estimate with a range; old models and the old test server deleted | done |
| M3 App skeleton + quiz | General and validation quizzes log answers; results are available on the phone over Tailscale | shipped with the two conditional reveal questions in §4 |
| M4 Reader and book intake | Import private Markdown, resume per book, and record reading observations; prepare contextual glosses and report difficulty | shipped: intake of EPUB and Markdown, meanings in context (per-word record) and a reading forecast fitted on reading outcomes |
| M5 Rewriter pilot | Generate a sample scene with an automatic brief, compare it with comparable raw text, and record cost and quality | shipped: the retelling loop and automatic preparation; retold books are being read |
| M6 Chapter flow | An adapted chapter, scheduled quiz transitions, and held-out comprehension questions work on the phone | adapted sections, their held-out quiz and the study blocks work on the phone; scheduled pre-chapter quizzes not built |
| **V0 done** | The owner reads chapter 1 in the app and finishes it; comprehension questions mostly right (target to set after the first try); his note says it was readable and enjoyable | |

## 2. Architecture

```
phone / laptop browser  ──►  web app (online)
                                  │ HTTPS
                             Python server (FastAPI)  ── observation log (JSONL) · files
                                  │
         text analysis · learner model · quiz builder · rewriter · scorer   (all Python)
                                  │
             LLM providers via thin adapters (§5): APIs or a local model; keys on the server
```

- **The server owns scoring and the learner model.** It sends precomputed chapter text with
  available glosses and prepared quiz items to the browser.
- **The browser handles interaction** including pagination, preloaded tap-for-meaning, and
  queueing observations for sync. It keeps a copy of the last 12 sections it was sent (none where storage is
  unavailable) and shows a kept one at once. Local bookmarks and marks can be restored from the server log. There is no offline service
  worker.
- **Frontend:** server-rendered HTML (Jinja templates) with htmx and plain JavaScript for the reader.
  Phone-width layouts, light and dark themes, and a web app manifest (installable on the home
  screen).
- **Deployment:** first on the owner's laptop, reached from the phone over Tailscale (a private
  network between his own devices; the laptop must be awake and running the server). Later, a small
  cloud server if always-on is wanted.
- **Two repositories:** this public code repository, and the private
  `AvesNova/hangul-leveler-data` (frequency lists, KRDict exports, books, personal data,
  experiments), checked out at `data/external/`. Code finds the data directory through
  `leveler.paths` (`LEVELER_DATA_DIR` overrides it).

### Package layout

```
src/leveler/
  text/         analyser (Kiwi → lexical units), names, lexicon (frequency sources, dictionary,
                distinct words), coverage scorer and validity checks
  learner/      the learner models, observation log, quiz item selection, evidence from taps
  books/        intake (EPUB/Markdown → text and chapters), term list (glossary/), per-word record
  rewrite/      plan, prompts, LLM providers, the retelling loop (§5), meanings, run logs
  preparation/  what is made for a book ahead of its reader: states, work, ceilings, ledger
  scheduling/   FSRS-7, a memory's first state, what an untapped reading does to a memory
  study/        one memory per word from the events of all logs; what testing, teaching or
                reviewing a word is worth per second: gains at dated future meetings, expected
                seconds, reading pace, general frequency
  app/          FastAPI routes, templates, static files (the reader's and quiz's JavaScript)
  cli.py
```

### Data model (first cut)

- **Observations** (everything the learner did: test answers with their follow-ups, later
  taps, read-past words, comprehension answers) are an **append-only JSONL log** in the private
  repo, one event per line: the data is a log by nature, each session adds a few readable lines,
  backups are small pushes, and at one learner's scale it loads in milliseconds. Derived values
  (frequency rank, θ) are computed, not stored.
- **A word is a distinct word.** What the learner model tracks, what reading evidence is booked
  under and what a card teaches is a *distinct word*: two words that share a spelling (the
  dictionary's homonyms, "eye" and "snow") are two; the senses, uses and conjugated forms of
  one word are one. Which dictionary entries are one word is decided by the reading language's
  own standard dictionary, as data: entries of one spelling under one numbered headword of
  표준국어대사전 are one word (`text/lexicon/headword_mapping.py` builds the table; two entries of
  one word class are always two words, an entry without a headword is one of its own, but for
  -적 noun and determiner pairs that dictionary does not list, which are joined). It is
  named by an identity every consumer treats as opaque
  (`text/lexicon/words.py`): the dictionary's own permanent id of the word's first entry
  (`krdict:72704`), or `spelled:<form>` for a word no entry explains. The id is the
  dictionary's, so it survives a rebuild of our tables, and it says nothing of the language.
  Should a rebuilt table join the entry an identity names to another word, a record's
  identity is read as that word (`WordIndex.canonical`), while a card word, which is compared
  as stored with the words of the texts, is refused until the study log is converted
  (`WordIndex.require_canonical`, checked when the study state is loaded).
  An occurrence a stored page has with no unit at its place in the record or the analysis is
  booked under its stored form as spelled, not under the most basic word of that spelling as a
  bare quiz answer is (a known difference; no logged occurrence is in that case today).
  Code alone gives a unit the word of its dictionary form's most basic entry in the analyser's
  exact word class (`WordIndex.default`); in text that is read, the per-word record says which word
  each position is.
- **The per-word record** (`books/<slug>/words/NN.json`, `books/word_record.py`): one record per
  section of text the reader reads, one entry per tappable position: what stands there (word,
  unknown word, name, invented word, grammar), which distinct word it is and how that was
  settled, and what it means here. Written once, when the section becomes ready
  (`rewrite/meanings.py`: the words call picks among lettered homonyms and corrects the
  analysis where it is wrong, the grammar call explains the grammar; `docs/glossary.md` §4),
  for a retold section and a section read as the book has it by the same code. The page, the
  popups, the reading evidence and the cards read it and nothing else; the analyser does not run
  again for a recorded text. `leveler rewrite meanings --remake` (development) writes a record
  again and prints what changed. A word made up for the book's world keeps the kind `invented`,
  apart from `name`, whether the term list or the model found it, and is named by its dictionary
  form. It is no distinct word of the learner today (no evidence, no card, no quiz item); the
  kind is kept apart so that the scorer can later count it in a category of its own (owner,
  2026-12-25). A name's or an invented word's entry also holds its `description`: what the
  term list said of it when the list had been made through the passage the position lies in
  (`GlossaryRun.description`: the latest description written at or before that step, never a
  later one, which could tell what the reader has not read yet; an alias has its term's from
  the step that listed it as an alias), or, of a name the words call found itself, what that
  call said. In a retold section the step is the list's last one that ends at or before the
  end of the part of the source the section retells (`rewrite_view.RewriteSection`), not the
  end of the source chapter. No model is called for it.
- **An answer names its distinct word or none.** `distinct_word` of an observation is the
  identity the answer is about when the asker knew it (a card of a word of a text), else null: a
  spelling shown alone (the bare quiz) counts for the most basic word of that spelling.
- **The answer scale.** Every vocabulary answer carries a required `answer_scale`, the buttons
  its taps were given on, written right before `answer`: `know_familiar_new` (three buttons:
  `answer` is `know` / `familiar` / `new`, then a reveal question that depends on it) or
  `unknown_familiar_guess_known` (four buttons: `answer` is `unknown` / `familiar` / `guess` /
  `known`; where the meaning was then shown, a second tap `unknown` / `known` is stored in
  `follow_up.self_grade` with path `self_test`, next to the first tap, never replacing it).
  Both taps are stored as pressed. No category of one scale is mapped to a category of the
  other, and the scale is never inferred from `source`: a model reads the two as separate
  readouts of the same word (§ learner model).
- **The follow-up record.** Every vocabulary answer carries a required `follow_up`:
  `{path, path_probability, decided_before_answer, multiple_choice, self_grade, reveal_protocol}`. `path` is
  `none` or `self_test`, drawn before the answer, and `path_probability` is the
  probability of the path actually taken (`null` only in old converted data where it was
  unknown). Early logs also hold a `multiple_choice` path and record,
  `{version, options, correct_option, chosen, correct}`: multiple choice is no longer asked, no
  model uses it, and the log reader keeps parsing those old records (the field is null in new
  ones). On three buttons `self_grade` is `match` / `miss`, `recognized` / `unrecognized`, or null:
  the outcome names encode which question was asked, and `reveal_protocol` distinguishes
  `conditioned` from `recoded` outcomes. On four buttons it is the second tap, `unknown` /
  `known`, or null, and there is no `reveal_protocol`. A made-up word keeps the path it drew but has
  no self-grade: the quiz just moves on and never says the word was made up.
- **The screen timeline.** Every answer carries a required `screen_times`:
  `{session_started_at, time_zone, screens: [{screen, shown_at, answered_at, duration_ms,
  hidden_ms, choice, actions}]}`, one entry per screen shown, in order (`actions` lists what else was done
  on the screen, `[{action: "definitions_opened" | "examples_opened", at}]` with the phone's local
  time: the learner opened a dictionary section of the card; a noisy note for analysis that feeds
  no model and no schedule; records without the key have none) (old records can hold a `made_up`
  screen with a null `choice`: a card "that was a made-up word", no longer shown).
  Timestamps are ISO 8601 with milliseconds and the phone's local UTC offset
  (`2026-12-03T09:14:05.123+09:00`) so the local time of day can be analysed; `duration_ms` comes
  from the phone's monotonic clock (`performance.now()`), so a clock change cannot corrupt it.
  `hidden_ms` is the part of `duration_ms` the page was hidden (the phone locked, another app or
  tab in front), on the same clock: time away, which no total of time on items counts
  (`screen_times.visible_ms`). It is null or absent where it was not measured (records from
  before 2026-12-24), and those count whole; a screen left on show with the phone awake also
  counts whole, so totals of screen time still need a robust estimate.
  `choice` is what was pressed (the answer button or the self-grade button; null on a screen that asks nothing); `time_zone` is the phone's zone name.
  The phone sends the answer once the item's last screen is done, and the server checks that the
  timeline lists exactly the item's planned screens. `null` only on lines converted from before
  the timeline existed. Flag and correction lines take the phone's local time the same way.
- **Flag, learn-later and correction lines.** Three more record kinds share the log; none edits
  an answer line. A `flag` line `{id, time, source, kind: "flag", target, word, screen, flagged, note}`
  says the learner marked an item as odd ("this made-up word looks like a real loanword");
  `target` is the observation id, `screen` where the button was tapped, `flagged` false when the
  flag was taken off again, `note` optional text. The latest flag line of a target decides. Flags
  are not evidence about knowledge: readers keep them apart and no fit sees them. A `correction`
  line `{id, time, source, kind: "correction", target, field, old, new}` records that the
  learner changed `answer` or `self_grade` (the back button) after giving it; the original tap
  stays in its line because misclicks are data. `read_log` applies corrections in file order, so
  every model and summary sees the effective answer and self-grade. A `learn_later` line
  `{id, time, source, kind: "learn_later", target, word, wanted}` says the learner starred a word
  to learn later (`wanted` false: star taken off); the latest line of a target decides, and like
  flags it never enters a fit. Ids are unique across all kinds, and a flag, learn-later or
  correction line must point at an observation in the log.
- **Selections.** Every real word's `selection.parameters` say what the log held about it at
  the draw: `meaning_shown_before`, `earlier_answer_count`, `hours_since_last_answer` (null if
  never answered), `last_answer` and `last_answer_scale` (the buttons it was given on; both
  null if never answered). A word drawn by the validation quiz has `selection.design`
  `validation_four_part_mixture` and the parameters listed in `docs/validation_plan.md`. A
  word drawn by the general quiz has `selection.design`
  `uncertainty_sd_with_floor` and parameters `recall` (its θ; older lines call it
  `probability_known`), `recall_sd`,
  `uncertainty_share` (0.75), `floor_design` and `floor` (its parameters), `made_up_share` and
  `remaining_pool`. Its `probability` is `(1 − made_up_share) ·` the word's weight in the draw
  over the words not yet drawn in that session (§4). Lines written by the earlier mixture and
  repeat designs keep their own parameters.
- **Old formats are converted once**, not read forever: a conversion script turns them into the
  current format, is committed (so it can be inspected if the data later looks odd) and then
  deleted.
- Books, chapters, sections, rewrite runs (every model call with prompt hash, output, check
  results, tokens) and their questions are files; SQLite only if real queries over them are
  needed.

## 3. Learner model

Predicts, for any word, how likely the learner is to recall or understand it. Two models over the
same word features, fitted to different evidence, are in use:

- the **shared continuous strength model** (`learner/current_strength.py`, `strength_models.py`),
  used by the reader's forecasts, the text scorer (`score`, `explain`), the rewrite plan and its
  checks, and the general quiz's draw. Each word has a Gaussian strength, with its prior from the
  word features; quiz answers (each scale its own readouts) and reading outcomes (tap, check or no
  tap, at the word's repeat count, with a tap-rate offset per book) are read off it. It is static
  (no forgetting) and fitted to all real-word quiz answers, the tests and first
  cards of the study log (`study/evidence.py`) and reading outcomes
  (`docs/learner_model_design.md` §9);
- the **three-class quiz model** (`learner/current.py`, `class_model.py`), fitted to quiz answers
  only (made-up words included; a real word's answers after the first one that showed its meaning
  are left out), behind the results page, the total estimate on it and `leveler learner check`.

The design of the quiz model, the evidence behind it and the comparison that chose it are in
`docs/learner_model_design.md`. The three-class model:

- **Three classes per word: unknown, learning, known.** A hidden state of the word for this
  learner, not the click. Unknown: no idea, answers are guesses. Known: the learner recalls the
  word reliably. Learning: in between, sometimes recalled, sometimes not. Repeats showed that one
  fixed known/unknown state cannot explain the answers; a middle class can.
- **Class prior from word features.** An ordered logit on ln(frequency rank) plus one-hot KRDict
  facts (origin, part of speech, learner level, broad topic; "no dictionary entry" is its own
  category, and derived 하다/되다/시키다 verbs borrow their noun stem's facts):
  P(class ≥ learning) = sigmoid(η − c₁), P(class = known) = sigmoid(η − c₂), η = β·x. L2
  shrinkage on β, its strength chosen by word-level cross-validation. Only ln(rank) is
  standardised; one-hot columns stay 0/1 so rare categories are shrunk as much as common ones.
- **Every user action is evidence.** Each class has a distribution for the first tap
  (Know / Familiar / New) and separate binary distributions for Match and Recognized; the first
  tap determined the reveal question. Answers given on four buttons have distributions of their own in each
  class: one for the first tap (Unknown / Familiar / Guess / Known) and one binary
  distribution for the second tap (Unknown / Known) after each first tap, with pseudo-counts
  in the same style. The two scales share only the word's class; θ stays P(Know, then Match),
  the three-button readout, whichever buttons a word was answered on. The strength
  model likewise keeps the two scales apart, with emission groups (`first_of_four`, `second_after_<first tap>`) next
  to the three-button ones on the one strength scale. Old self-grades that followed a multiple choice (no longer asked) remain in
  the log but are not fitted, as the options had aided them. Made-up words are in class
  unknown by construction, which anchors what guessing looks like. All free probabilities are
  fitted by EM with weak pseudo-counts that fix the ordering of the classes.
- **Fitted on the answers the static model can use** (`occasions.fittable_observations`). The
  model assumes a word's class does not change and that occasions are independent given the
  class. Once the meaning has been shown, the learner may have learned it, so for each real word
  the fit uses its occasions up to and including its first occasion that showed the meaning
  (the self-test, or in old records the multiple choice): that occasion's first tap came before the
  reveal and its self-grade right after, so it stays whole. Later occasions of the word are left
  out of the fit, the checks and the bootstrap, but stay untouched in the log: they are the
  corpus for the future time model. The rule goes away with it (knowledge tracing on the three
  classes with an FSRS-style forgetting curve). `OccasionData.excluded_count` and the check
  report say how many answers it leaves out. `MODEL_VERSION` 8.
- **Fitted on all (usable) vocabulary answers,** general and validation alike: which word a quiz asked
  depended only on its features and on the model, not on the outcome, so the selection can be
  ignored in the likelihood, and most self-grades come from the validation quiz. Validation
  answers are therefore evaluated by word-level cross-validation like the rest (below), not by
  being held out of the fit.
- **θ_w, the quiz recall proxy.** θ_w = P(Know then Match on a self-test) =
  Σ_class P(class) · P(Know | class) · P(Match | Know, class). For an answered word P(class) is the posterior given its
  answers; for any other word it comes from its features alone. The results page shows it.
- **The strength model's quiz forecast is the chance known:** the chance that the word shown
  alone gets the top one of the four buttons ("known") as its first tap, with its variance (the
  general draw uses its square root). Three-button answers are evidence for it and no longer
  forecast. Scorer coverage, `explain` and the rewrite plan use the model's reading forecast
  instead (the chance the word's gloss stays closed).
- **Total.** The headline is Σθ_w over the KRDict nouns, verbs, adjectives and adverbs among the
  100,000 most frequent lemmas, with a 90% range from refitting to bootstrap samples of the
  words. `level_size` is the frequency rank where θ, averaged over words of similar rank,
  first drops below 0.5.
- **Checks** (`leveler learner check --report PATH`, report kept outside the repository):
  1. *Held-out words:* 5-fold cross-validation over words (a word's answers stay together; made-up
     words are split over folds too), the L2 strength re-chosen inside each training fold; the
     log-likelihood per answer on held-out words, per channel (first tap, self-grade), for all answers and for the validation answers among them.
  2. *Later-answer test:* fit on each word's first answer only, then predict the first tap of
     its later (unrevealed) answers from the first one; transition table and chi-square.
  3. *Calibration:* compare out-of-fold predictions with first tap Know, the two reveal
     outcomes separately, in bins of predicted probability.
  The results page shows the out-of-fold calibration for the first tap and the two reveal outcomes.
- **Fitting and use:** each fitted model is cached and refitted automatically when its evidence,
  the word facts or the lexicon change (`MODEL_VERSION` in each module for code changes).
- **Words without a KRDict entry** get an explicit "no dictionary entry" category whose weight is
  learned. They are 60% of the top 100,000 lemmas (8% of the top 1,000, 84% beyond rank 50,000);
  the general quiz includes some no-entry words so their weight is learned from more than a
  handful of answers; intake records the share of a book's tokens that match no entry.
- **Choosing between quiz model versions:** held-out log-likelihood of answers first, then
  calibration (0.9 must mean about 90%, or the rewriter's known-share targets mean nothing),
  then stability of the total estimate, then simplicity.

### Reading target and model comparison

Predict **P(understood in context)** for each eligible occurrence. In text that was read, a
lookup counts as not understood unless undone, a lookup marked "just checking" counts as a check
(between the two), and every other occurrence counts as understood.
Recall, recognition and inference can all lead to the same outcome. Opening a gloss remains a
recorded exposure even after undo.

What was read is decided per page group (a run of non-whitespace characters of the section's
text), never per page: a page is a window cut by the screen and type size of the moment, and the
same text is often seen in several views. A group is read once a page holding it has been turned
forward and it has been on screen, summed over every view of it, for at least a quarter of the
reader's usual time per group (the median over the groups they read last; 2 seconds until they
have read 1,000). It counts once, in the view where that first holds. A view lasts until its page
is first turned forward, else until the next page view begins; time in the background is left out.
Text flipped past, or on a page never turned, supplies no implicit understood labels; a lookup on
it still counts for its word once the text is read. The last lookup or check of a word that was not
undone counts, in whichever view of the text and whenever it was made; an undo takes back every
earlier one on its word, as the page shows it (`reading_evidence.PageView`).

The reading outcome does not specify the model's latent states or require binary quiz inputs.
The strength model forecasts it for each occurrence from the word's strength, its repeat count
and the book's tap rate, and `leveler learner pages` checks those forecasts by replaying the
reading log, each fit using only what was known before the page. When comparing models, hold out
whole stories and later a different book; evaluate probability error and calibration, ranking, and
errors in predicted page lookup counts. Repeated occurrences from a story belong in the same
evaluation group.

Track three different outcomes: understood in the passage, reading flow (page time and
interruptions), and retention after exposure. A word whose parts are familiar may be easy to
learn and still interrupt the first read. The reveal cannot establish what the learner could
infer unaided. Check whether an explanation sticks in a new sentence without the cue after a
delay. Keep the learner state static for the first comparison and log exposures and repeats so
later models can learn timing and forgetting.

## 4. Book intake and quizzes

### Intake, contextual glosses and difficulty

- **Book glossary** (names and invented terms): see
  [`glossary.md`](glossary.md).
- **Intake** (`docs/intake.md`): `leveler books add` takes an EPUB or a Markdown file, keeps the
  original, finds the chapters, checks the text and records the book, without a model call. The
  text is analysed with Kiwi's `cong-global` model and the longest lexicon match. Names and
  invented terms come from the book's term list; they are matched whole and excluded from
  difficulty counts.
- **Contextual analysis** is the per-word record (§2): when a section's text is ready, the words
  are checked against the dictionary's candidates and given their meaning here, in batches of about
  150 units (`meanings.BATCH_UNITS`) with a second round for those skipped or still open; the job
  of each grammar piece is asked the same way. No per-word human approval. A section whose record cannot be had
  from the model gets one without it (`docs/preparation.md`, "Ready"), and its popups show the
  dictionary meanings.
- **Page difficulty** uses the predicted understanding probability `p_i` for each occurrence.
  The expected lookup count is the sum of `1 - p_i`; the reader's section data carries it for the
  whole section and for each paragraph, with the rate per content word for each paragraph. Compare like-sized
  passages or a per-word rate. Derive targets from the learner's actual reading and enjoyment.

### Quiz design

- **First screen** shows the word alone with four buttons in one row: **Unknown · Familiar ·
  Guess · Known**. Known means a specific meaning comes to mind at once and the learner would
  stake an answer on it. Guess means a specific meaning comes to mind without that confidence
  or only after an effort (recall that is not fluent, either way).
  Familiar means the form rings a bell and no meaning worth checking comes. Unknown means no
  useful familiarity. The learner need not estimate a numerical probability on each item.
- **Second screen** (an item with a reveal) shows the meaning with two buttons in the place of
  the first row, the first under Unknown and the second under the other three answers, so
  that the likelier second tap is where the first one landed. What they ask depends on the
  first answer, and so does what they are called (`second_tap_labels` in `templates/item_screens.html`).
  After Guess or Known a meaning was in mind: **Wrong · Right**, a check of recall. After
  Unknown or Familiar none was: **New · Recognise**, whether the word is recognised now that
  its meaning is seen. The tap is stored as `unknown` / `known` under either name, next to the
  first, never instead of it; a model reads it together with the first tap, and a card is
  graded Good or Hard only after a right recall (Known then Right, Guess then Right). The
  second screen takes a tap at once; a new item's first screen takes none for its first
  600 ms, nor one whose press began before it appeared. Nothing else moves between the two
  screens.
  Whether an item has a reveal is decided before the answer and logged.
- **The three buttons used before** (Know · Familiar · New, then Match · Miss after Know or
  Recognized · New after the others) are no longer asked. Their answers stay in the log as
  what they were, on their own scale, and are never counted or drawn as four-button answers.
- **Historical answers** were converted using the effective first answer. The mapping is
  `kk → k1`, `kr/kd → k0`, `rk/rr → r1`, `rd → r0`, `dk/dr → d1`, and `dd → d0`,
  where `k/r/d` index the old button positions. The log records the resulting outcomes as
  recoded measurements because the historical prompts were different. The old values and the
  one-time migration script remain in Git history.

- **One quiz component, three word pools.** The learner eventually just sees "quizzes"; in
  development the three levels stay explicit:

  | Level | Word pool | Chosen for |
  |---|---|---|
  | General | the whole frequency list, plus made-up words | the overall estimate: spread across frequency bands, so very common and very rare words keep being tested, not only uncertain ones |
  | Pre-book (not built) | words in the book, weighted by occurrences in the whole book | the words this book needs most |
  | Pre-chapter (not built) | words in the next 1–2 chapters, plus a few look-back items (recently glossed or read-past words) | the next chapters, and measuring learning |

  Pre-chapter value = occurrences ahead × uncertainty (p(1 − p), widened when there is little
  direct evidence). Short: 20–40 items. V0's plan is the pre-chapter quiz beside the general one;
  pre-book comes later.
- **Developer validation set (M3):** the `validation` quiz type: words drawn by a four-part
  mixture (`docs/validation_plan.md`), not by uncertainty, which would skew the set towards hard
  cases, every real word followed by a follow-up. Its answers are marked and reported apart; they
  are fitted like the rest (§3), and model choices are tested on them by word-level
  cross-validation: calibration of θ, the "familiar" assumption (§3), and what the self-grade
  says. The `general` quiz keeps choosing the most informative words.
- **Quiz timing:** when a pre-chapter quiz is scheduled, the corresponding page turn opens it
  automatically and completion returns to reading. Chapters range from two pages to dozens, so later
  quiz breaks should not be tied to chapters: each break interrupts reading, but each stretch
  without one is rewritten on older information about the learner, and reading speed matters
  (struggling → quiz sooner; breezing through → less often). Reading time is logged per page view
  so the rule can be designed from data.
- **Quiz types are settings** (`learner/quiz_types.py`, one `QuizType` per purpose): how words
  are drawn (a design from `quiz_design.py` with parameters), the follow-up paths with their
  probabilities (which may depend on the word's θ), whether the learn-later star is offered
  (`offers_learn_later`: both), whether answered words stay in the pool (the draw's `pool_includes_answered`: general), and the length presets (20 / 40 / 80, or any number;
  Start with no number typed uses the default, 40). Changing a quiz (the general quiz asking the self-test more often) is a change to its entry there. The session builder draws each word (its
  selection probability is recorded), then its follow-up path (the path probability is recorded)
  and lists the item's screens in order; the phone only walks them. A word that the
  study blocks have in hand is in no quiz's pool: the blocks decide when it is shown. A quiz
  answer that ends in the meaning is an event of the word's memory like any other
  (`study/word_memory.py`).

  | Type | Draw | Follow-up |
  |---|---|---|
  | general | all bank words: 75% by uncertainty (sd of θ), 25% flat floor over the band coordinate (below) | self-test 0.50, none 0.50 (fixed) |
  | validation | words that have a gloss, by a four-part mixture (`docs/validation_plan.md`): retests of words answered on the old three buttons, words read, focus rank bands and the smooth target over log rank (below) | self-test 1.0 |

  Multiple choice was asked in early quizzes and is no longer asked or used.

- **The general draw** (`quiz_design.uncertainty_floor_weights`). Pool: every real word of the
  quiz bank, answered before or not, with no minimum gap (a word may come back at once; its
  later answers are the corpus for the time model, §3). In each slot a made-up word comes with
  probability 6%; otherwise a real word w is drawn with weight
  0.75 · U_w / ΣU + 0.25 · F_w / ΣF over the words not yet drawn in this session (sequential
  draws without replacement, renormalised; the recorded probability is the 0.94 slot chance times
  that weight, exactly). U_w = √Var[θ_w] from the model's readout, the standard deviation, not
  the variance: to estimate a total, sampling in proportion to the standard deviation
  (Neyman allocation) is optimal. Every word is treated alike, including words whose meaning was
  shown (`meaning_shown_before` is recorded, not used). F_w is the floor: the smooth rank target
  below with a flat g ≡ 1, so every rank range keeps probability. Follow-ups: none 0.50, self-test
  0.50.
- **Learn-later star** (both quiz types, `offers_learn_later`): a star beside the flag on every
  screen of an item toggles a `learn_later` line and never blocks the flow; the end-of-session
  summary lists starred words in their own collapsible section.
- **The smooth target draw** (`quiz_design.smooth_rank_weights`: the validation quiz, and the
  general quiz's floor with a flat target). Equal-per-band
  draws have steps at the band edges; this one follows a smooth target. With
  x = ln(max(rank, 100)), a monotone PCHIP band coordinate t(x) runs 0..5 through the knots 100,
  1k, 5k, 20k, 50k, 100k; the target density along t is g(t) = 0.3 + exp(−½((t − 1.9)/0.6)²), a
  floor plus a bump on the 1k–5k band (the bump height is a setting; 0 gives the flat floor). A word's weight is g(t(x)) · t′(x) / f(x), where f is the
  pool's own Gaussian kernel density along ln(rank) (bandwidth 0.25), so crowded rank ranges are
  not over-drawn. Words are drawn one at a time without replacement with probabilities
  proportional to these weights; every setting is recorded in `selection.parameters`. On the real
  glossed pool, the expected words per 50 in bands 1–1k / 1k–5k / 5k–20k / 20k–50k / 50k–100k
  are about 7.6 / 16.6 / 14.5 / 5.9 / 5.4.
- **Screens and paths** (one component each): `answer` (the four buttons), `reveal` (the
  meaning and the second tap: Unknown one answer wide under Unknown, Known three wide under
  Familiar, Guess and Known). Under the meaning the card has two sections, closed and never shown
  on the first screen: "Definitions" (every KRDict entry and sense of the word, with word class,
  English equivalents and definition) and "Examples" (KRDict's short Korean phrases by sense,
  at most six each), from `GET /dictionary?lemma=` (`app/dictionary.py`). A card whose
  meaning is the one the book uses (README, "Study blocks") has the word's dictionary
  meaning as the first line of "Definitions".
  none: answer.
  self-test: answer, reveal. A made-up word: the answer only, on any path.
- **Back and flag on the phone.** "Back" on the first screen of an item opens the previous item
  for fixing a misclick: its first tap can be changed to any of the four and, if it had a
  reveal, its second tap to either of the two (each
  change is a `correction` line, sent after the original answer even from the unsent queue);
  one level back. The flag button sits on every screen of an item and toggles a `flag` line, with
  an optional one-line note; the end-of-session review list marks flagged words. Flags and
  corrections never block the flow.
- **Quiz item format:** the bare word (KRDict's phrases are in the card's Examples section, closed).
  The path is decided before the answer, whatever is answered (so no answer costs more effort),
  and saved with the answer.
  Multiple choice (right meaning + 4 wrong options) was asked in early quizzes and is no longer
  asked or used. Every
  quiz item records how it was chosen (`selection`: design, parameters, per-draw probability) and
  its `purpose` (general or validation; both are fitted).
- **Made-up words** (6% of quiz items; 17% until 2026-12-03): one jamo or syllable changed from a real word;
  rejected if in any word list, analysable as real words, or one jamo from another common word.

## 5. Rewriter

### Word categories (from the learner model, per section)

Before a section is written, code puts every dictionary word of it into a group
(`rewrite/plan.py`; thresholds in `PlanSettings`):

| Group | Meaning | Treatment |
|---|---|---|
| free | very likely known (tap chance below 0.30 at first meeting) | never mentioned to the rewriter |
| kept | introduced by an earlier section's plan and still recurring enough | stays in the text |
| book | a hard word the whole book uses very often | stays wherever the source uses it |
| introduced | new in this section and worth meeting | stays in the text |
| replace | everything else | the rewriter is told the reader does not know it |

Names and invented terms are no words of the plan: they stay as written, with a short
explanation on tap.

### What the rewriter is told

It retells the section in natural Korean as a storyteller would, not editing the source
(`prompts.PLAN_REWRITER_SYSTEM`). It is given the reader's level (the share of known words per
frequency band, example words and the list of words the learner model expects them to know,
`rewrite/level.py`), the words to keep (kept, introduced and book words; not to be explained or
glossed) and the source's other words the reader probably does not know. It tells the story
without the latter, but for a few that nothing else says (a concrete noun whose identity carries
the image, a mimetic word, a word a line of dialogue turns on), each listed in its reply with the
reason. It never puts a description in place of a word and never adds English.

### Budgets (agreed 2026-12-10, lowered 2026-12-11)

Expected taps (1 − P(no tap) from the learner model, summed over content words, each at its
appearance in the section) are measured at three levels (`rewrite/difficulty.py`):

| Level | Rule (agreed 2026-12-11, after the first two rewritten sections) | Why |
|---|---|---|
| Section | 2.5–4.5 expected taps per 100 eojeol (a band, not a cap), centred on 3.5 | There are ≈ 0.95 content words per eojeol, and about half of English running words are function words, so 3.5 per 100 eojeol ≈ 98% coverage of running words; fiction coverage studies give 95% as the minimum and 98% as optimal (Hu & Nation 2000; Laufer & Ravenhorst-Kalovski 2010), and comprehension rises roughly linearly with coverage (Schmitt, Jiang & Grabe 2011). The owner read *The Hand in the Darkness* at ≈ 17 per 100 (≈ 91%) and found it a little too hard; the first rewritten Dallergut sections read at 4.6 per 100 ("a touch too hard", moments of flow) and 7.3 ("too hard but passable"). The first band, 3–6 centred on 5, was lowered for that. Below the band the rewrite is easier than it needs to be. |
| Paragraph | at most 3.5 in any 50 consecutive eojeol | about 96% locally; windows of fixed size because paragraphs here are short (median 10–16 eojeol) |
| Clause | at most 1.2 in any 8 consecutive eojeol | no clusters of unknown words |
| English glosses | none: any inline English gloss is a problem to repair (dropped 2026-12-13) | the first reading of a section with glosses: the eye jumps ahead to the English, the easiest part to read, and several glossed "one-off" words came back later in the text; 4 of the 10 glossed words were tapped anyway. A tap does the same job and is evidence |

These are the **target**. The rewriter is told it, and the passes work, at 85% of it
(`Budget.for_rewriter`), because later passes tend to make the text harder. An `ease` pass is sent
hard words when the section's rate is over the top of the target band, and the less-known words of
each stretch over the accepted 50-eojeol cap (both at 85%). There is also a looser **acceptance**
band that the rewriter is not told: 2–5.5 per 100, at most 4.5 in any 50 eojeol, at most 3.0 in
any 8 (a few hard words in a row are fine for the reader; on existing texts nothing failed 3.0
in 8 eojeol that did not already fail the 50-eojeol cap). Early on there is little evidence for
the exact numbers, so small misses are not worth paying to repair; the bands tighten once the
owner's taps on rewrites show where they should be.

A section is published whatever its difficulty. Its record says where the difficulty lies, one
of four **levels** judged on the full budget: *far above level* (over 7.0 per 100, or any 50
eojeol over 9.0 expected taps); else *above level* (over 5.5 per 100, or any window over an
acceptance cap); else *below level* (under 2.0 per 100); else *at level*. Inline glosses are not
part of the level. Each attempt records its level, and the section record and `rewrite.json` carry
the final text's level and its `lost_facts` (story and character facts still lost at the end).
Windows slide across paragraph breaks. Unedited
Dallergut sections score about 17–24 expected taps per 100 eojeol.

Scoring: a cued occurrence (a `{…}` mark in a retelling) counts at half its tap chance (a
provisional guess, to be fitted from taps on cued words). The present prompts do not ask for cues;
the mark is still parsed (`rewrite/marks.py`). The length ratio (rewrite against source) is
logged; it is not a rule and is not shown to the rewriter. Rewrites made
before 2026-12-13 keep their English glosses: the reader shows them inline or small and grey (a
reader setting) and never makes the English tappable; the glossed word stays tappable but is no
reading evidence, tapped or not.

### Unit and context

Rewrite unit = a **section** of 500–1,000 eojeol, target 750 (≈ 20–40 minutes at the owner's
measured 24 eojeol/min on unedited text; faster on rewrites; set on 2026-12-12 after 300–700
proved stricter than needed: logical stopping points matter more than length). The author's
scene breaks (separator-only lines such as `☆ ☆ ☆`) end a section (a stretch under 150 eojeol
between them joins its neighbour), and a scene shorter than 500 stays whole. Inside a scene, the
segmenter (by default Sonnet 5.5) rates every paragraph break of a chapter from
0 (mid-flow) to 3 (scene change) once (`rewrite/breaks.py`, `leveler rewrite breaks`, ≈ $0.07 a
chapter, stored with the book), and a dynamic program picks all the scene's cuts at once to
maximise Σ cut strengths − 2 · Σ ((section eojeol − 750) / 750)² within the bounds
(`rewrite/sections.py`); the penalty makes a scene split into roughly even pieces, and the low
weight lets a stronger break win over evenness. `--section-sizes` sets smaller sections for a
book's first sections while its difficulty is unknown. Sections already rewritten are kept as
they are and only the rest of the chapter is planned. The first two sections, split evenly at 800, ended at breaks both
models rated 0–1, and read as ending at random. Each section becomes one chapter of the
rewritten book (`books/<slug>-rewrite/`). A word's repeat count is its distinct word's uses within one
section's length (750 eojeol, `SECTION_LENGTH_EOJEOL`) of text before it, read or not, section
and chapter breaks ignored: a section is scored after that much of the sections before it,
written or planned (`learner/repeat_curve.py`, docs/learner_model_design.md section 9). The
plan, the plan's check, each attempt and its level, and the reader's forecast and logged
baselines all use it. Context given with it: the previous section's
final rewrite, the first two paragraphs of the next section's source, the book's names and
invented terms first listed up to this chapter (from the glossary), the whole chapter's source,
and the section's vocabulary plan (`rewrite/plan.py`: the words to keep and the source's other
words the reader probably does not know). The words to introduce or go on keeping are those whose appearances ahead,
each discounted by exp(-distance / 3,000 eojeol), add up to at least 3 (a word is introduced
only above that, and stays kept only while it holds), and the book words: hard words the whole
book uses at least 10 times per 10,000 eojeol (mostly the vocabulary of its world), which stay
wherever the source uses them. Only introductions are held to the budget: kept words and book
words stay whatever it is, and their expected taps are taken off it first.

- **Causal context by default:** nothing from later in the book except the short look-ahead
  (and the names of the rest of the current chapter).
- **A fresh conversation per call**, built for prompt caching from the most to the least shared
  part: the system prompt and the book with its names (identical for every section of a
  chapter; cached for an hour, since a section takes several minutes), then the section block
  (context, source, vocabulary plan; cached for five minutes, its calls start a minute or two
  apart), then the attempt's request (uncached). The draft and the later passes use one reply schema,
  because a structured-output schema is part of the cached prefix: in run-01 and run-02 the draft
  was plain text and the repairs JSON, so the first repair never read the draft's cache entry.

### The loop, per section (`rewrite/loop.py`)

In normal use the steps are not run by hand: the server prepares a wanted book piece by piece
(term list, paragraph-break ratings, questions, retelling, ambiguity answers, per-word record;
`src/leveler/preparation/`, `docs/preparation.md`). A book read as written goes through the same
pipeline with its source paragraphs as the text.

Steps 1 and 2 read nothing of each other, so they are made at the same time (`prepare_section`):
fact writer, then the checker on the source, then the audit; beside them quiz writer, then the
option repair, then the closed-book and open-book answers (also at the same time). Every call is
its own one-request batch, so a section waits for the longer chain, not the sum.

The preparation reads only the source section and the book's names, so in the reading run the
questions of the sections ahead are made by work of their own, one section deeper than the
retelling (docs/preparation.md), and stored as `<run>/prepared/<section id>.json`
(`rewrite/prepared.py`: the parts, what they cost, and a fingerprint of the roles' settings, the
digests of their prompts and schemas and the book's names). The writer of the next section starts
at its draft when the file's fingerprint is current; its cost counts for that section (its record
and its cost limit) as if the section had made it. The sections ahead are planned around the
finished ones, as their writer will plan them, so the section ids match; a chapter is cut once
its breaks are rated. A failed preparation is noted with its kind and tried again by its rule.

1. **Fact checks** (fact writer, sees the source): yes/no questions (about half answered "no")
   and A–D questions, written in Korean with one fact each, about one per 40 eojeol while the
   loop is being checked, each with the source paragraphs it rests on and an importance: `story`
   (an event, cause, decision, stake or rule of the world), `character` (who someone is, wants,
   feels, how two people stand) or `detail` (an appearance, colour, exact number or wording the
   story reads the same without). The checker answers them from the *source*; a question it gets
   wrong there is dropped. An audit call (fact auditor, sees the source and each question with
   its marked answer) then gives every surviving question a verdict: `ok`, `wrong_answer`,
   `false_premise`, `ambiguous` or `not_answerable`; only `ok` facts (and any the audit gave no
   verdict, `not_judged`) are checked against the retelling, and the section record keeps every
   audited fact with its verdict. Only story and character facts gate: a detail is still answered on
   every attempt and recorded (`failed_details`), but it is not a lost fact, is not asked again,
   is never sent to `fix`, is not counted by the referee and does not change a section's level.
2. **Held-out quiz** (quiz writer, sees the source): twenty A–E questions in English on causes,
   motives, sequence and reveals, and the names as it spelled them. A question whose correct
   option stands out by length (strictly the longest, at least 1.25 times and at least 8
   characters longer than the longest wrong option; `rewrite/option_lengths.py`) goes back to
   the quiz writer once, with the source, to have its five options evened out; a repair that
   is malformed or changes the answer letter is not used, and the record keeps the quiz as
   first written (`quiz_written_before_option_repair`) and the counts before and after. Kept only if a model guesses
   it wrong without the text (closed book) and answers it right with the source (open book); the
   first eight kept are the quiz. In the closed-book test only, every name and invented term
   (the chapter's names list and the writer's spellings) is replaced by an invented placeholder,
   the same one throughout, and the model is told the story is unpublished: in run-01 and run-02
   Haiku got 13 and 16 of 20 right without the text against 4 by chance, most likely from memory
   of the published novel (`rewrite/masking.py`). The section record counts the questions each
   filter dropped. `leveler rewrite quiz-filter RUN_DIR` reruns only the closed-book filter on a
   run's questions, without and with masking. The rewriter never sees it. The reader asks it when the owner turns past the section's
   last page (one question at a time, A–E or "I don't know", right or wrong shown after each,
   a misclick can be changed, "Later" postpones it); answers are graded on the server and
   logged in `reader/section_quizzes.jsonl` in the private repo.
3. **Retelling** (`rewrite/retelling.py`, `rewrite/planned.py`): a sequence of passes over the
   section, by default `draft`, up to ten `ease`, `fix`, `natural`, up to two `ease`, `fix`,
   `natural`, `fix` (`retelling.DEFAULT_PASSES`, `--passes` to change). `draft` retells the whole section from
   the vocabulary plan. `ease` has one job, the difficulty: it is sent only the words to tell
   without (the hard words outside the keep list when the section is over the top of the target
   band, and the less-known words of every stretch over the accepted 50-eojeol cap), and is
   skipped when there are none;
   an `ease` whose text came out harder does not stand, and the next starts from the text before it. `fix` has one job, what is wrong: the facts a
   reader got wrong twice (the checker is asked the failed ones again), the keep words that
   went missing and the paragraphs that are speech in the source and lost their quotation marks
   (the source paragraph has a double quotation mark and the retelling's has none, or leaves a
   different number of speeches open; code only reports them, the rewriter puts them back).
   Sections written before that check lost some marks: `leveler rewrite mend-quotes BOOK`
   (`--list` only prints them) asks the rewriter, one call per section, for the lost paragraphs
   with the marks put back (`rewrite/mend.py`). Code only checks the reply as a whole (the same
   paragraph numbers, and the same text once double quotation marks are removed from both) and
   takes it whole or rejects it whole; it never puts a mark back itself. Only sections from two after
   the greatest chapter the reader has been shown may change (the reader fetches the next one
   ahead). Each mended section gets a new line in
   `sections.jsonl` (a `mend` attempt and a `mended` entry), the book is republished and the
   mended sections' per-word records are written again (the record of the replaced text is kept
   under `words/replaced/`, for the pages shown from it).
   `natural` writes every paragraph again as Korean
   prose (the editor's role, without the source or the reader's level) and takes a new
   paragraph only when it costs the reader no more than a small margin of expected taps; a
   paragraph that lost a fact is put back. A book read as written has the one pass `as_written`,
   with no rewriter call. `--passes` and the instruction switches of `--brief`
   (`prompts.BRIEF_PARTS`) change the recipe for experiments. Every
   attempt is checked by code and its fact checks answered from it alone (the checker's call
   starts when the attempt is made and is waited for only where a `fix` or `natural` pass, or the
   record, first reads it, so an `ease` is written while the previous check is out; the section's
   cost limit is read before each pass and may lag by checks still out); the passes aim at
   85% of every band and cap (`Budget.rewriter_aim`), and the section's level uses the
   full budget.
   A model answers the quiz from the final text; the owner answers it after reading.

Everything is logged per run in `rewrites/<book>/<run>/` in the private repo: every call with
its full messages, reply, usage and cost, and one record per section.

Open experiments: one large draft plus local repairs (current) against uniform small sections
rewritten whole.

Style rules for the rewriter: natural modern Korean, as a Korean author would write for this
reader, not a translation (no 번역투). One paragraph for each paragraph of the source, in the same
order; inside a paragraph sentences may be split, joined and reordered, with grammar no harder
than the source's. No explaining what the reader can infer and no teacher's voice. Keep the plot,
the characters with their speech levels, the names and invented terms, point of view and tense.

### How the prompts are written

A hybrid of open guidance and specific rules, each where it works best:

- **Purpose and reader, in open terms.** Describe the reader (strong grammar, weak vocabulary,
  reads for enjoyment) and what is being traded off (each unknown word costs effort; a lost plot
  fact costs more). A model that knows the goal generalises better than one following a table;
  give the reason behind each rule rather than adding more rules.
- **Give the rewriter room to write.** It is given the context, the source and the vocabulary
  plan, with no brief of trouble spots or essential details; the system prompt says what must
  survive (the plot in the source's order, the characters and their voices, the names, the point of
  view) and leaves it to choose how to tell it in coherent prose.
- **Named failure modes**, with a negative example (vague circumlocution such as "a deflated
  sound" for 한숨). Without it the model drifts to its default habit of simplifying by vagueness.
- **Check the required constraints.** Code enforces budget and structural checks. Semantic
  fidelity and reveal timing get a separate check. Log failures and use them to guide repairs.
- **Prompt style is measured, not argued** (§7). Prompts live in `rewrite/prompts.py`, are
  versioned, and their hash is logged with every call.
- **Thinking: steer the goal, not the steps.** Prompts give the goal, the reader, the trade-offs
  and what the output will be checked against; they don't script the model's reasoning (with
  current reasoning models step-by-step scripts tend to hurt). Depth is set by the effort level.
- **Naturalness in V0 is logged, not gating:** a model's judgement of Korean naturalness is not yet
  validated against a native speaker (V1); the owner's reading is the trusted check.

### Roles, providers and models

Each role's provider, model, effort, thinking and output limit are settings. The defaults are in
the code (`rewrite/roles.py`; `breaks.py` for the segmenter, `meanings.py` for the glosser);
every default is Anthropic's Haiku 5.5 except the segmenter's Sonnet 5.5.

| Role | Sees | Never sees | Default effort |
|---|---|---|---|
| Fact writer | source section | — | medium, thinking |
| Fact auditor | source section, the fact checks with their marked answers | — | high, thinking |
| Quiz writer | source section | fact checks | high, thinking |
| Quiz filters | quiz, names masked (closed book); quiz and source (open book) | — | none |
| Rewriter | context, source, vocabulary plan; at `ease` and `fix` its rewrite and the check results (lost facts included) | quiz | high, thinking |
| Editor (`natural`) | the retelling, the names, the words to keep | source, quiz, fact checks, reader's level | high, thinking |
| Code checks | rewrite, learner model | — | no model |
| Checker | rewrite (or source, to vet the fact checks) and the fact checks | quiz | none |
| Final answerer | final rewrite and quiz | source, fact checks | none |
| Segmenter (once per chapter) | the source chapter | — | none (Sonnet 5.5) |
| Glosser (per-word record) | the section's text and numbered units | — | none |
| Term list, recall check, ambiguity | the book's text (`docs/glossary.md`) | — | xhigh, high, high; thinking |

Not built in V0: a brief writer (the vocabulary plan and the names list stand in), a
reverse check (facts extracted from the rewrite, compared with the source). Roles are changed per
command with `--role ROLE.SETTING=VALUE`, e.g. `--role rewriter.model=...`.

- **Provider layer: our own thin adapters**, not LiteLLM or a framework: native Anthropic (exact
  cache placement, effort) and one OpenAI-compatible adapter used first for **OpenRouter** (closed
  and open-weight models with one key), and also usable for OpenAI, Gemini's compatible endpoint
  and local servers (Ollama, vLLM, llama.cpp). Once a model wins, write and tune a dedicated
  adapter for it.
- **Per-role routing** (provider, model, effort, thinking, output limit) is set by the role
  settings above; effort goes to each provider in its own form. Structured output (facts,
  questions, verdicts as JSON) goes through the adapter.
  Every call logs settings, prompt hash, tokens, cache reads/writes, cost and whether a Message
  Batches call served it (half price). The preparation (docs/preparation.md: one detached process per piece
  of work, started by the checks of the server and of the work before) uses batches for calls
  the reader is not waiting for and calls directly otherwise. The call log is also the
  memory of what was paid for: work started again after a crash reuses every reply already given
  to the same request and collects the batches left waiting; a failed request is tried again by
  the rule of its kind, inside the piece's ceiling (README, "Preparation and batch calls").
- **Stored annotations carry their source.** A per-word record names its text version, model and
  prompt version. Reuse stable prompt prefixes when supported. Use inexpensive models for
  annotations and checks, and compare higher-cost rewriting only where it improves the accepted
  result.
- **Credentials** are injected locally with the existing `with-secrets` helper, requesting only
  the providers in use. Provider access and spending must be authorized before calls are made.
- **Start testing with models whose reasoning is visible** (several open-weight models return it;
  the newest Claude models hide raw thinking), so prompt problems can be debugged; usually cheaper
  too. Writing literary Korean is not what most models are tuned for, so candidates include
  Korean-focused open models (EXAONE, HyperCLOVA X SEED, Kanana, Qwen) as well as Gemini, GPT and
  Claude; compared on the same beats, blind (§7). Earlier evidence: in the pilot, Sonnet-class
  matched Opus with feedback and Haiku fell short.

## 6. Reader and after-chapter

### The reader and the reading log

The reader is shipped. It offers the books prepared for it (`books/<book>-rewrite/`, retold or
as written), one section a chapter; a section is offered once it and every section before it have their per-word record. The dev
view (`/dev/reader`) is the same reader with a log of its own that the learner never reads.

- Each book has its own bookmark and marks. Intake is in §4 and `docs/intake.md`. Names and
  invented terms (from the term list), particles and grammar endings are outside the content-word
  counts.
- Open the reader directly at the last reading position. Text reflows into discrete screen-sized
  pages. Swipe horizontally (or use the arrow keys) to turn pages and cross chapter boundaries.
  The menu holds the book, the table of contents, font, text size, line spacing, left or justified
  alignment, how old English glosses show, and Sync. Layout changes can change page numbers.
  Identify word occurrences independently of pagination. Prefetch adjacent chapters. Reopening a
  book restores its bookmark and marks.
- Pressing and holding a word, then dragging, flags a passage as odd or wrong, with an optional
  note (`reader/passage_flags.jsonl`).
- Every unit except punctuation, numbers and symbols is its own tappable button, with a **kind**:
  `content` (words), `grammar` (particles, endings, affixes, copula, auxiliary and grammatical
  bound nouns), `title` (an address term right after a name: 양 군 씨 님 선생 선생님 형 언니 오빠 누나
  양반, closed list in `text/tags.py`) and `name` (a name or placeholder such as A, X, ㄱ). The
  kinds come from the text's per-word record when it has one (a recorded word or unknown word
  is `content`, a name or invented word `name`, grammar `grammar` or `title`), else from the
  code's analysis. The
  server computes each popup: a content word has its dictionary meanings; a particle or
  ending shows the KRDict definition (its English equivalent is only a romanisation), with the
  label "particle", "ending" or "grammar point"; a title shows its KRDict gloss; a name or an
  invented word shows its gloss and its description (the per-word record's, or the term list's
  as of that passage in a text without a record), and "name" when it has neither; the popup's
  `gloss` event says so (`description_shown`). Where the per-word record has the meaning in this
  passage (or a grammar piece's job), the popup shows that, with the dictionary's meanings folded
  under it. A single tap marks the occurrence as **not understood** and opens that popup, whatever
  its kind. **Undo** clears the mark after a misclick; **Just checking** (✓) turns it into a
  check (the reader thought they knew it). Only `content` occurrences are vocabulary evidence and have a
  baseline prediction; taps on the other kinds stay in the raw log. Advancing completes
  the page (what counts as read: §3). Word highlights should remain
  clear and avoid overlap. Keep statistics and glossary maintenance outside the reading flow.
- Log page spans and timestamps for page views, advances, taps, gloss panels, undo and visibility
  changes in the private reader event log (`reader/events.jsonl`). A page view (`shown`) is self-describing: besides the
  context, window, `spans`, `surfaces`, `lemmas` and `baseline` of each occurrence it records
  `kinds` (`{word_id: kind}`, same keys as `spans`; baseline is null for every kind but content)
  and `tappable_kinds` (the kinds that were tappable on that page). Evidence re-resolves the
  stored text and counts an occurrence only if it is a content word in the current analysis; one
  that now aligns to a grammar, title or name unit yields no vocabulary evidence (the audit
  counts it as excluded, with the kind). Taps on trailing grammar logged on the preceding word
  before every unit was tappable are marked `attachment_tap`, which evidence counts as neither a
  tap nor a no-tap of that word.
  `leveler learner reading-summary` reports taps, tap rate and undo rate (a mis-tap proxy) per
  kind, titles as their own row, and every interruption per chapter (each tap event, as counted
  taps, checks, undone taps, grammar or attachment taps, name taps and repeat taps on an
  already-opened occurrence, also per 100 eojeol). A word shown with an inline English gloss
  (rewritten books) is no evidence, tapped or not; it still counts as an appearance. A gloss with a meaning is an exposure even after undo.
  Keep old ratings in the log and the pre-reading quiz-based baseline with each viewed span.
  Compare predictions with reading outcomes after the session. Exclude breaks when
  deriving timing estimates, using visibility changes and a cap on idle gaps. Treat elapsed time
  as approximate and report gloss time separately when available.
- Keep the layout and interaction stable while collecting a baseline. Exclude empty pages and
  foreground breaks from time estimates. Use first-reading observations for model validation;
  repeated reads and past glosses can change what the learner knows.

### Between sections

At the end of a published section (retold or as written) the reader asks "How was it?" (ease and enjoyment), then the
held-out comprehension quiz (multiple choice, in English). The next section is fetched while this
one is read; how far ahead a book is prepared is in `docs/preparation.md`.

Not built: a scheduled quiz that the page turn opens before a chapter, and a "Words for this
chapter" page.

## 7. Evaluation

- **Reading model and text audit.** Collect reading observations on easier stories, then compare
  the quiz score, simple calibration and richer candidates on held-out stories (§3). Audit
  obvious span and gloss failures separately. Preserve historical labels and report results
  with and without flagged occurrences. A later book tests transfer.
- **Rewrite reading pilot.** Rewrite a short scene from the target book. Compare with a similar
  first-read passage and account for baseline difficulty. Record lookups, uninterrupted reading
  time, brief flow feedback, and held-out questions about critical details. New passages avoid
  rereading effects and can differ in difficulty. Use baseline estimates to interpret the
  comparison. Choose reading targets after the pilot.
- **Patch vs regenerate** on a small set of beats. Measures include pass rate (no hard issues),
  held-out question accuracy, pairwise naturalness (judge model plus the owner on a sample), tokens
  and rounds. Decision: higher pass rate and accuracy first, then naturalness, then cost. Expect a
  rough signal only.
- **Prompt style** on the same beats. Compare passage-level briefs with more prescriptive
  prompts under equivalent checks. Score naturalness blind where possible. Compare cost per
  accepted chapter as well as pass rate, comprehension and difficulty. Vary one decision at a time.
- **Ongoing per chapter**, record actual versus predicted lookups, comprehension, and flow.
  Check retention on a small sample of introduced words in different sentences without the original
  cue after a delay.

## 8. Decisions log (with reasons)

- Prompting alone misses vocabulary targets; scorer feedback is essential (pilot-01).
- Word-level substitution gave vague paraphrases in the pilot. Rewrite in beats and let the model
  choose how to cue, gloss, replace or restructure, then check the whole passage. (Superseded: the
  unit is the section, and no cues or English glosses are asked for.)
- Generate prompts from source analysis and learner data. Give the model a short passage brief
  with the reading goal, voice and reveal order and keep the detailed fidelity checklist for
  repair. (Superseded: the rewriter gets the context, source and vocabulary plan, not a brief.)
- Keep one binary reading measurement and preserve richer, versioned quiz evidence. Recognition
  after a reveal and a meaning that suddenly makes sense are useful for different purposes.
  (Superseded: a reading outcome is three-way: tap, check, no tap.)
- Use contextual LLM annotations where Kiwi and the dictionary need help. Store them separately
  from the source and accept them automatically under a bounded budget.
- Prose first, structure second: writing alignment metadata before the text commits to structure
  too early, and quoted dialogue inside JSON is error-prone.
- Phrase-context quiz items did not raise estimated knowledge (no significant difference) and
  took ~65% longer → bare words, phrases only for homographs. (Superseded: the quiz shows the
  bare word only; KRDict's phrases are in the card's Examples section.)
- Follow-ups (self-test; early on also multiple choice) decided before answering: answer-dependent checks made
  "familiar" costly and biased answers.
- Dictionary-feature model over embeddings: large, consistent gain vs none detectable.
- Kimchi Reader data stays private until its author agrees otherwise (permission requested).
- The model targets a hidden class of the word, not the click; made-up words and meaning checks
  are what make that estimable. Three classes (unknown, learning, known) replaced the yes/no
  state after the comparison of 2026-12-03 (`docs/learner_model_design.md`, Outcome).
- Observations as an append-only JSONL log, not SQLite: a binary database committed after every
  session stores a new copy each time and can't be diffed; the log is small, readable and pushes
  as tiny changes.
- No backwards compatibility in code: replaced code is deleted; old data is converted once.
- Learner model variant: difficulty-dependent "familiar" rate for known words (held-out likelihood
  and calibration both better than a constant rate); to be re-checked on the M3 validation set.
- App skeleton moved to M3 (was last) so each later step is tried on the phone as it will be used.
- Fact list and held-out questions from separate calls: same-call questions restate the facts the
  rewriter is repaired against, so they would stop being an independent test.
- Causal rewriter context plus a one-paragraph look-ahead: future plot knowledge leaks as
  foreshadowing; future word statistics come from code instead.
- Fresh conversation per beat over a growing chapter conversation: cached shared prefix gives most
  of the consistency without growing cost, long-context decay or old repair rounds.
- Own thin provider adapters (Anthropic native + OpenAI-compatible/OpenRouter) over LiteLLM or a
  framework: caching and effort are exactly where generic layers are loosest, and we need every
  call logged in one format.

- Per distinct word, not per spelling or per sense (owner, 2026-12-25): homonyms are different
  words to learn, senses of one word are learned together, and sense-level tracking would need
  sense decisions no dictionary table and no cheap model call gives reliably. The identity is
  the dictionary's entry id, not a spelling with a number of ours, so nothing we rebuild can
  shift it.
- "Same word or not" by the language's own standard dictionary, not by the explaining language
  (owner, 2026-12-26): meanings Korean lexicographers hold to be related share one memory even
  where English has two words (중 "middle" and "during"). Chosen over a shared English equivalent,
  which split too much (있다's uses were three words) and tied the words to the language that
  explains them. Against a judge's verdicts on 120 spellings with entries in several word
  classes it is right on 108, the shared equivalent on 95; its misses are mostly pairs the judge
  called related but worth learning apart. Another language brings its own dictionary and table.
- One frozen record per read text over analysing again at every use: the page, the evidence and
  the cards cannot disagree when all three read one stored answer, and an analysis or prompt
  change cannot silently re-book what was read. The price is a development command to re-make a
  record on purpose.
- The record's checking rides in the words call the section already paid for, not in a call of
  its own: the model reads the same passage once; the extra is the lettered candidates in the
  prompt and three optional fields in the reply.
- Known ties to the languages, recorded so they are not deepened: the prompt's examples are per
  explaining language (`MEANING_EXAMPLES`); the grammar call's prompt still names its language.
- A distinct word's frequency rank is its spelling's (the lists count spellings). The rarer word
  of a spelling is therefore forecast as easier than it is until evidence about it arrives: a
  known systematic bias, left as it is until a per-word frequency exists.

## 9. Open questions

- Patch vs regenerate; prompt style (§7).
- How often an introduced word should come back, and the "words for this chapter" format: start
  simple, measure.
- Which reading model is best on held-out stories and what difficulty targets make reading
  enjoyable. How well post-reveal recognition and transparent word parts predict later retention.
- How annotation uncertainty should trigger model calls and what spending limits give the best
  result. Compare annotation, rewrite and check models and measure real cost per accepted chapter.
- Should the fidelity check see the source? (Start without; measure what the reverse check finds.)
- How many questions to write per beat, and which K to keep.
- When to break for quizzes, beyond "before each chapter" (§4).
- Made-up words: build them from words across the whole quiz rank range (now 300–30k) and
  match each to its slot's band? Decide with validation data, together with their share.
- Lexicon: fold noun + suffix rows (사람들, 교수님) into the base word's frequency? They are
  already excluded from quizzes and the total; only the base word's rank is affected.
- Grammar items (particles, endings) as a quiz item type in context, fitted in the same model
  with a unit-type feature; bare cards stay content words only.
- Grammar points are noisier than words: a tap on a particle or ending may be a tap on its
  parts (reasoning from components) or on the whole pattern, and the learner often cannot say
  which. Grammar taps need their own noise model before they feed anything.
- Word/grammar boundary coupling: Kiwi's split of a word from its endings decides what counts as
  a word tap and what as a grammar tap, so an analysis change moves evidence between the two.
- Non-compositional grammar (patterns whose meaning is not the sum of the pieces) may need
  comprehension questions rather than taps.
- Grammar glosses could come from kimchi-grammar
  (https://github.com/Alaanor/kimchi-grammar, CC-BY 4.0; YAML grammar points without matching
  patterns; credit required) in place of or beside KRDict definitions.
- Titles should become predicted items together with grammar and senses (today a title tap is
  only logged, never modelled).

## 10. Getting started

For a person or agent starting on a fresh checkout. Read `CLAUDE.md` first: it holds the working
rules (proposals before building, code style, git workflow, privacy).

```bash
git clone git@github.com:AvesNova/hangul-leveler.git && cd hangul-leveler
git clone git@github.com:AvesNova/hangul-leveler-data.git data/external
uv sync
uv run pytest -q
```

What exists and where:
- This repo: the code, in the layout of §2. README lists the commands.
- `data/external/` (private): frequency lists, KRDict exports (`glosses/`), the observation log
  (`learner/observations.jsonl`), reading events (`reader/events.jsonl`), books (`books/`), rewrite runs
  (`rewrites/`), experiments and analysis scripts (`experiments/`, `scripts/`, `analysis/`). Its `README.md` indexes everything.
- Earlier prototype pages (vocabulary test, chapter quiz, reader) ran on claude.ai and are kept in
  the private repo for reference; the app replaces them. Served locally they render badly (no
  viewport tag) and keep answers on the phone (they saved through claude.ai storage).

The laptop and phone share a Tailscale network with MagicDNS and HTTPS certificates enabled.
The app binds to loopback. Tailscale Serve forwards its private HTTPS address to the local app.

## 11. Direction beyond V1 (owner's vision, not V0 scope)

An all-round vocabulary trainer seen through reading and flashcards: mostly reading, with
flashcards and quizzes that reinforce it and each other.

- **Every card or question asks two things:** how much is it worth *teaching* this word now, and
  how much is it worth *learning whether the learner knows it* now (the value of information:
  questions are limited, so ask where the answer would change decisions most).
- **Teaching value = P(unknown) × importance**, importance at three levels: the next chapter, the
  whole book, and life in general (a common word unknown while the estimate says it should be known
  is a general gap worth a flashcard even if the book never uses it). One scoring function with
  three weights; V0 uses only the chapter level.
- **Flashcards and knowledge checks feel like one system.** Mixing spaced-repetition cards with
  knowledge checks across the whole frequency range, plus made-up words, removes the "I should have
  known that" discouragement of a pure review deck: a miss may be a made-up word, a word nobody
  expected you to know, or the app scouting the next chapter. Same three answers (know / familiar /
  new); sometimes a meaning check follows, sometimes the answer is simply shown. Exact
  mechanics to design later.
- **Quiz breaks adapt** to chapter length and reading speed (§4).
- **Time-based study budgets.** Flashcards and reading could be budgeted in minutes per day
  (study time) instead of new cards per day, with the system choosing how much to show to fill the
  time; the logged screen timelines give the per-item time costs.
