# hangul-leveler: specification (V0)

Status: agreed design as of 2026-12-02; M1 and M2 done, M3 next. Nothing here is fixed: we build simple
versions, log, measure and revise, goals included. Decisions are recorded with their reasons so
they can be revisited; open questions are listed at the end. Personal results (test answers,
vocabulary estimates) and book texts live in the private data repository, not here.

## 1. Goal

Make books the owner wants to read readable for him, in Korean, with enjoyment, while he learns
vocabulary along the way. Secondary: a portfolio project in applied ML and LLM post-training.

**V0 is done when** the owner reads one real chapter of a book he chose, on his phone, rewritten
for him, and finishes it with good comprehension (measured by questions after the chapter).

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

1. **Learner model ready.** Existing vocabulary-test answers are imported from the private repo
   and the model is fitted. The app's general vocabulary test (same quiz component as step 3,
   different item selection) adds more answers whenever the owner wants.
2. **Book intake** (command line on the laptop): chapters and beats, a proposed names list that
   the owner corrects in a text file, and a fit report per chapter.
3. **Pre-chapter quiz** in the app on the phone: 20–40 items about chapters 1–2; model refitted.
4. **Generation** (command line in V0, not automatic): plan, then the rewrite loop for chapters 1
   and 2; results stored with full logs.
5. **"Words for this chapter"** page, then **the reader**: chapter downloaded to the phone and
   readable offline; taps and progress synced.
6. **After the chapter:** the held-out comprehension questions, then a free-text "how did that
   feel?" note; then the quiz for the next chapter.

**Deliberately simple in V0:** one learner (no accounts; access only over Tailscale), one book at a
time, generation started by hand, no automatic double buffering, no flashcards, no naturalness
judge (the owner's own reading is the naturalness check).

**Milestones and done-criteria:**

Each milestone is proposed to the owner before it is built (see `CLAUDE.md`). The app comes
early (M3) so every later step can be tried on the phone as it will be used.

| Milestone | Done when | Status |
|---|---|---|
| M1 Restructure | Package layout of §2 in place; behaviour unchanged; tests and lint green | done |
| M2 Learner model | Existing answers converted once into the observation log; dictionary-feature prior inside the latent-class model (ports `scripts/vocab_latent.py` and the features of `cv_ab.py`, private repo); reproduces `cv_ab.py`'s cross-validation results; calibration checked on held-out answers; returns the recall probability θ and the total-known estimate with a range; the one θ used by the scorer, reports and rewrite plan, old models and the old test server deleted | done |
| M3 App skeleton + quiz | FastAPI + htmx app on the phone over Tailscale (HTTPS via `tailscale serve`); the general vocabulary quiz writes to the observation log; a results page shows the estimate and range; a developer validation set (below) collected | in progress: the app skeleton (home, results page, background backup), the shared chart theme (light and dark) and the quiz machinery (quiz types as settings, follow-up paths, answers queued on the phone, summary) are built; to do: try on the phone, collect the validation set |
| M4 Book intake | Target book split into chapters and beats; names list reviewed by the owner; fit report produced and viewable in the app | |
| M5 Rewriter | Provider layer and keys (§5); chapter 1 beats generated with all checks passing or explained; patch-vs-regenerate and prompt-style experiments reported (§7); runs browsable in the app; the owner reads three sample beats and approves the style | |
| M6 Reader | Reader with tap-for-meaning, pre-chapter quiz and comprehension questions on the phone, including offline reading of a downloaded chapter | |
| **V0 done** | The owner reads chapter 1 in the app and finishes it; comprehension questions mostly right (target to set after the first try); his note says it was readable and enjoyable | |

## 2. Architecture

```
phone / laptop browser  ──►  web app (installable; downloaded chapters readable offline)
                                  │ HTTPS
                             Python server (FastAPI)  ── observation log (JSONL) · files
                                  │
         text analysis · learner model · quiz builder · rewriter · scorer   (all Python)
                                  │
             LLM providers via thin adapters (§5): APIs or a local model; keys on the server
```

- **All logic is Python, written once.** The browser never re-implements scoring or model maths;
  the server sends precomputed results (a chapter with every word's in-context gloss attached, a
  batch of quiz items).
- **The browser does only what must be instant or work offline:** rendering, tap-for-meaning
  (no network round trip), storing downloaded chapters, queueing taps and answers and syncing
  them when online.
- **Frontend:** server-rendered HTML (Jinja templates) with htmx; a small amount of plain
  JavaScript for the reader (taps, offline storage via a service worker). Standard web-app
  practice: progressive web app manifest, works at phone width, light and dark themes.
- **Deployment:** first on the owner's laptop, reached from the phone over Tailscale (a private
  network between his own devices; the laptop must be awake and running the server). Later, the
  same container image on a small cloud server if always-on is wanted.
- **Two repositories:** this public code repository, and the private
  `AvesNova/hangul-leveler-data` (frequency lists, KRDict exports, books, personal data,
  experiments), checked out at `data/external/`. Code finds the data directory through
  `leveler.paths` (`LEVELER_DATA_DIR` overrides it).

### Package layout (target)

```
src/leveler/
  text/        analyser (Kiwi → lexical units), names list, lexicon (frequency sources),
               coverage scorer and validity checks, grammar pattern matcher
  learner/     learner model (features, three-class fit, predictions), quiz item selection,
               evidence from taps and quizzes
  books/       intake (EPUB/Markdown → chapters → beats), names-list proposal, fit report
  rewrite/     plan, prompts, LLM providers, the rewrite loop (§5), checks, run logs
  app/         FastAPI routes, templates, static files (reader JavaScript, service worker)
  cli.py
```

M1 moved today's code onto this layout: `analyser.py`, `names.py`, `tags.py`, `scorer.py`,
`validity.py`, `report.py`, `lexicon/` and `grammar/` are now under `text/`; M2 replaced the old
`vocabtest/` with the learner model in `learner/` (keeping its made-up word and item-bank
generation); `rewrite/` stays (its word-swap prompts
and single-pass structure are replaced by §5; its providers, run logs and chunking are reused).
`books/` and `app/` do not exist yet.

### Data model (first cut)

- **Observations** (everything the learner did: test answers with their follow-ups, later
  taps, read-past words, comprehension answers) are an **append-only JSONL log** in the private
  repo, one event per line: the data is a log by nature, each session adds a few readable lines,
  backups are small pushes, and at one learner's scale it loads in milliseconds. Derived values
  (frequency rank, θ) are computed, not stored.
- **The follow-up record.** Every vocabulary answer carries a required `follow_up`:
  `{path, path_probability, decided_before_answer, multiple_choice, self_grade}`. `path` is
  `none`, `multiple_choice` or `self_test`, drawn before the answer, and `path_probability` is the
  probability of the path actually taken (`null` only in old converted data where it was
  unknown). `multiple_choice` is `{version, options, correct_option, chosen, correct}` or null;
  `self_grade` is `knew`, `half`, `no_idea` or null. A made-up word keeps the path it drew but has
  neither a multiple choice nor a self-grade (the validation quiz shows it a "made-up word" card;
  the general quiz just moves on).
- **The screen timeline.** Every answer carries a required `screen_times`:
  `{session_started_at, time_zone, screens: [{screen, shown_at, answered_at, duration_ms,
  choice}]}`, one entry per screen shown (including the reveal and the made-up card), in order.
  Timestamps are ISO 8601 with milliseconds and the phone's local UTC offset
  (`2026-12-03T09:14:05.123+09:00`) so the local time of day can be analysed; `duration_ms` comes
  from the phone's monotonic clock (`performance.now()`), so a clock change cannot corrupt it.
  `choice` is what was pressed (the answer button, the option picked or null for "I don't know",
  the self-grade button; null on a screen that asks nothing); `time_zone` is the phone's zone name.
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
- **General-draw selections.** A real word drawn by the general quiz has `selection.design`
  `uncertainty_sd_with_floor` and parameters `recall` (its θ; older lines call it
  `probability_known`), `recall_sd`, `meaning_shown_before`, `earlier_answer_count`,
  `hours_since_last_answer` (null if never answered), `last_answer` (null if never answered),
  `uncertainty_share` (0.75), `floor_design` and `floor` (its parameters), `made_up_share` and
  `remaining_pool`. Its `probability` is `(1 − made_up_share) ·` the word's weight in the draw
  over the words not yet drawn in that session (§4). Lines written by the earlier mixture and
  repeat designs keep their own parameters.
- **Old formats are converted once**, not read forever: a conversion script turns them into the
  current format, is committed (so it can be inspected if the data later looks odd) and then
  deleted.
- Books, chapters, beats, rewrite runs (every model call with prompt hash, output, check results,
  tokens) and questions (beat, text, answer, set: feedback or held-out) start as files; SQLite
  only if real queries over them are needed.

## 3. Learner model

Predicts, for any word, how likely the learner is to recall it: one function, used everywhere
(scorer, rewrite plan, quiz selection, total estimate, later flashcards). The full design, the
evidence behind it and the comparison that chose it are in `docs/learner_model_design.md`.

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
- **Every user action is evidence.** Given the class, each reading of an answer has its own
  probabilities, independent across readings: the first tap (know / not sure / don't know), the
  self-grade (knew / half / no idea) and each multiple-choice check version (right / wrong;
  a forced choice without "I don't know" is its own version). Made-up words are in class
  unknown by construction, which anchors what guessing looks like. All free probabilities are
  fitted by EM with weak pseudo-counts that fix the ordering of the classes.
- **Fitted on the answers the static model can use** (`occasions.fittable_observations`). The
  model assumes a word's class does not change and that occasions are independent given the
  class. Once the meaning has been shown, the learner may have learned it, so for each real word
  the fit uses its occasions up to and including its first occasion that showed the meaning
  (self-test or multiple choice): that occasion's first tap and multiple choice came before the
  reveal and its self-grade right after, so it stays whole. Later occasions of the word are left
  out of the fit, the checks and the bootstrap, but stay untouched in the log: they are the
  corpus for the future time model. The rule goes away with it (knowledge tracing on the three
  classes with an FSRS-style forgetting curve). `OccasionData.excluded_count` and the check
  report say how many answers it leaves out. `MODEL_VERSION` 5.
- **Fitted on all (usable) vocabulary answers,** general and validation alike: which word a quiz asked
  depended only on its features and on the model, not on the outcome, so the selection can be
  ignored in the likelihood, and most self-grades come from the validation quiz. Validation
  answers are therefore evaluated by word-level cross-validation like the rest (below), not by
  being held out of the fit.
- **θ_w, the recall probability.** θ_w = P(self-grade "knew" on a random occasion) =
  Σ_class P(class) · P(knew | class). For an answered word P(class) is the posterior given its
  answers; for any other word it comes from its features alone. θ_w replaces what used to be
  P(known) everywhere: scorer coverage, explain, rewrite plan, the results page and the general
  quiz's draw. The model also gives Var[θ_w] across the class posterior (the general draw uses
  its square root) and
  P(first tap = know).
- **Total.** The headline is Σθ_w over the KRDict nouns, verbs, adjectives and adverbs among the
  100,000 most frequent lemmas, with a 90% range from refitting to bootstrap samples of the
  words. `level_size` is the frequency rank where θ, averaged over words of similar rank,
  first drops below 0.5.
- **Checks** (`leveler learner check --report PATH`, report kept outside the repository):
  1. *Held-out words:* 5-fold cross-validation over words (a word's answers stay together; made-up
     words are split over folds too), the L2 strength re-chosen inside each training fold; the
     log-likelihood per answer on held-out words, per channel (first tap, self-grade, multiple
     choice), for all answers and for the validation answers among them.
  2. *Later-answer test:* fit on each word's first answer only, then predict the first tap of
     its later (unrevealed) answers from the first one; transition table and chi-square.
  3. *Calibration:* out-of-fold predicted against observed first tap "know", self-grade "knew"
     and forced-choice right, in bins of the predicted probability.
  The results page shows the out-of-fold calibration for first tap "know" and self-grade "knew".
- **Fitting and use:** the fitted model is cached and refitted automatically when the observation
  log, facts or lexicon change; every command asks the same `LearnerModel`.
- **Meaning of "known" and its limits.** Recall in isolation can differ from understanding in a
  sentence; reader taps will measure that gap. Taps and read-past words are weak evidence with
  their own error rates (mis-taps and "just checking" taps exist).
- **Words without a KRDict entry** get an explicit "no dictionary entry" category whose weight is
  learned. They are 60% of the top 100,000 lemmas (8% of the top 1,000, 84% beyond rank 50,000);
  the general quiz includes some no-entry words so their weight is learned from more than a
  handful of answers; the share in the target book is measured at intake (M4).
- **Choosing between model versions:** held-out log-likelihood of answers first, then
  calibration (0.9 must mean about 90%, or the rewriter's known-share targets mean nothing),
  then stability of the total estimate, then simplicity.

## 4. Book intake and quizzes

- **Intake:** EPUB or Markdown → chapters (level-1 headings) → beats (§5) → lexical units per beat.
  Proposes a names list (characters, places, invented terms) for the learner to correct; listed
  names are matched whole and excluded from vocabulary counts.
- **Fit report per chapter:** expected known share as written; number of distinct likely-unknown
  words; how many recur enough to be teach words; whether the teach budget is realistic.
- **One quiz component, three word pools.** The learner eventually just sees "quizzes"; in
  development the three levels stay explicit:

  | Level | Word pool | Chosen for |
  |---|---|---|
  | General | the whole frequency list, plus made-up words | the overall estimate: spread across frequency bands, so very common and very rare words keep being tested, not only uncertain ones |
  | Pre-book | words in the book, weighted by occurrences in the whole book | the words this book needs most |
  | Pre-chapter | words in the next 1–2 chapters, plus a few look-back items (recently glossed or read-past words) | the next chapters, and measuring learning |

  Pre-chapter value = occurrences ahead × uncertainty (p(1 − p), widened when there is little
  direct evidence). Short: 20–40 items. **V0 builds the pre-chapter quiz** (and keeps the existing
  general test); pre-book comes later.
- **Developer validation set (M3):** the `validation` quiz type: words drawn at random within
  frequency bands (not by uncertainty, which would skew the set towards hard cases), every word
  followed by a follow-up. Its answers are marked and kept out of all model choices until those
  choices are tested on them: calibration of θ, the "not sure" assumption (§3), the check
  formula, and what the self-grade says. The `general` quiz keeps choosing the most informative
  words.
- **Quiz timing:** in V0, before each chapter. Chapters range from two pages to dozens, so later
  quiz breaks should not be tied to chapters: each break interrupts reading, but each stretch
  without one is rewritten on older information about the learner, and reading speed matters
  (struggling → quiz sooner; breezing through → less often). V0 logs reading time per beat so the
  rule can be designed from data.
- **Quiz types are settings** (`learner/quiz_types.py`, one `QuizType` per purpose): how words
  are drawn (a design from `quiz_design.py` with parameters), the follow-up paths with their
  probabilities (which may depend on the word's θ), whether the multiple choice offers
  "I don't know", whether a self-grade follows a multiple choice (neither quiz does now), whether a made-up word gets
  the "made-up word" card (`show_made_up_card`: validation only), whether the flag button is
  offered (`offers_flag`: validation only), whether the learn-later star is offered
  (`offers_learn_later`: both), whether answered words stay in the pool (`pool_includes_answered`: general), and the length presets (20 / 40 / 80, or any number;
  Start with no number typed uses the default, 40). Changing a quiz (the general quiz using the self-test instead of
  the multiple choice) is a change to its entry there. The session builder draws each word (its
  selection probability is recorded), then its follow-up path (the path probability is recorded)
  and lists the item's screens in order; the phone only walks them.

  | Type | Draw | Follow-up | Multiple choice |
  |---|---|---|---|
  | general | all bank words: 75% by uncertainty (sd of θ), 25% flat floor over the band coordinate (below) | self-test 0.50, multiple choice 0.10, none 0.40 (fixed) | with "I don't know" (check version 3) |
  | validation | smooth target over log rank (below) over words a multiple choice can be built for | self-test 0.5, multiple choice 0.5 | forced choice, no "I don't know" (check version 4) |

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
  below with a flat g ≡ 1, so every rank range keeps probability. Follow-ups: none 0.40, self-test
  0.50, multiple choice 0.10.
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
  checkable pool, the expected words per 50 in bands 1–1k / 1k–5k / 5k–20k / 20k–50k / 50k–100k
  are about 7.6 / 16.6 / 14.5 / 5.9 / 5.4.
- **Screens and paths** (one component each): `answer` (know / not sure / don't know),
  `multiple_choice`, `reveal` (the meaning; after a multiple choice it says right or wrong and
  marks the options), `self_grade` ("Knew it" / "Half knew" / "No idea"), `made_up`.
  none: answer. multiple choice: answer, multiple choice, reveal (no self-grade, in either quiz).
  self-test: answer, reveal, self-grade. A made-up word: the answer, then the made-up card if the
  type shows it (validation), on any path.
- **Back and flag on the phone.** "Back" on the first screen of an item opens the previous item
  for fixing a misclick: its first answer and, if it had one, its self-grade can be changed (each
  change is a `correction` line, sent after the original answer even from the unsent queue); a
  multiple choice is shown read-only, never re-asked. One level back. The flag button (validation)
  sits on every screen of an item and toggles a `flag` line, with an optional one-line note; the
  end-of-session review list marks flagged words. Flags and corrections never block the flow.
- **What a self-grade means** depends on what came before, so the log keeps the first answer, the
  pick's correctness and the button: right pick and "Knew it" is a confirmed known word; right
  pick and "No idea" is a lucky guess; wrong pick and "Knew it" is a slip (or a wrong belief);
  wrong pick and "No idea" is a confirmed unknown word; "Half knew" is partial knowledge or a
  hesitant guess. On the self-test path there is no pick, so the grade stands on its own, to be
  calibrated against the multiple-choice path on the validation set.
- **Quiz item format:** bare word by default; a KRDict phrase example only for homographs.
  The path is decided before the answer, whatever is answered (so no answer costs more effort),
  and saved with the answer.
  Options: right meaning + 4 wrong ones from the same KRDict topic and part of speech (all from one
  tier: detailed topic, else broad topic, else any), no wrong option overlapping another, no KRDict
  synonym or short/full form; every option written as two senses (or two terms) of its word.
  Implemented as check version 3 (`item_bank.MeaningOptions`; version 2 was five options from the
  phone page, rules the same on paper); version 4 is the same options as a forced choice. Every
  quiz item records how it was chosen (`selection`: design, parameters, per-draw probability) and
  its `purpose` (general or validation; both are fitted).
- **Made-up words** (6% of quiz items; 17% until 2026-12-03): one jamo or syllable changed from a real word;
  rejected if in any word list, analysable as real words, one jamo from another common word, or
  built from a loanword.

## 5. Rewriter

### Word categories (from the learner model, per book)

| Category | Meaning | Shown as |
|---|---|---|
| Known | likely known in context | plain |
| Teach | recurs in the book and is worth learning | kept; underlined; elaborated and/or glossed at first use and after long gaps; quizzed |
| One-off | rare, needed for the story, not worth memorising | kept; English shown lightly beside it |
| Rewrite | likely unknown, not worth keeping | handled by the ladder below |
| Name / invented term | characters, places, coined words | plain; short explanation on tap |

### Handling an unknown word: the ladder

Chosen per word at planning time, by how much its specific meaning matters to the story (from the
fact list) and how often it recurs:

| Option | Example | When |
|---|---|---|
| Keep and elaborate inline | 잉꼬, 작고 화려한 새 | the specific thing matters, or it is a teach word |
| Keep with an English gloss | 헛기침 (cough) | one-off: needed, not worth learning |
| Replace with an equally precise common word | a true synonym | one exists |
| Replace with a broader word or a description | 잉꼬 → 새 | background detail whose exact identity doesn't matter |
| Condense a dense descriptive passage | scenery in simpler, shorter terms | the detail is atmosphere, not plot |

Elaboration (keeping the word and adding explanation) rather than pure simplification is supported
by second-language reading research (e.g. Yano, Long & Ross 1994; Oh 2001: elaborated texts aid
comprehension about as well as simplified ones while keeping the vocabulary learners need to meet;
to be verified). Guard rails, because the dry run showed paraphrase can go astray: a description
must be at least as clear to this reader as the word it replaces, and as precise as the story
needs; vague circumlocution of actions and sounds (e.g. "a deflated sound" for 한숨) is the known
failure mode; the fidelity check catches lost facts; the mix of options used is logged and measured.

### Budgets

- **Teach words:** 2–3 per page, at most 1 per sentence.
- **Unknown words (firm, per beat):** target ≈ 90–95% expected known overall; teach words don't
  count, one-offs count half. Early chapters aim at the cautious end; the target loosens as
  evidence about the learner accumulates.
- **Density (guide, per sentence):** a sentence with too many unknown words for its length is
  flagged "dense"; not a hard failure.
- **Grammar:** keep natural multi-clause sentences and connective endings; split only for a reason;
  flag only patterns above the learner's level (the grammar matcher, levels 5–6).

### Unit and context

Rewrite unit = a **beat**: a paragraph group of ~150–300 eojeol. Context given with it: the previous
beat's final rewrite, the start of the next beat's source (about one paragraph, for transitions), a
running chapter summary, and the book state (names, words already taught, one-offs already glossed).

- **Causal context by default:** nothing from later in the book except that short look-ahead. A
  rewriter that knows the plot tends to leak foreshadowing (our style rules ask it to make implied
  things explicit). What genuinely needs the whole book (which words recur, which names matter) is
  computed by code. A whole-book synopsis is a possible later experiment, judged by "does this beat
  reveal anything the source hasn't yet?".
- **A fresh conversation per beat**, built on a long stable prefix (instructions, book state,
  chapter plan and source) that is cached and reused by every beat of the chapter. A conversation
  growing across the chapter costs more each beat, degrades in very long contexts, and would carry
  earlier beats' repair rounds. Within a beat, continuing vs restarting is the patch-vs-regenerate
  experiment (§7).
- **Prompt order serves caching first:** stable content first (instructions → book → chapter →
  beat), anything that changes per call last. Within that, order for how models read: put the
  material before the task, and restate the task at the end.

A **chapter planning pass** comes first: key facts per beat, and where each teach word is
introduced and how it is elaborated.

### The loop, per beat

0. **Plan** (mostly deterministic): word categories, budgets, teach-word placements.
1. **Fact writer and question writer: two separate calls**, each seeing only the source beat
   (sharing its cached prefix, so the second is cheap). (a) A complete list of atomic facts.
   (b) Multiple-choice comprehension questions with fair but tempting wrong options (SAT-style),
   focused on causes, motives and sequence. Separate calls so the questions don't simply restate
   the facts the rewriter is later repaired against. Facts are used for feedback; questions are held
   out (never shown to the rewriter) and are also what the learner answers after reading.
   **Question filters:** a *closed-book* test (a model sees only question and options, 3 tries;
   well above chance → general knowledge or a giveaway option → drop) and an *open-book* test
   (a model with the source must answer correctly; otherwise ambiguous or wrongly keyed → drop).
   Write more questions than needed and keep the best K that pass, rather than regenerating
   one at a time.
2. **Rewriter** (source, plan, context, style guidance; thinking on, depth set by effort): writes the beat as
   **plain prose**. Then, in the same conversation, a separate **alignment step**: number the
   sentences and give the source sentences each covers (merges and splits allowed).
3. **Automatic checks** (no model): per-beat unknown count against the budget, dense sentences,
   teach and one-off usage, names intact, grammar above level, length.
4. **Fidelity check** (sees rewrite and fact list; to start, not the source): each fact present /
   missing / contradicted, and where; plus any claims in the rewrite the facts don't support.
   Without the source it judges what a reader can actually get from the page; the risk is missing
   inventions the fact list doesn't cover, hence the extra question and the reverse check.
   **Reverse check** (diagnostic, at least in experiments): extract facts from the rewrite and
   compare them with the source, to catch additions and distortions the forward check misses.
5. **Repair**, up to 3 rounds, all checks re-run each round. Feedback is specific and leaves the
   choice to the rewriter: beat-level counts with the unknown words listed per sentence, dense
   sentences named, only the missing or contradicted facts stated. Hard issues: missing or
   contradicted facts, budget exceeded, names missing. Soft: length, teach word placed late.
   **Patch vs regenerate is the first experiment** (§7); best version across rounds is kept
   (fewest hard issues, then soft, then highest expected known share).
6. **Final evaluation:** an answerer that sees only the final rewrite answers the held-out
   questions; the score is logged.

Style rules for the rewriter: restructure freely (split, merge, reorder within the beat, make
implied things explicit); elaborate teach words so context explains them; keep voice, point of
view, tense, dialogue and each speaker's speech level; natural literary Korean, not textbook prose;
don't oversimplify grammar.

### How the prompts are written

A hybrid of open guidance and specific rules, each where it works best:

- **Purpose and reader, in open terms.** Describe the reader (strong grammar, weak vocabulary,
  reads for enjoyment) and what is being traded off (each unknown word costs effort; a lost plot
  fact costs more). A model that knows the goal generalises better than one following a table;
  give the reason behind each rule rather than adding more rules.
- **Specific decisions in the plan, not the prose prompt.** The ladder option for each word is
  chosen at planning time and passed to the rewriter as data (e.g. `잉꼬: keep + elaborate`), so
  it can be logged and checked. The writing step gets the plan plus open style guidance.
- **The ladder as a set of moves with examples**, not an if-then procedure. Examples carry more
  than descriptions but get copied closely, so use several varied ones.
- **Named failure modes**, with a negative example (vague circumlocution such as "a deflated
  sound" for 한숨). Without it the model drifts to its default habit of simplifying by vagueness.
- **Hard constraints enforced by code, not trusted to the prompt.** Budgets, names and facts are
  stated in the prompt but guaranteed by the checks and the repair loop.
- **Prompt style is measured, not argued** (§7). Prompts live in `rewrite/prompts.py`, are
  versioned, and their hash is logged with every call.
- **Thinking: steer the goal, not the steps.** Prompts give the goal, the reader, the trade-offs
  and what the output will be checked against; they don't script the model's reasoning (with
  current reasoning models step-by-step scripts tend to hurt). Depth is set by the effort level.
- **Naturalness in V0 is logged, not gating:** a model's judgement of Korean naturalness is not yet
  validated against a native speaker (V1); the owner's reading is the trusted check.

### Roles, providers and models

| Role | Sees | Never sees | Model (starting point) |
|---|---|---|---|
| Fact writer | source beat | — | cheaper model |
| Question writer | source beat | facts | cheaper model |
| Question filters | question (+ source for open-book) | — | modest model |
| Rewriter | source, plan, context, style guidance; facts only at repair | questions | the quality-critical role: compared across models (§7) |
| Code checks | rewrite, learner model | — | no model |
| Fidelity check | rewrite and facts | source (to start), questions | cheaper model |
| Reverse check (diagnostic) | rewrite, then source to compare | questions | cheaper model |
| Final answerer | final rewrite only | source, facts | modest model, so it can't answer from general knowledge |

- **Provider layer: our own thin adapters**, not LiteLLM or a framework: native Anthropic (exact
  cache placement, effort) and one OpenAI-compatible adapter used first for **OpenRouter** (closed
  and open-weight models with one key), and also usable for OpenAI, Gemini's compatible endpoint
  and local servers (Ollama, vLLM, llama.cpp). Once a model wins, write and tune a dedicated
  adapter for it.
- **Per-role routing in a config file** (provider, model, effort, output limit); experiments swap
  the file. Effort is one neutral setting (none / low / medium / high) mapped per provider, with a
  raw override. Structured output (facts, questions, verdicts as JSON) goes through the adapter.
  Every call logs settings, prompt hash, tokens, cache reads/writes and cost.
- **Keys** in a gitignored `.env` (`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`), with a spending
  limit set in each provider's console.
- **Start testing with models whose reasoning is visible** (several open-weight models return it;
  the newest Claude models hide raw thinking), so prompt problems can be debugged; usually cheaper
  too. Writing literary Korean is not what most models are tuned for, so candidates include
  Korean-focused open models (EXAONE, HyperCLOVA X SEED, Kanana, Qwen) as well as Gemini, GPT and
  Claude; compared on the same beats, blind (§7). Earlier evidence: in the pilot, Sonnet-class
  matched Opus with feedback and Haiku fell short.

## 6. Reader and after-chapter

### Developer reader and reading baseline

This is the first reader milestone. Read several raw pages on the phone through Tailscale and use
the resulting observations to choose reading targets. After the baseline, update the learner model
for recognition in context, then build the chapter quiz and rewriter.

- The reader menu lists books under `books/<id>/book.md` in the private repo. Each book has its
  own bookmark and marks. Intake splits Markdown by chapter headings or by second-level story
  headings in a collection. On the server, use
  `leveler names BOOK.md` to propose names and invented terms and save the reviewed list as
  `names.txt` next to the book. These terms,
  particles and grammar endings are outside the content-word counts. The reader uses Kiwi's
  `cong-global` model and prefers the longest lexicon match.
- Open the reader directly at the last reading position. Text reflows into discrete screen-sized
  pages. Swipe horizontally to turn pages and cross chapter boundaries. The menu holds the table
  of contents, font, text size, line spacing and left or justified alignment. Layout changes can
  change page numbers. Identify word occurrences independently of pagination.
- A single tap marks the occurrence, records the interruption and opens its meaning. Tapping an
  attached particle or ending opens the same meaning. Show the
  main dictionary meaning first, followed by other available senses. The choices are **Knew it**,
  **Figured it out** (worked it out in context and the meaning confirmed it), and **Didn't know**.
  A marked occurrence with no rating is unresolved. Advancing completes the page, where unmarked
  occurrences count as understood in the flow. Restore the visual marks when reopening the book.
- Log page spans and timestamps for page views, advances, taps, gloss panels, ratings and
  visibility changes in the private reader event log. A gloss with a meaning is an exposure.
  Keep the pre-reading quiz-based baseline with the viewed span. Analyze observed counts,
  including unresolved marks, after the reading session. Once the model predicts the outcomes,
  compare those predictions with the outcomes on the same page. Exclude breaks when deriving
  timing estimates.
- Pilot with roughly three to five raw pages. Inspect reading outcomes and timing before choosing
  targets. Later passes use different pages, so differences between raw and rewritten passages
  include differences in page difficulty as well as any change from rewriting.

### Normal reader and rewritten chapters

Normal reading uses the same single-tap glosses and discrete page navigation. When a scheduled
quiz is due, the appropriate page turn should open it automatically and return to reading when
finished. The following features come after the developer-reading baseline.

- Chapter delivered once with every word's in-context gloss (sense chosen at planning time);
  taps are local and instant; taps and progress sync later.
- Teach words underlined, gloss shown inline at first use; one-offs with English beside them;
  names with a short explanation on tap.
- Tap panel: optional "Mis-tap" and "Knew it" labels.
- Before the chapter: "Words for this chapter" page (teach words with a phrase example), optional.
- After the chapter: the held-out comprehension questions (multiple choice, in simple English),
  then the short quiz for the next chapter.
- Double buffering: chapter n+1 is ready when chapter n is finished; the quiz after chapter n
  feeds chapter n+2.

## 7. Evaluation

- **First experiment: patch vs regenerate** on ~10 beats. Measures: pass rate (no hard issues),
  held-out question accuracy, pairwise naturalness (judge model plus the owner on a sample), tokens
  and rounds. Decision: higher pass rate and accuracy first, then naturalness, then cost. Expect a
  rough signal only.
- **Second experiment: prompt style**, on the same beats: rules-heavy vs guidance-heavy vs the
  hybrid of §5. Same measures, plus how often each ladder option is used and whether the planned
  option was followed; naturalness judged blind by the owner (and his wife where possible).
  Run after patch vs regenerate is settled, changing one thing at a time.
- **Ongoing per chapter:** the learner's comprehension score, expected known share vs taps,
  teach-word retention in later quizzes.
- **Model comparisons** always by repeated cross-validation with nested hyperparameter choice,
  and a "change one thing" yardstick (e.g. compare a Gaussian process to its own version with the
  new term switched off, not to a different implementation).

## 8. Decisions log (with reasons)

- Prompting alone misses vocabulary targets; scorer feedback is essential (pilot-01).
- Word-level substitution hurts comprehension (dry run 01): vague paraphrases were harder than the
  original words → sentence-level rewriting within beats, and an explicit ladder of options per
  unknown word (keep and elaborate, gloss, precise synonym, broader word, condense) instead of a
  blanket rule. Paraphrase stays available, with guard rails.
- Prompts: open guidance for purpose and style, specific decisions in the plan, hard constraints
  in code checks; style compared by experiment. Long rule lists are brittle and get applied
  literally; pure guidance drifts to the model's defaults (the dry run's vague paraphrases).
- Fact list only at repair, never up front: it is imperfect and would teach the rewriter to
  satisfy the list, not the story.
- Prose first, structure second: writing alignment metadata before the text commits to structure
  too early, and quoted dialogue inside JSON is error-prone.
- Phrase-context quiz items did not raise estimated knowledge (no significant difference) and
  took ~65% longer → bare words, phrases only for homographs.
- Follow-ups (multiple choice, self-test) decided before answering: answer-dependent checks made
  "not sure" costly and biased answers.
- Dictionary-feature model over embeddings: large, consistent gain vs none detectable.
- Kimchi Reader data stays private until its author agrees otherwise (permission requested).
- The model targets a hidden class of the word, not the click; made-up words and meaning checks
  are what make that estimable. Three classes (unknown, learning, known) replaced the yes/no
  state after the comparison of 2026-12-03 (`docs/learner_model_design.md`, Outcome).
- Observations as an append-only JSONL log, not SQLite: a binary database committed after every
  session stores a new copy each time and can't be diffed; the log is small, readable and pushes
  as tiny changes.
- No backwards compatibility in code: replaced code is deleted; old data is converted once.
- Learner model variant: difficulty-dependent "not sure" rate for known words (held-out likelihood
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

## 9. Open questions

- Patch vs regenerate; prompt style (§7).
- Teach-word re-gloss interval and the "words for this chapter" format: start simple, measure.
- How taps should weigh against quiz answers (estimate their error rates once both exist).
- Which cheaper model for checks and the answerer; whether an open-model API is good enough for
  the rewriter (cost per book is a few dollars at ~$1 per million output tokens).
- Should the fidelity check see the source? (Start without; measure what the reverse check finds.)
- How many questions to write per beat, and which K to keep.
- When to break for quizzes, beyond "before each chapter" (§4).
- Made-up words: build them from words across the whole quiz rank range (now 300–30k) and
  match each to its slot's band? Decide with validation data, together with their share.
- Lexicon: fold noun + suffix rows (사람들, 교수님) into the base word's frequency? They are
  already excluded from quizzes and the total; only the base word's rank is affected.
- Grammar items (particles, endings) as a quiz item type in context, fitted in the same model
  with a unit-type feature; bare cards stay content words only.

## 10. Getting started

For a person or agent starting on a fresh checkout. Read `CLAUDE.md` first: it holds the working
rules (proposals before building, code style, git workflow, privacy).

```bash
git clone https://github.com/AvesNova/hangul-leveler && cd hangul-leveler
git clone https://github.com/AvesNova/hangul-leveler-data data/external   # private; owner access only
uv sync
uv run pytest -q
# API keys (from M5) go in .env, which is gitignored: ANTHROPIC_API_KEY=..., OPENROUTER_API_KEY=...
```

What exists and where:
- This repo: text analysis, lexicon, hardened coverage scorer and grammar matcher (`text/`); the
  learner model, made-up words and item bank (`learner/`; `leveler learner check`); a word-swap rewrite pipeline v0 (`rewrite/`; providers, run logs and chunking reusable).
- `data/external/` (private): frequency lists, KRDict exports (`glosses/`), the observation log
  (`learner/observations.jsonl`), the first target book (`books/`), experiments and analysis
  scripts (`scripts/`, `analysis/`). Its `README.md` indexes everything.
- Earlier prototype pages (vocabulary test, chapter quiz, reader) ran on claude.ai and are kept in
  the private repo for reference; the app replaces them. Served locally they render badly (no
  viewport tag) and keep answers on the phone (they saved through claude.ai storage).

Phone access: the laptop and phone share a Tailscale network with MagicDNS and HTTPS certificates
enabled. Servers bind to the laptop's Tailscale address rather than 0.0.0.0, so only the owner's
devices can reach them; `tailscale serve` gives the app an HTTPS address, which the reader's
offline mode (service worker) requires.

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
  expected you to know, or the app scouting the next chapter. Same three answers (know / not sure /
  don't know); sometimes a meaning check follows, sometimes the answer is simply shown. Exact
  mechanics to design later.
- **Quiz breaks adapt** to chapter length and reading speed (§4).
- **Time-based study budgets.** Flashcards and reading could be budgeted in minutes per day
  (study time) instead of new cards per day, with the system choosing how much to show to fill the
  time; the logged screen timelines give the per-item time costs.
- **Install on the phone's home screen.** Make the web app installable as a PWA: web manifest,
  full-screen display and its own icon, so it opens like a native app over Tailscale.
