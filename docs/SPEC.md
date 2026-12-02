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
| M2 Learner model | Existing answers converted once into the observation log; dictionary-feature prior inside the latent-class model (ports `scripts/vocab_latent.py` and the features of `cv_ab.py`, private repo); reproduces `cv_ab.py`'s cross-validation results; calibration checked on held-out answers; returns P(known) and the total-known estimate with a range; the one P(known) used by the scorer, reports and rewrite plan, old models and the old test server deleted | done |
| M3 App skeleton + quiz | FastAPI + htmx app on the phone over Tailscale (HTTPS via `tailscale serve`); the general vocabulary quiz writes to the observation log; a results page shows the estimate and range; a developer validation set (below) collected | next |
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
  learner/     learner model (features, latent-class fit, predictions), quiz item selection,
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

- **Observations** (everything the learner did: test answers with their meaning checks, later
  taps, read-past words, comprehension answers) are an **append-only JSONL log** in the private
  repo, one event per line: the data is a log by nature, each session adds a few readable lines,
  backups are small pushes, and at one learner's scale it loads in milliseconds. Derived values
  (frequency rank, P(known)) are computed, not stored.
- **Old formats are converted once**, not read forever: a conversion script turns them into the
  current format, is committed (so it can be inspected if the data later looks odd) and then
  deleted.
- Books, chapters, beats, rewrite runs (every model call with prompt hash, output, check results,
  tokens) and questions (beat, text, answer, set: feedback or held-out) start as files; SQLite
  only if real queries over them are needed.

## 3. Learner model

Predicts P(the learner truly knows word w) for any word: one function, used everywhere (scorer,
rewrite plan, quiz selection, total estimate, later flashcards).

- **What "known" means.** A hidden true state, not the click: answers are noisy evidence about it.
  It is pinned down by made-up words (never known) and meaning checks (passed at rate 1 − slip if
  known, near guessing if not), so in practice it means *recognises the meaning among similar
  options*. Recognition in isolation can differ from understanding in a sentence; reader taps
  will measure that gap. Knowledge is treated as binary; "not sure" answers absorb some of the
  in-between.
- In psychometric terms this is close to **item response theory** (P(know) = sigmoid(ability −
  difficulty)) with difficulty predicted from word features (explanatory IRT); with one learner,
  ability and difficulty are not separable, so the coefficients mix them.

- **Prior: the dictionary-feature model.** Logistic regression on ln(frequency rank) plus one-hot
  KRDict facts: origin (loanword / Sino-Korean / native or none / mixed), part of speech, learner
  level (beginner / intermediate / advanced), broad topic. About two dozen parameters, L2
  shrinkage chosen by cross-validation.
  - Evidence: on the owner's ~670 answers, 5-fold cross-validation repeated 20 times, this beat the
    frequency-only curve in every fold (AUC 0.84 → 0.92; log loss 0.503 → 0.373).
    Meaning-space embeddings (MiniLM, multilingual-e5-base, bge-m3) in a Gaussian process on top
    added no reliable gain at this data size (`hangul-leveler-data/analysis/`).
- **Observations are noisy evidence, combined in a latent-class model.** Each word is known or
  not; each observation has its own error rates, estimated from data by EM:
  P(answer | not known) for "know / not sure / don't know"; for meaning checks
  P(right | known) = 1 − slip and P(right | not known) = guess (estimated per check version).
  Made-up words are "not known" by construction and calibrate overclaiming. A "don't know" on a
  very common word therefore leaves real doubt, and a "know" on a rare word is discounted.
- **Answers given "known" depend on how easy the word is:** P(don't know | known) is a small
  constant, and the rest is split between "know" and "not sure" by a logistic function of the
  word's prior logit (a known hard word draws "not sure" far more often than a known easy one).
  With a constant split the model could not predict above ~0.86 "know" even for the easiest
  words; letting all three rates vary made the latent state relabel itself (known words "mostly
  answered don't know"), so the "don't know" share is held fixed. Chosen by held-out answer
  likelihood and calibration (`leveler learner compare`).
- **Assumption to verify:** P("not sure" | not known) is anchored mainly by made-up words. If real
  unknown words feel more familiar than made-up ones, "not sure" is over-read as knowledge and the
  total is overestimated; the more conservative constant-split variant gives a clearly lower
  total. The M3 validation set settles it.
- **Only ln(rank) is standardised;** one-hot fact columns stay 0/1, so L2 shrinks rare categories
  fully (standardising them multiplied a 1-in-765 column by ~28 and nearly removed its penalty).
- **Fitting and use:** the fitted model is cached and refitted automatically when the observation
  log, facts or lexicon change; every command asks the same `LearnerModel.probability_known`.
- **Words without a KRDict entry** get an explicit "no dictionary entry" category whose weight is
  learned. They are 60% of the top 100,000 lemmas (8% of the top 1,000, 84% beyond rank 50,000):
  derived 하다/되다/시키다 verbs borrow their base noun's facts; the general quiz includes some
  no-entry words so their weight is learned from more than a handful of answers (M3); the share
  in the target book is measured at intake (M4).
- **Choosing between model versions:** held-out log-likelihood of answers first, then
  **calibration** (predicted probabilities in bands vs what happened: 0.9 must mean about 90%,
  or the rewriter's known-share targets mean nothing), then stability of the total estimate,
  then simplicity.
- **Total known words** (reported with a 90% range): expected count of KRDict nouns, verbs,
  adjectives and adverbs among the 100,000 most frequent words; range from a bootstrap over answers.
- **Taps and read-past words are weak evidence** with their own error rates (mis-taps and
  "just checking" taps exist; the reader's optional "Mis-tap" and "Knew it" labels sharpen them).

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
- **Developer validation set (M3):** a quiz mode that asks a meaning check on every word, with
  words drawn at random within frequency bands (not by uncertainty, which would skew the set
  towards hard cases). Its answers are marked and kept out of all model choices until those
  choices are tested on them: calibration of P(known), the "not sure" assumption (§3), the check
  formula. The normal quiz keeps choosing the most informative words.
- **Quiz timing:** in V0, before each chapter. Chapters range from two pages to dozens, so later
  quiz breaks should not be tied to chapters: each break interrupts reading, but each stretch
  without one is rewritten on older information about the learner, and reading speed matters
  (struggling → quiz sooner; breezing through → less often). V0 logs reading time per beat so the
  rule can be designed from data.
- **Quiz item format:** bare word by default; a KRDict phrase example only for homographs.
  Meaning checks: decided before the answer, with probability 0.10 + 0.20 · 4p(1 − p), applied
  whatever is answered (so no answer costs more effort); saved with the answer.
  Options: right meaning + 4 wrong ones from the same KRDict topic and part of speech (all from one
  tier: detailed topic, else broad topic, else any), no wrong option overlapping another, no KRDict
  synonym or short/full form; every option written as two senses (or two terms) of its word.
- **Made-up words** (~17% of general-test items): one jamo or syllable changed from a real word;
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
- Meaning checks decided before answering: answer-dependent checks made "not sure" costly and
  biased answers.
- Dictionary-feature model over embeddings: large, consistent gain vs none detectable.
- Kimchi Reader data stays private until its author agrees otherwise (permission requested).
- P(known) targets the true (latent) state, not the click; made-up words and meaning checks are
  what make that estimable.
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
  learner model, made-up words and item bank (`learner/`; `leveler learner fit` / `compare` /
  `crossval`); a word-swap rewrite pipeline v0 (`rewrite/`; providers, run logs and chunking reusable).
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
