# hangul-leveler: specification (V0)

Status: agreed design as of 2026-12-02, before the V0 build. Decisions are recorded with their
reasons so they can be revisited; open questions are listed at the end. Personal results (test
answers, vocabulary estimates) and book texts live in the private data repository, not here.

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
| "Words for this chapter" preview page (lightweight stand-in for flashcards) | | |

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

| Milestone | Done when |
|---|---|
| M1 Restructure | Package layout of §2 in place; behaviour unchanged; tests and lint green |
| M2 Learner model | Imports the existing answers; reproduces the cross-validation results of `analysis/`; returns P(known) and the total-known estimate with a range |
| M3 Book intake | Target book split into chapters and beats; names list reviewed by the owner; fit report produced |
| M4 Rewriter | Chapter 1 beats generated with all checks passing or explained; patch-vs-regenerate and prompt-style experiments reported (§7); the owner reads three sample beats and approves the style |
| M5 App | Quiz, reader and comprehension questions work on the phone over Tailscale, including offline reading of a downloaded chapter |
| **V0 done** | The owner reads chapter 1 in the app and finishes it; comprehension questions mostly right (target to set after the first try); his note says it was readable and enjoyable |

## 2. Architecture

```
phone / laptop browser  ──►  web app (installable; downloaded chapters readable offline)
                                  │ HTTPS
                             Python server (FastAPI)  ── SQLite (answers, taps, books, runs)
                                  │
         text analysis · learner model · quiz builder · rewriter · scorer   (all Python)
                                  │
                       LLM API (key on the server), later possibly a local model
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
  experiments), checked out at `data/external/`. The server reads its data directory from config.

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
`validity.py`, `report.py`, `lexicon/` and `grammar/` are now under `text/`; `vocabtest/` is under
`learner/vocabtest/` (its statistics are superseded by §3); `rewrite/` stays (its word-swap prompts
and single-pass structure are replaced by §5; its providers, run logs and chunking are reused).
`books/` and `app/` do not exist yet. `leveler.paths` holds the repository root and the data
directory (`LEVELER_DATA_DIR` overrides `data/`).

### Data model (first cut)

`learner`, `book`, `chapter`, `beat` (rewrite unit), `word` (lemma, part of speech, frequency
rank, KRDict facts), `observation` (learner, word, kind: test answer / meaning check / tap / read-past
/ comprehension answer, value, check probability, time, source), `rewrite_run` and
`rewrite_attempt` (every model call with prompt hash, output, check results, tokens),
`question` (beat, text, answer, set: feedback or held-out).

## 3. Learner model

Predicts P(the learner knows word w) for any word.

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
  P(answer | known), P(answer | not known) for "know / not sure / don't know"; for meaning checks
  P(right | known) = 1 − slip and P(right | not known) = guess (estimated per check version).
  Made-up words are "not known" by construction and calibrate overclaiming. A "don't know" on a
  very common word therefore leaves real doubt, and a "know" on a rare word is discounted.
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
- **Pre-chapter quiz:** words from the upcoming chapters, chosen by value =
  occurrences ahead × uncertainty (p(1 − p), widened when there is little direct evidence), plus a
  few look-back items (recently glossed or read-past words) to measure learning. Short: 20–40 items.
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
beat's final rewrite, the next beat's source, a running chapter summary, and the book state (names,
words already taught, one-offs already glossed). A **chapter planning pass** first: key facts per
beat, and where each teach word is introduced and how it is elaborated.

### The loop, per beat

0. **Plan** (mostly deterministic): word categories, budgets, teach-word placements.
1. **Fact writer** (sees the source beat only): (a) a list of atomic facts; (b) comprehension
   questions with answers, written independently, focused on causes, motives and sequence.
   Questions the answerer can answer *without* the passage are dropped. Split: facts are used for
   feedback; questions are held out (never shown to the rewriter) and are also what the learner
   answers after reading.
2. **Rewriter** (source, plan, context, style rules; extended thinking on): writes the beat as
   **plain prose**. Then, in the same conversation, a separate **alignment step**: number the
   sentences and give the source sentences each covers (merges and splits allowed).
3. **Automatic checks** (no model): per-beat unknown count against the budget, dense sentences,
   teach and one-off usage, names intact, grammar above level, length.
4. **Fidelity check** (sees source, rewrite and fact list): each fact present / missing /
   contradicted, and where.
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

Models per role (to be confirmed by measurement): rewriter Sonnet-class (the pilot showed it
matches Opus with feedback, and Haiku falls short); fact and fidelity checks a cheaper model;
answerer a modest model so it can't answer from general knowledge. Every call is logged.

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

## 9. Open questions

- Patch vs regenerate; prompt style (§7).
- Teach-word re-gloss interval and the "words for this chapter" format: start simple, measure.
- How taps should weigh against quiz answers (estimate their error rates once both exist).
- Which cheaper model for checks and the answerer; whether an open-model API is good enough for
  the rewriter (cost per book is a few dollars at ~$1 per million output tokens).

## 10. Laptop handoff: start here

For an agent starting fresh on the owner's laptop. Read `CLAUDE.md` first.

```bash
git clone https://github.com/AvesNova/hangul-leveler && cd hangul-leveler
git checkout claude/jolly-ride-56j6n0          # current work; merge to main when the owner agrees
git clone https://github.com/AvesNova/hangul-leveler-data data/external
uv sync
uv run pytest -q
export ANTHROPIC_API_KEY=...                   # owner's key; never commit it (use a .env file, gitignored)
```

What exists and where:
- This repo: text analysis, lexicon, hardened coverage scorer, grammar matcher, a word-swap rewrite
  pipeline v0 (providers and run logs reusable), a laptop vocabulary-test server (behind the phone
  version).
- `data/external/` (private): frequency lists, KRDict exports (`glosses/`), the owner's answers
  (`vocabtest/phone_answers.jsonl`), the first target book (`books/`), experiments and analysis
  scripts (`scripts/`, `analysis/`). Its `README.md` indexes everything.
- Prototype phone pages on claude.ai (vocabulary test, chapter quiz, reader) are to be replaced by
  the app; their data is exported to the private repo.

Suggested build order for V0, each step proposed to the owner before building (see `CLAUDE.md`):
1. Restructure into the package layout above (moves, no behaviour change; tests green).
2. Learner model in `learner/` (port `data/external/scripts/vocab_latent.py` and the features of
   `cv_ab.py`), with tests.
3. Book intake and fit report for the target book; names list reviewed by the owner.
4. The rewriter loop, then the patch-vs-regenerate and prompt-style experiments (§5, §7), with
   the API key.
5. FastAPI app: reader, pre-chapter quiz, comprehension questions, Tailscale access.
