# hangul-leveler

A deterministic scorer for Korean text against one learner's vocabulary. Given
a text and a model of which words the learner knows, it reports what share of
the content words are known (coverage), which words are unknown, and how
coverage changes with vocabulary size. It is the first part of a tool that will
rewrite Korean novels down to a learner's level. Later it will check those
rewrites.

Design and status: [`docs/SPEC.md`](docs/SPEC.md). Notes for coding agents: [`CLAUDE.md`](CLAUDE.md).

## Install

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run leveler --help
```

### Optional: the full frequency list

Out of the box the lexicon is built from the TOPIK list in `data/sources/`.
A much better frequency source (a 100,000-word rank list) and the fallback glosses
are kept outside this repository because they are not ours to redistribute. If you have access to the
private data repository, check it out as `data/external/`:

```bash
git clone https://github.com/AvesNova/hangul-leveler-data data/external
```

`data/external/`, the built `data/lexicon.csv` and everything under
`data/user/` (test results, caches) are gitignored. The built table records a
fingerprint of the source files it came from and is rebuilt automatically
when they change. Without the full list every command prints a warning that
ranks are unreliable, and `score` shows it in the report header and in the
`lexicon` field of `--json`.

The data directory defaults to `data/` in the checkout; set `LEVELER_DATA_DIR` to use another
(see `src/leveler/paths.py`).

## Commands

```bash
leveler lexicon build                    # merge word lists -> data/lexicon.csv
leveler lexicon match-report             # how many list headwords Kiwi round-trips
leveler names FILE > FILE.names          # propose a names list; edit it by hand
leveler score FILE --names FILE.names    # coverage, lookups (all, and first-time only), unknowns, validity
leveler books import BOOK.epub           # convert an epub to books/<slug>/book.md (private repo)
leveler books import BOOK.md --slug SLUG # clean an existing book.md the same way (images become ![image](file) blocks)
leveler explain "그는 아침 일찍 일어나서 서울역으로 걸어갔다." --names names.txt
leveler learner check --report PATH      # the model's checks: held-out words, later answers, calibration
leveler app                              # the web app on http://127.0.0.1:8765
```

`score`, `explain`, `rewrite` and `learner check` need the learner model, which is fitted to the
observation log `data/external/learner/observations.jsonl` (private data repository) and the
KRDict facts in `data/external/glosses/`. The fit takes a few seconds and is cached in
`data/user/cache/`; it is refitted automatically when the log changes.

### The app

`leveler app` serves the web app (FastAPI, Jinja2, htmx; Vega-Lite charts drawn in the browser
from specifications the server computes; the JavaScript is vendored in `src/leveler/app/static/`,
so no CDN is needed). It listens on 127.0.0.1 only. On the laptop open <http://127.0.0.1:8765>.
For the phone, put it on your tailnet over HTTPS: run `tailscale serve --bg 8765` once (or start
the app with `leveler app --tailscale`, which runs it) and open the HTTPS address that command
prints. Pages: home, the quiz (a `general` and a developer `validation` quiz type, each with
20 / 40 / 80 words or a number of your choice) and results (estimate with its 90% range, answer
counts, θ by rank, answers by rank band, out-of-fold calibration; tap near a dot to see its word). Pages
and charts follow the phone's light or dark setting.

What a quiz asks is set in `src/leveler/learner/quiz_types.py` (draw, follow-up paths and their
probabilities, whether the multiple choice offers "I don't know"). The server plans a session once
(and keeps the next plan of each type ready in the background); the phone walks each word's screens
in `static/quiz.js` and queues the answers in localStorage until the server confirms them
(`POST /quiz/sessions`, `.../answers`, `.../finish`, `GET .../summary`). Backups never block: the
quiz and reading logs are committed and pushed to the private repo in a background thread when a
quiz ends, every ten minutes while either log has changes, and when the server stops (unless `--no-backup-on-shutdown`);
`GET /backup/status` reports how the last one went. Colours (both palettes), fonts and the chart
theme live in `src/leveler/app/chart_theme.py`. The results are computed in a background thread and
recomputed when the observation log changes; the page keeps showing the previous numbers and swaps
in the new ones once.

Between two sections of a rewritten book the reader asks "How was it?" (ease and enjoyment),
then the comprehension quiz, then shows a word block: flashcards and yardstick probes of the
five-lane experiment, which measures how reading and flashcards affect each other. Words are
assigned to lanes at random (`src/leveler/lanes/assignment.py`), cards are scheduled with FSRS-7
(`src/leveler/lanes/memory.py`), and the server picks every item (`src/leveler/app/word_block.py`):
the page asks for one item at a time and runs it with the vocabulary quiz's screen code
(`static/quiz_screens.js`, markup in `templates/item_screens.html`), Back button included.
Everything is logged to `reader/word_lanes.jsonl` in the private repo, from which the server's
state is rebuilt; a changed answer is a new `answer_correction` line, never an edit.

Every item, here and in the vocabulary quiz, is the same one or two screens:

- **Screen 1:** the word and four buttons in one row: Unknown, Familiar, Guess, Known. The tap
  is the first answer. An item without a reveal ends with it.
- **Screen 2** (an item with a reveal): the meaning and two buttons, Unknown and Known, each
  half the row, so that Unknown lies under Unknown and Familiar, and Known under Guess and
  Known. The second tap is stored next to the first and never replaces it. Taps in the first
  250 ms of the screen are ignored (`SECOND_TAP_GUARD_MS` in `static/quiz_screens.js`).

Whether an item has a reveal is decided by the server before the answer and logged
(`with_reveal`). The page is told nothing else about an item: never the lane, the timing arm,
or whether it is a card, a probe or an extra item.

- **A card** (lanes A, B and C) always has a reveal, and every finished showing of it is an
  FSRS review, the word's first showing included. The grade (`lanes/memory.py: card_grade`):
  Known then Known is Good, Guess then Known is Hard, everything else is Again; the second
  tap can lower the grade, never raise it.
- **A probe item** (the yardstick probe of a word in lanes D and E, which have no cards) is
  screen 1 only: logged, no review.
- **An extra item** (below) has a reveal three times in ten (`extra_reveal_share`).

Each tracked word is probed once, at the time drawn at its assignment. A word with cards has
no probe item: when its probe falls due and its card has started, the probe makes the card
showable now, whatever the schedule says (subject to spacing and the leech rule), and that
showing, an ordinary graded review, is the probe (`probe: true` on its `item_shown` and
`card_answer` lines). While the card has not started the probe waits, so a word's first
showing is always its first review.

The first showing of a word's card and every extra item are also written to the observation
log as four-button vocabulary answers (sources `word-block/...` and `word-block-extra/...`).
Later showings of a card and probe items are not: their lines in the word-lanes log hold them.

Every `item_shown`, answer and `answer_correction` line names the scale its taps are on
(`answer_scale`). Lines of the three retired formats keep what was pressed, under
`know_familiar_new` or `knew_did_not_know`; the state reads from them only the grade, the
memory, the times and which words were shown.

A word block has no time limit (its time is measured and logged, nothing more). It ends when no
card should be shown before the next reading, which each card's schedule decides
(`src/leveler/lanes/block.py`). With T the expected seconds until the next block (the reading
seconds per eojeol measured on the section just read times the length of the next section; the
reading seconds of the section just read when the next one is not written yet; 1800 seconds when
no page time was logged; fixed and logged when the block starts), a card that was answered
before is, at the moment of a decision:

- **due** when its due time has come;
- **better early** when it is not due yet and a review now is closer to the desired retention
  (0.80) than one at its next opportunity: |R(now) - 0.80| < |R(next opportunity) - 0.80|,
  with R the FSRS-7 recall chance from the card's memory state;
- otherwise left for a later block.

The next opportunity is the next block, at now + T. For the lane whose readings are reviews
(lane C) it is the word's first occurrence in the next section when it has one, at now + T x
(eojeol position of that occurrence / eojeol of the section); the positions are found once,
when the block starts, and logged in `block_start` (`reading_review_returns`). This is the
only place where the lane enters a decision.

There is no cap on how often a card is shown in a block: the schedule alone decides. A card
that keeps failing stays due and comes back; it leaves the block when it is passed and its next
review falls after the reading. One thing delays it: a word comes back only after two other
items were shown since its last showing, whatever the kinds of the items. The one stop is the leech rule: a card failed (graded
Again, counted after any corrections) 8 times in one block (`leech_failures_per_block`; 8 is
Anki's default leech threshold, which there counts lapses over a card's life) is set aside for
the rest of that block. It is not shown again in it and calls no fillers; one
`card_set_aside` line is logged; its memory and due time are untouched, so it is due in the
next block, where the count starts afresh.

A card is *showable* when it is a new card of the block, or when it was answered before, is
due or has its word's probe due, and spacing lets it through; it is *waiting* when it was
answered before, is due now or within 60 seconds or has its word's probe due, and is not
showable (spacing holds it back, or it is not due yet); a card set aside is neither. Every
draw is random and seeded, so the log reproduces it. The next item:

1. a showable card;
2. else, if a card is waiting, a gap filler: a due probe item ("spacer"), or when none is due
   an extra item, as many as the wait takes;
3. else a card that is better early and let through by spacing;
4. else a due probe item (every due probe item is shown before a block ends);
5. else the block ends.

An extra item is a word that is not tracked, drawn uniformly from the quiz-bank words that
occur nowhere in the book and were never an extra item, and shown like any item (for three in
ten with the reveal). Its answer
is ordinary vocabulary-quiz evidence (source `word-block-extra/...`), it touches no tracked
word, and its word is never assigned to a lane later. A block shows as many as its waits
take; only when no word can be drawn (the pool is empty, or there is no learner model to list
it with) is a waiting card left for after the reading.

Each `item_shown` line says why the item was shown (`new`, `due`, `better_early`, `probe`,
`spacer`, `extra`), at which step, how many items of each kind the decision saw, the card's
due time and its recall now and at its next opportunity, and for an extra item the draw of its
word; each `block_end` line lists the cards not shown again, each with its reason
(`due_after_return`, `closer_after_reading`, `spacing`, `no_spacer_before_due`, `leech`; `cap`
in blocks from the time a card was shown three times at most), its showings and failures in the
block, and the same numbers.

Every command takes `--json`. `FILE` may be
`-` to read from stdin.

## How a text is scored

The scorer decides whether a rewrite is accepted and may become an RL reward,
so every rule below is written to close a way of getting high coverage without
a good rewrite. Each rule is documented again where it lives.

1. **Clean up** (`text/names.py`). The text is NFC-normalised (decomposed Hangul
   would otherwise analyse as unknown proper nouns) and zero-width characters
   are removed.
2. **Names** (`text/names.py`). Proper nouns are excluded from coverage only if they
   are on the names list passed with `--names FILE` (one term per line, `#`
   starts a comment): the names and invented terms of *this* text. Each term is
   matched as a whole string at the start of an eojeol before Kiwi runs and
   forced to one token, so Kiwi cannot split an invented word into real ones
   (숨돌 is not 숨 + 돌) and every occurrence is treated alike. Particles and
   endings may follow it. `leveler names FILE` proposes a list (what Kiwi tags
   NNP and nouns outside the lexicon, occurring twice or more) for you to edit.
3. **Analyse** (`text/analyser.py`). [Kiwi](https://github.com/bab2min/kiwipiepy) splits
   the text into morphemes. The analyser groups them into *lexical units*, which
   use the same dictionary form as the word lists:
   - adjacent nouns in one eojeol are joined when the joined form is a lexicon
     noun: Kiwi's `구조/NNG 조정/NNG` is scored as 구조조정 (rank 17,704), not as
     two common words.
   - verb and adjective stems get 다: `먹/VV` → 먹다.
   - a root followed directly by derivational suffixes becomes one unit with
     several candidate forms, longest first: `공부/NNG 하/XSV` → [공부하다, 공부].
     The same applies to `깨끗/XR 하/XSA`, `사람/NNG 들/XSN` and `잘/MAG 하/XSV`.
   - every other morpheme is its own unit.
4. **Categorise** (`text/tags.py`), see the table below.
5. **Look up** (`text/lexicon/table.py`). Candidates are tried in order. Each candidate
   is looked up as (lemma, POS), then (lemma, no POS), then (lemma, any POS). The
   first match wins, with two exceptions. For noun + 들/님 the better rank of the
   joined form and the root wins (사람들 / 사람). A match found only by dropping
   a prefix or a suffix that makes a new word (불확정성 found as 확정; 성, 화, 적,
   스럽, ...) is marked `partial` and never counts as known. Dropping a purely
   grammatical suffix (하다, 되다, 들, 님, 쯤, 씩, 째, 끼리, ...) keeps a full match.
   `explain` shows which lookup matched.
6. **Score** (`text/scorer.py`). The learner model gives θ, the chance of recalling the word, for each unit's lemma
   (from the posterior for words the learner was tested on, from the dictionary features for
   all others; 0 for a partial match or an unranked word). Coverage
   is the expected number of known content tokens divided by the number of
   content tokens. **With no content tokens coverage is `null`, not 100%.**
7. **Validity** (`text/validity.py`). Every score carries a record a gate can reject
   on: content tokens; counts and shares of names, foreign script, hanja, jamo
   runs, numbers and symbols; partial matches; the share of one-syllable content
   units (spaced-out syllables, gibberish split into short nouns); content units
   per eojeol; and warnings when loose thresholds are crossed. It does not
   change the score.

### What is counted

| Tokens | Example | Treatment | Why |
|---|---|---|---|
| Nouns, pronouns, numerals, verbs, adjectives, adverbs, determiners, interjections, roots | 학교, 먹다, 빨리 | **counted**, looked up | the words the reader must know |
| Proper nouns *not* on the names list | 구글, 웹툰, 뷁뛇 (Kiwi: NNP) | **counted**, lexicon rank if any, else unknown | Kiwi tags anything unfamiliar NNP; trusting it let any word leave the count |
| Proper noun + 하다/되다 | 구글하다 | **counted** even if the name is listed | it is a predicate |
| Foreign script (SL), hanja (SH) | epistemology, 學校, TV | **counted as unknown**, never looked up | replacing a hard word with English or hanja must not raise coverage |
| Bound nouns outside the grammatical list | 킬로그램, 발짝, 움큼 | **counted**, looked up | they are vocabulary |
| Partial matches | 불확정성 → 확정 | **counted as unknown** | the reader does not know the derived word from its root |
| Names list terms | 민지, 숨돌 (invented) | excluded, listed under "excluded names" | the text's own names and terms are taught by the text |
| Grammatical bound nouns and common counters | 것, 수, 줄, 때문, 개, 명, 번, 시 | assumed known | part of grammar patterns (`tags.GRAMMATICAL_BOUND_NOUNS`) |
| Particles, endings, affixes, auxiliary verbs (VX), copula | 을, 었, 주다 in 끓여 주다 | assumed known | grammar is scored separately |
| Numbers, punctuation, symbols, emoji, URLs | 123, !, 😀 | excluded | not words |
| Jamo runs | ㅋㅋ, ㅠㅠ | excluded, counted separately in validity | not words, but a gate should see them |

Unknown words are reported in two lists: ranked unknowns (in the lexicon, rarer
than the learner knows) and unknowns with no usable rank (not in the lexicon,
unranked, partial, foreign script or hanja). `score --json` also reports the
lexicon used: its sources, row count, source fingerprint and whether the full
frequency list was present.

## The lexicon

`text/lexicon/sources.py` has one small importer per word list, plus a registry
(`SOURCES`). `text/lexicon/build.py` merges them into one table keyed by
(lemma, coarse POS). Each source keeps its own `<source>_rank` and
`<source>_level` columns. The resolved `rank` comes from the first source in
`--priority` that has a rank for the word.

- Homographs are collapsed. The number is stripped (들다01, 들다04 → 들다) and
  the best rank and level are kept. The original headwords stay in the
  `headwords` column.
- Verbs, adjectives and auxiliaries share one POS, `PRED`.
- Sources without POS (Kimchi) attach their rank to every row with the same
  lemma. If no such row exists, they get a row with an empty POS.

To add a frequency list, write an importer that yields `Record`s and register
it in `SOURCES`. The data files and their provenance are listed in
[data/DATA.md](data/DATA.md).

## The learner model

`leveler.learner` estimates θ, the chance the learner recalls word w, for any word. One function
serves every command: `LearnerModel.word_recall(word)`.

- **Observations** (`learner/observations.py`): an append-only JSONL log, one line per question
  asked (the word, what was pressed, the follow-up that was asked and how it was drawn, any manual
  correction). It lives
  in the private data repository.
- **Features** (`learner/features.py`): ln(frequency rank) plus one-hot KRDict facts (origin, part
  of speech, level, topic; "no entry" is its own category, and a 하다/되다/시키다 word with a noun
  stem borrows the stem's facts).
- **Three classes** (`learner/class_model.py`): each word is unknown, learning or known. The
  features give the class probabilities (an ordered logit); every answer (first tap, self-grade,
  multiple-choice pick) is evidence with its own probabilities per class, estimated by EM, and
  made-up words (always unknown) anchor the guessing rates. θ is the chance of a "knew"
  self-grade, averaged over the word's class probabilities. The model is fitted to all answers,
  and `leveler learner check` scores it on held-out words (`learner/model_checks.py`).
- **Item generation** for the coming quiz: made-up words (`learner/made_up_words.py`, one jamo
  or syllable of a real word changed, in no word list, not readable by Kiwi, and not one jamo away
  from another top-10,000 word) and the item bank (`learner/item_bank.py`: testable words,
  glosses, and five-option multiple choices whose wrong options share no content word with any
  meaning of the word).
- **Glosses** (`text/lexicon/glosses.py`, meanings only, never ranks): with the private data
  checkout, `data/external/glosses/krdict_glosses.csv`, built from the
  [한국어기초사전 (KRDict)](https://krdict.korean.go.kr) dump of the National Institute
  of Korean Language (CC BY-SA 2.0 KR; provenance and rebuild steps are in the data
  repository's README). It glosses about 85% of the items, at every rank (98% of the
  top 1,000, 79% of ranks 20k-30k). Words whose homographs are equally basic
  (연기 smoke / acting / delay) get no gloss unless `master_words.csv` says which one
  is meant, because a learner who knows the other one would fail the check. Where KRDict
  has nothing, the LLM-generated glosses in `data/external/glosses/master_words.csv` cover
  about 3,000 common words. Without the checkout there are no glosses. Options in one check
  always come from the same source.

## Rewriting (v0, experimental)

The live shared continuous learner uses quiz answers and completed reading encounters. Reader
chapter data includes the expected number of lookups and rates by paragraph. Text scoring and
rewrite plans use the reading forecast. General quiz selection uses the bare-quiz forecast and
its uncertainty. The results page retains the three-class quiz baseline diagnostics.

`leveler rewrite` asks an LLM to rewrite a text chunk by chunk and checks every
attempt with the scorer. It exists to answer: how close does prompting alone get,
at which model tier, and how much does scorer feedback help?

```bash
leveler rewrite plan FILE                  # chunks + plans, no model calls
leveler rewrite plan FILE --prompt plan    # ... and the exact prompts
leveler rewrite run FILE --provider anthropic --model claude-sonnet-5-5 \
    --condition feedback --label sonnet-fb
leveler rewrite run FILE --provider openai-compatible --base-url http://localhost:11434/v1 \
    --model qwen3:14b --condition plan
leveler rewrite run FILE --provider fake --condition best-of-n   # offline: echoes the source
leveler rewrite report data/user/runs/*                          # compare runs side by side
```

- **Chunks** (`rewrite/chunking.py`): paragraphs packed to about `--chunk-size` eojeol
  (default 200). Dialogue paragraphs stay with the paragraph before them. A paragraph
  is split only if it alone exceeds `--hard-cap` (default 400).
- **Plan** (`rewrite/plan.py`): per chunk, the unknown words (to avoid), proper nouns
  and baseline coverage. `--teach-per-1000 X` allows the X most frequent unknown words
  per 1000 content tokens of the whole text; `--keep` / `--keep-file` list invented
  terms. Teach and keep words are not counted for coverage.
- **Conditions** (`rewrite/prompts.py`, all prompts are in this one file):
  `level-only` (the level as "the N most common words", no lists), `plan` (+ word
  lists), `feedback` (plan, then up to `--rounds` revisions told the scorer's verdict),
  `best-of-n` (`--samples` plan attempts, best kept).
- **Check** (`rewrite/check.py`): accepted if coverage ≥ `--target-coverage` (0.95),
  length ratio in eojeol within `--min-length`/`--max-length` (0.7-1.5), every source
  proper noun present, and the output is Korean. The ranking score is documented there.
- **Providers**: `anthropic` needs `uv sync --extra anthropic` and `ANTHROPIC_API_KEY`;
  `openai-compatible` talks to any `/v1/chat/completions` server; `fake` is for tests.
- **Run log**: `data/user/runs/<timestamp>-<label>/` (gitignored) holds `config.json`,
  `attempts.jsonl` (every call: prompt hash, raw output, full score report, verdict,
  tokens, latency), `chunks.jsonl` (the chosen attempt per chunk) and `output.txt`.
  Pass `--run-dir DIR` to resume a run: finished chunks are skipped.

## Grammar patterns (v0)

The scorer treats all grammar as known. `leveler grammar` reports which grammar
points a text uses and roughly how advanced they are. It does not change scores.

```bash
leveler grammar FILE                     # inventory: count, level, first example of each pattern
leveler grammar FILE --level 4           # only patterns of level 4 and above
leveler grammar explain "눈물이 쏟아질 수밖에 없었다."   # matches of each sentence, with spans
leveler grammar coverage                 # Kimchi grammar items with / without a pattern
```

- **Patterns** are data: `src/leveler/text/grammar/patterns.toml`. Each has a display
  form, an English gloss, a level 1-6 and one or more morpheme sequences such as
  `ㄹ|을/ETM 수/NNB 밖에/J 없/V`. The file header and `text/grammar/patterns.py`
  describe the format. The levels are the pattern author's estimate of the TOPIK
  level at which a pattern is taught, not an official list.
- **Matching** (`text/grammar/matcher.py`) runs on Kiwi's morphemes, sentence by
  sentence. Where patterns overlap, the one covering more morphemes wins, so
  -(으)ㄹ 수밖에 없다 is not also reported as -(으)ㄹ 수 없다 or 밖에. Particles and
  endings are reported on their own where no longer pattern claimed them.
- **Examples are tests**: every pattern lists sentences that must match (`yes`)
  and look-alikes that must not (`no`); `tests/test_grammar.py` runs them all.
- **Kimchi ranks** are shown when the private list `data/external/kimchi_grammar.csv`
  is present, together with a links file (`Pattern|Item`) at
  `data/external/kimchi_grammar_links.csv` or `data/user/grammar/kimchi_links.csv`.
  Neither is committed here.
- From code: `leveler.text.grammar.find_patterns(morphs)` returns the matches for a
  list of analyser morphemes.

## Changing a stored format

The private repository holds `FORMAT_VERSION` (one integer), and `DATA_FORMAT_VERSION` in
`src/leveler/data_format.py` is the version this code expects. The server and every command that
reads or writes the private data refuse to run when the two differ.

To change a stored format:

1. Here, one commit changes the code and raises `DATA_FORMAT_VERSION` by one, to N.
2. In the private repository, one commit holds the one-time conversion script with the data before
   and after, raises `FORMAT_VERSION` to N, and names the commit above in its message. Tag it
   `format-vN`.
3. The next commit there deletes the script and the old data.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

The tests use only committed data. They do not need the gitignored full Kimchi
list. `kiwipiepy` is pinned exactly because a different Kiwi model can change
the scores.

A test run has a memory budget: `PEAK_MEMORY_BUDGET_MEBIBYTES` in `tests/conftest.py`,
2300 MiB of resident memory for the pytest process (a full run peaks near 1500 MiB, about
1100 of it the two Kiwi models). Every run prints its peak, and a run over the budget fails
even when all tests pass. The process keeps one analyser per Kiwi model
(`leveler.text.analyser.shared_analyser`), one lexicon table per revision of its file
(`leveler.cli.load_lexicon`) and one parsed KRDict gloss table per revision; a test or a
reader that loads its own copy of any of these is what the budget is there to catch. To be
safe while changing memory behaviour, run the suite under a hard limit:

```bash
systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0 uv run pytest -q
```

---

Built with the assistance of AI coding agents.
