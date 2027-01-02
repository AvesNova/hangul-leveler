# hangul-leveler

Retells Korean books section by section at one learner's level, so that they can be read with
enjoyment. A web app holds the reader, a vocabulary quiz and flashcards; every answer and every tap
in the reader feeds a model of which words the learner knows. That model plans and checks the
retelling, and scores any Korean text: what share of its content words are known (coverage) and
which are not.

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
leveler lexicon headwords STANDARD KRDICT   # which Standard dictionary headword each entry is
leveler score FILE --names names.txt --read-before no
                                         # coverage, lookups (all, and first-time only), unknowns, validity
leveler books add BOOK.epub --book-language ko --reading-language ko --explaining-language en --reading retold
                                         # add a book (epub or Markdown): text, chapters, quality check, record; no model call (docs/intake.md)
leveler books wanted SLUG yes|no         # whether the server prepares the book without being asked
leveler books status SLUG                # what intake recorded, and how far the book's term list reaches
leveler prepare status SLUG              # the state of every part of every section; no model call (docs/preparation.md)
leveler books glossary run SLUG --through-chapter 2   # make or extend the term list by chapters (docs/glossary.md)
leveler explain "그는 아침 일찍 일어나서 서울역으로 걸어갔다." --names names.txt
leveler app                              # the web app on http://127.0.0.1:8765
```

`score`, `explain` and `rewrite` need a learner model, fitted to the observation log
`data/external/learner/observations.jsonl`, the study log and the reading log (private data
repository) with the KRDict facts in `data/external/glosses/`. A fit takes at most a few seconds and is cached in `data/user/cache/`; it is refitted automatically
when its evidence changes.

### The app

`leveler app` serves the web app (FastAPI, Jinja2, htmx; Vega-Lite charts drawn in the browser
from specifications the server computes; the JavaScript is vendored in `src/leveler/app/static/`,
so no CDN is needed). It listens on 127.0.0.1 only. On the laptop open <http://127.0.0.1:8765>.
For the phone, put it on your tailnet over HTTPS: run `tailscale serve --bg 8765` once (or start
the app with `leveler app --tailscale`, which runs it) and open the HTTPS address that command
prints. To have the server started at login and started again whenever it ends, install the
systemd user unit `tools/hangul-leveler.service` (its first lines say how). Pages: home, the
quiz (a `general` and a developer `validation` quiz type, each with 20 / 40 / 80 words or a
number of your choice), the reader, the study blocks and results (words known, what was read and studied and for how long,
each also by study day, the chance known by rank, answers by rank band, how the tests came out
against their forecast; tap near a dot to see its word). Pages and charts follow the phone's light or dark setting. The installed app stays
upright when the phone is turned (the manifest's `orientation`); a page in a browser tab turns
with the phone. In the reader, pressing and holding a word and then dragging highlights a
passage to flag as odd or wrong; after the finger is lifted, a tap on another word moves the end
of the highlight to it, and a note can be added. Flags go to
`reader/passage_flags.jsonl` in the private repository, each with its text and paragraph.

What a quiz asks is set in `src/leveler/learner/quiz_types.py` (draw, follow-up paths and their
probabilities). The server plans a session once
(and keeps the next plan of each type ready in the background); the phone walks each word's screens
in `static/quiz.js` and queues the answers in localStorage until the server confirms them
(`POST /quiz/sessions`, `.../answers`, `.../finish`, `GET .../summary`). Each started quiz's plan is kept in `learner/quiz_session_plans/` in the
private repository. Backups never block: a background thread saves the private repository when the
server starts, every ten minutes, when a quiz ends and when the server stops (unless
`--no-backup-on-shutdown`). It commits and pushes the learner logs first, and then everything
changed or new under `books/` and `rewrites/` that `.gitignore` does not exclude, in a commit of
its own that joins the branch only once GitHub has it, so that a file GitHub refuses never holds
the logs back (`src/leveler/app/backup.py`). When the logs cannot go with the branch (it is refused,
or a rebase or checkout there is unfinished), they go to the branch `learner-logs` on GitHub. A file over 90 MB is left out, one over 50 MB gives a
warning; the home page says so, as it does when a commit or a push fails, with the time of the
last save of each kind. `GET /backup/status` reports the last backup. Colours (both palettes), fonts and the chart
theme live in `src/leveler/app/chart_theme.py`. The results page
(`src/leveler/app/results.py`) counts from the logs as they are (text read also in pages of an
English novel, 230 eojeol each) and adds up the chance known now of
every distinct word of the dictionary, of every word class (words that share a spelling each count;
particles, endings and affixes are no words), the study blocks' own, with the learner model fitted
last; it starts no fit and waits for none. Its charts by study day are made in
`src/leveler/app/progress.py`. Only learning moves the line of the words known: a word whose memory
counts ("One memory per word" below) has its recall from the day of the pass it counts from. On the
days before, it counts one chance: the recall at the end of that day if it was passed at first
sight, as it was known already, else what the model fitted last gives it on the evidence up to and
with the answer or lookup that began the memory. Any other word counts its chance now on every day.

Between two sections of a book the reader asks "How was it?" (ease and enjoyment) and then the
comprehension quiz. Flashcards have a page of their own (`/study`, "Study blocks" below).

Every item, here and in the vocabulary quiz, is the same one or two screens:

- **Screen 1:** the word and four buttons in one row: Unknown, Familiar, Guess, Known. The tap
  is the first answer. An item without a reveal ends with it.
- **Screen 2** (an item with a reveal): the meaning and two buttons on the same four columns:
  the first under Unknown, the second under Familiar, Guess and Known. After Guess or Known
  they read Wrong and Right (was the meaning in mind the right one?), after Unknown or Familiar
  New and Recognise (is the word recognised now that its meaning is seen?); either way the tap
  is stored as `unknown` or `known`, next to the first, and never replaces it. The second
  screen takes a tap at once.
- **A new item's first screen** takes no tap for its first 600 ms, nor a tap whose press began
  before it appeared; its buttons look as always meanwhile (`NEW_ITEM_GUARD_MS` in
  `static/quiz_screens.js`; on the owner's phone no deliberate first tap came sooner).
- **Keys 1 to 4** are the four answers on the first screen, left to right. On the second screen
  key 1 is its first button and keys 2, 3 and 4 its second, each under the answer of the same
  key. A key is a tap on its button, so the 600 ms hold for keys too.

`lexicon match-report`, `score`, `explain` and `prepare status` take `--json`. The `FILE` of `score`
may be `-` to read from stdin.

### Study blocks

**One memory per word** (`study/word_memory.py`). Every word whose answer the reader has seen has an
FSRS-7 memory, worked out from the events of all logs in the order of their times, never stored:

- An event is a card answer, a vocabulary quiz answer that ended in the meaning, or a meeting while
  reading; where it comes from plays no part. The grade of an answer (`scheduling/card_memory.py:
  card_grade`): Known then Known is Good, Guess then Known is Hard, everything else is Again; the
  second tap can lower the grade, never raise it. Reading (`study/reading_times.py`): a tap left
  standing is Again, "just checking" is Hard, not tapped is 0.8 of a Good.
- The memory starts at the *first sight* of the answer, from its grade and the learner model's forecast
  from just before it, which holds the word's tests and readings until then
  (`scheduling/knowledge_start.py`). That forecast is the one thing written down, once, when the blocks
  take the event in. A front-only test shows no answer: it is evidence for the learner model and no
  event.
- An event that reaches the server late or an answer that is changed gives the memory that would have
  been there had it been so from the start. Decisions made before it stay. The exception is a reading
  or a test from *before* the first sight that arrives after the forecast was written down: the forecast
  is not made again, so such an event reaches the learner model and not the memory.

A word takes its chance known from its memory once that *counts*, and from the learner model, with all
its evidence, until then (`study/chance_known.py`). A memory counts from its first pass, an answer or
"just checking" graded Good or Hard: from the first sight if that was passed, else from the first pass
on a later study day, since on the day itself the meaning was just shown. When a card is due and what
a review is worth go by the memory from the start. Having a memory plans nothing: only a word the
blocks chose has due times and a share of the coming days.

The Study page (`/study`) opens a block of a length the reader chooses. A block mixes three
actions: *tests* (the front alone, one tap), *teaching* (choosing a word: its first card) and
*reviews*. `src/leveler/app/study_blocks.py` opens one, records the answers and asks
`src/leveler/study/next_item.py`, a pure function, for each next item:

- FSRS-7 decides every showing of a card that was started, between days and within a block, at a
  recall of 0.80 (`study/card_timing.py`).
- The rest of the block goes to new work, the action worth most per second first
  (`study/new_work.py`), with one pick in twenty a test of a word drawn by word frequency instead.
  A card starts only if its showings fit today and on each of the next 21 days, as forecast with the
  reader's own recall (`study/review_load.py`, `study/recall_correction.py`).
- A word with a memory is taught without a test: its first card is the next review of that memory. A word
  without one is tested first, and only if, once failed, it could be taught within the coming week: the
  words that wait are taught in order of value per second, and there is room for so many. When nothing
  is due and nothing new fits, the block ends before its time and the page says why.
- A card is dropped at its eighth lapse, a study day after its first whose first card answer was Again.

The logs are read again before a block opens, when an open one is gone on with and after each answer.
The page first sends the pages read that still wait in the browser, for at most 5 s, and again before
each new try when a block does not open.

**The front** of a test or a card is the bare word or a KRDict phrase that uses it, as the dictionary
gives it, with the word marked; only the word is graded (`study/fronts.py`, `app/word_fronts.py`):

- A phrase can stand on a front when it has two or three eojeol, the word is found in it by analysis
  (it may be inflected, `text/phrase_target.py`), and each of its other content words has a chance
  known of at least 0.8; a word the numbers do not have counts as not known.
- A word whose spelling is another distinct word of the dictionary too (a homonym) always gets a
  phrase when one qualifies. For any other word the bare word is one more front beside the phrases
  that qualify.
- The front is drawn evenly among these, without the last three different fronts shown for the word
  while others are left. A word keeps its front for the study day (4 in the morning to 4 the next), but
  for the next rule, and gets a new draw on another day. A block belongs to the day it started in.
- On a card's first showing the phrases are those of the word's first-listed sense when one
  qualifies, also when the word was tested earlier in the day: the kind of front stays, but a phrase
  of another sense is replaced. So a front can change once in a day, from the test to the card.
  Tests and later showings draw over all senses. The log says whether this rule applied, and if not
  why.
- A phrase the dictionary lists under more than one meaning, of the word or of a homonym, is not used:
  it does not say which is meant.
- With no phrase that qualifies the front is bare, for a homonym too, and the log says so. A word
  that is not the most basic one of its spelling is tested and taught only while a phrase qualifies.

The draw has a stream of its own from the block's seed; the front, its chance, the
chance of the bare word and the reason are in the log with every item and answer.

**The back of a card** shows the dictionary's meaning of the sense its phrase illustrates and under
it, weaker, the first-listed sense when that says something else. When the phrase writes the word
otherwise than the dictionary, the dictionary form stands above the meaning. For a bare front it is the
first-listed sense. Definitions and Examples below give the whole entry. No model is called.

The dictionary has no English for a phrase itself. When the phrase on the front has been translated, its
English stands on the back under the phrase, and the log's `back` holds it as `phrase_english` (null:
none was shown). A command translates what a set of words has not got yet, with the model role
`phrase_translator` (Haiku 5.5, thinking at high effort):

```bash
leveler study translate-phrases --cards --dry-run          # words, phrases, calls, expected cost,
                                                           # the ceiling for a single batch
leveler study translate-phrases --cards --max-cost 1       # batch calls, never over 1 US dollar
```

The sets can be combined: `--cards` (the words with a card), `--seen` (those whose answer the reader has
seen), `--most-frequent N`, `--book BOOK`. The English goes to `glosses/phrase_english.jsonl` of the
private repository, a row for each word and phrase (`app/phrase_english.py`), and a running server shows
new rows without a restart.

All calls go out together as one Anthropic message batch, at half price; it usually ends within an hour,
at the latest after 24. A batch is paid for once it is sent, so it holds only as many calls as the
ceiling allows when each costs the most a call can; the rest follow in further batches, each sized by
what was really spent. Only a whole reply counts, with every phrase of the call answered exactly once.
Any other is asked for, and paid for, once more in the next batch, and none of its answers is used; after
a second one the call's phrases are reported and stay without English until a later run. So do those of a
request that errored or expired, which costs nothing. A model setting whose provider has no batches is
refused.

The command can be stopped while it waits: the next run collects the batch before it sends anything, and
its cost counts against that run's `--max-cost`. What was sent is on disk before it goes
(`glosses/phrase_english/open_batch.json`; do not delete it, it is what keeps a batch from being paid for
twice), so also a batch whose submission got no answer is looked for in the account and collected.
Every raw reply is kept in `glosses/phrase_english/calls/` before it is read, and no whole reply is paid
for again (`app/phrase_translation.py`, `rewrite/paid_batch.py`).

**The page** (`static/study_block.js`, and `static/study_block_flow.js`, tested with Node in
`tests/js`) is told nothing about what an item is for. It shows at most one item beyond what the
server has taken: the item held is shown at the tap, the answer goes out behind it, and an item
answered before the reply to the answer before it came waits ("Saving…" after 0.3 seconds). The next
item is decided ahead up to the end of the block, from the seconds the item on show is expected to
take, so a block can run over its length by the rest of a slow answer and one more item. The end
itself is decided at the last answer, and the page waits for it. Answers, corrections (Back) and
Stop wait in one ordered outbox in localStorage and are sent in order. A send counts as failed when the network fails, the server
answers with an error of its own (5xx), or the whole reply is not there within 20 s; it is sent again
after 1 s, doubling to 15 s, without limit, until the server takes or refuses it. The server takes a
repeated one once. Flags have a queue of their own and hold
nothing back. A block opens only once the outbox is empty; after a reload the page offers to go on
with the open one. Three things do not happen in normal use and take one loud path, a notice that
stays until it is dismissed while the block closes on this page (the server keeps it open to go on
with): an answer, correction or stop the server refuses for good (4xx; kept with the reason in
`refused_study_requests.jsonl` beside the log), an entry another tab sent, and an answer this
browser cannot store. So with two tabs or devices no answer disappears: other taps for a word that
was answered already, or an answer to a block that was ended elsewhere, are refused with that reason.
A Stop from a page that is behind is refused too, and the block stays open for the other one.

The numbers a block is chosen with take some minutes the first time, and seconds after a restart.
They are made in the background, from the start of the server and whenever the home page opens; the
page says so and asks again, also in the middle of a block. No request waits for them, and a
decision that fails is told on the page while the answer before it is kept. When a block ends, the
learner model is fitted again and the numbers are made with it, in the background too.

Everything is logged to `reader/study_blocks.jsonl` in the private repo (the kinds of lines:
`study/state.py`), with the seed and all that each choice was made from; the state is rebuilt from it,
and a changed answer is a new line, never an edit. An item's line is written when it is decided, one
item before it is on screen; the phone's screen times say when it was. Tests and first cards are
evidence for the learner model, read from this log (`study/evidence.py`). The vocabulary quiz leaves out the words the blocks have in hand (a card, waiting to be taught, held back), and every spelling
that several words share: it shows a spelling alone, so nobody could say which word an answer is
about. `/study/settings` sets the minutes a day and the minutes of Korean outside the app; they and the other settings
(`study/settings.py`) are in `reader/study_settings.json`. `/study/checks` shows what the first of
these commands prints:

```bash
uv run leveler study checks           # what was forecast for the blocks, and what came
uv run leveler study fronts           # bare fronts against phrases; tests failed by the phrase's sense
uv run leveler study replay BLOCK_ID  # make the choices of a block again and compare
```

## How a text is scored

The scorer places a rewrite at a level (below, at, above or far above the learner's), so every rule
below is written to close a way of getting high coverage without a good rewrite. Each rule is
documented again where it lives.

1. **Clean up** (`text/names.py`). The text is NFC-normalised (decomposed Hangul
   would otherwise analyse as unknown proper nouns) and zero-width characters
   are removed.
2. **Names** (`text/names.py`). Proper nouns are excluded from coverage (not from the
   expected lookups, step 6) only if they are on the names list passed with
   `--names FILE` (one term per line, `#` starts a comment): the names and
   invented terms of *this* text. Each term is
   matched as a whole string at the start of an eojeol before Kiwi runs and
   forced to one token, so Kiwi cannot split an invented word into real ones
   (숨돌 is not 숨 + 돌) and every occurrence is treated alike. Particles and
   endings may follow it. For a book the list is its term list (docs/glossary.md).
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
6. **Score** (`text/scorer.py`). The learner model gives θ for each unit's word: the chance of
   reading it without a tap (the shared continuous strength model, from the word's own answers and
   reading outcomes where there are any, from the dictionary features for all others). A Hangul
   word with no lexicon match gets the estimate for a word without a rank; θ is 0 for a partial
   match, foreign script, hanja and a matched word with no rank. Coverage
   is the expected number of known content tokens divided by the number of
   content tokens. A name on the list counts in the expected lookups, as one of the text's own
   words, and in no coverage; how often it is opened depends on whether the reader had read the
   text before, which `--read-before yes|no` says (required when the text has such names).
   **With no content tokens coverage is `null`, not 100%.**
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
| Proper nouns *not* on the names list | 구글, 웹툰, 뷁뛇 (Kiwi: NNP) | **counted**, lexicon rank if any, else the model's estimate for a word without a rank | Kiwi tags anything unfamiliar NNP; trusting it let any word leave the count |
| Proper noun + 하다/되다 | 구글하다 | **counted** even if the name is listed | it is a predicate |
| Foreign script (SL), hanja (SH) | epistemology, 學校, TV | **counted as unknown**, never looked up | replacing a hard word with English or hanja must not raise coverage |
| Bound nouns outside the grammatical list | 킬로그램, 발짝, 움큼 | **counted**, looked up | they are vocabulary |
| Partial matches | 불확정성 → 확정 | **counted as unknown** | the reader does not know the derived word from its root |
| Names list terms | 민지, 숨돌 (invented) | not in coverage, listed apart; **counted** in the expected lookups | the text's own names and terms are taught by the text, but they are looked up |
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

`leveler.learner` estimates, for any word, the chance that the learner knows it. Text scoring, the
reader, rewriting, the quiz, the study blocks and the results page use one model, the shared
continuous strength model (`learner/current_strength.py`; [docs/SPEC.md](docs/SPEC.md), section 3).
How a word's earlier uses change the model's reading forecast, those within the last section's length and all those passed
without a lookup or a check, is in
[docs/learner_model_design.md](docs/learner_model_design.md), section 3.

- **Observations** (`learner/observations.py`): an append-only JSONL log, one line per question
  asked (the word, what was pressed, the follow-up that was asked and how it was drawn, any manual
  correction). It lives
  in the private data repository.
- **Features** (`learner/features.py`): ln(frequency rank) plus one-hot KRDict facts (origin, part
  of speech, level, topic; "no entry" is its own category, and a 하다/되다/시키다 word with a noun
  stem borrows the stem's facts).
- **The strength model** (`learner/strength_models.py`): each word has a strength, with its prior
  from the features; quiz answers, tests, first cards and reading outcomes are read off it, and all
  parameters are fitted together. `leveler learner pages` checks its reading forecasts.
- **Item generation** for the quiz: made-up words (`learner/made_up_words.py`, one jamo
  or syllable of a real word changed, in no word list, not readable by Kiwi, and not one jamo away
  from another top-10,000 word) and the item bank (`learner/item_bank.py`: testable words and
  their glosses).
- **Glosses** (`text/lexicon/glosses.py`, meanings only, never ranks): with the private data
  checkout, `data/external/glosses/krdict_glosses.csv`, built from the
  [한국어기초사전 (KRDict)](https://krdict.korean.go.kr) dump of the National Institute
  of Korean Language (CC BY-SA 2.0 KR; provenance and rebuild steps are in the data
  repository's README). It glosses about 85% of the items, at every rank (98% of the
  top 1,000, 79% of ranks 20k-30k). Words whose homographs are equally basic
  (연기 smoke / acting / delay) get no gloss unless `master_words.csv` says which one
  is meant, because a learner who knows the other one would fail the check. Where KRDict
  has nothing, the LLM-generated glosses in `data/external/glosses/master_words.csv` cover
  about 3,000 common words. Without the checkout there are no glosses.
- **Headwords** (`text/lexicon/headword_mapping.py`): `leveler lexicon headwords` matches every
  content-word entry of the KRDict table to the numbered headword of the
  [표준국어대사전 (Standard Korean Dictionary)](https://stdict.korean.go.kr) it sits under, by the
  overlap of the two dictionaries' Korean definitions, the word class and the origin (the module's
  docstring gives the score). It reads the XML files of both dictionaries' full downloads, for
  which it needs a directory each, and writes to `data/external/glosses/`:
  `krdict_standard_headwords.csv` (per entry the key of its headword, the headword and its id, the
  score, the margin over the next best and the reason), `krdict_standard_headwords_unplaced.csv`
  (the rows of every entry no headword was found for) and
  `krdict_standard_headwords_sources.sha256`. No definition is copied. No entry is placed by hand:
  a wrong match is mended in the method or stands. The table is private like the glosses; its
  provenance and the download steps are beside it. Build it again whenever the KRDict table
  changes: the two must have the same entries.
- **Distinct words** (`text/lexicon/words.py`): KRDict entries of one spelling are one distinct
  word, with one memory, exactly when that table gives them the same key, which is their headword:
  오늘 the noun and 오늘 the adverb are one word, 배 "belly", 배 "boat" and 배 "pear" are three.
  There is one exception: a noun and a determiner in -적 that the Standard dictionary does not list
  (16 spellings) get a key of their own as a pair, so they are one word like the pairs it does
  list. Entries of one word class are always different words, and an entry without a key is a word
  of its own. Where only a spelling is known, it stands for the word of its most basic entry (by
  KRDict's learner level, then its order) in the word class asked for. With the KRDict table
  present and this one missing, cut short, or of other entries, everything that loads the lexicon
  stops with an error.

Credit: 한국어기초사전 and 표준국어대사전, 국립국어원 (National Institute of Korean Language),
[CC BY-SA 2.0 KR](https://creativecommons.org/licenses/by-sa/2.0/kr/). Tables made from them are
under the same licence, separately from this code's.

## Rewriting

`leveler rewrite` retells a book section by section at the learner's level with an LLM. Code plans
the vocabulary, checks every attempt and decides the next step; the model only writes. The loop,
the plan and the checks are described in [docs/SPEC.md](docs/SPEC.md), section 5 (Rewriter).
BOOK is the book's slug under the private repository's `books/`.

```bash
leveler rewrite breaks BOOK --max-cost USD    # rate each paragraph break as a stopping point
leveler rewrite sections BOOK                 # split chapters into sections, score against budget
leveler rewrite plan BOOK                     # per section: words to keep, introduce, replace
leveler rewrite run BOOK --max-cost USD       # retell the chapters section by section
leveler rewrite run BOOK --max-cost USD --publish   # ... and write the book the reader reads
leveler prepare check BOOK                    # start the preparation work due now (docs/preparation.md)
leveler prepare retry BOOK                    # try again what stopped for a failure
leveler rewrite meanings BOOK --chapter N --max-cost USD   # the per-word record of a section: what each word is and means
leveler rewrite meanings BOOK --chapter N --remake --kind words --max-cost USD   # development: re-make it, print what changed
leveler rewrite ambiguity BOOK-rewrite --max-cost USD   # is a listed term the name or the word?
leveler rewrite pairs --compare LABEL=RUN_DIR LABEL=RUN_DIR COUNT   # add pairs to the blind page
```

- **Cost:** `sections`, `plan` and `pairs` make no model calls. Every other subcommand does and
  requires `--max-cost`, a ceiling in US dollars (`run` stops before exceeding it).
  A section's own spending is bounded more gently: its passes are a fixed list, and once the
  section has cost `--section-cost` (default 0.30) no further pass starts and the text it has
  is the retelling, so `--max-cost` is only the emergency stop.
- **Models:** every model call belongs to a role. The loop's roles are `rewriter`, `editor`,
  `fact_writer`, `fact_auditor`, `quiz_writer`, `quiz_filter`, `checker` and `answerer`;
  `breaks` has the role `segmenter`, `meanings` has `glosser`, `ambiguity` has `ambiguity`, and
  `books glossary run` has `terms` and `recall`; `study translate-phrases` has
  `phrase_translator`. Every role's default is in one table,
  `DEFAULT_ROLES` in `src/leveler/rewrite/roles.py`; what you change is in
  `reader/step_settings.json` of the private repository, a line each, e.g.
  `{"rewriter.model": "MODEL", "retelling.batching": "never"}`, used by the server's preparation
  and every command from their next start of work. What a change does to work already there (some of
  it is paid for again) is in `src/leveler/rewrite/step_settings.py`. For one command, change a
  setting of a role with `--role ROLE.SETTING=VALUE`, where the setting is `provider`, `model`,
  `effort`, `thinking` or `max_tokens`, e.g.
  `--role rewriter.provider=openrouter --role rewriter.model=MODEL`. A model with no listed price
  (`ANTHROPIC_PRICES` in `providers.py`; OpenRouter bills each reply) is refused before a call, as no
  ceiling would hold for it.
- **Providers** (`src/leveler/rewrite/providers.py`): `anthropic` needs `uv sync --extra anthropic`
  and `ANTHROPIC_API_KEY`; `openrouter` needs `OPENROUTER_API_KEY`; `openai-compatible` talks to a
  `/v1/chat/completions` server (default `http://localhost:11434/v1`) and reads an optional
  `OPENAI_API_KEY`; `fake` is for tests. Only `anthropic` takes many calls as one batch, which
  `study translate-phrases` needs.
- **Preparation and batch calls:** the server (`leveler app --prepare`, within the ceilings of
  `preparation/settings.py`) prepares the wanted books ahead of the reader, part by part, each
  piece of work a detached process that checks the book again when it ends
  (docs/preparation.md): how far ahead each part goes and whether its calls go through the Anthropic Message Batches API (half
  price on every token kind, polled every 10 seconds, no time limit) or directly comes from one
  depth function of each part's time and cost and the reader's pace; the retelling is kept 7
  sections ahead and made directly within 2. A batch waiting when the reader comes close is
  cancelled (not billed if it had not started) and called directly. A failed request is not
  asked again where it failed: nothing paid (the network, 429, 5xx) is tried again when the
  provider answers a free probe, a request possibly paid on a page view of the book inside its
  ceiling, a refused one never by itself. Every piece and every book has a ceiling; reaching one
  is a stop shown on the home page and in `leveler prepare status`.
  Work can be stopped at any moment (a crash, a kill, a reboot, a power cut) and costs nothing
  twice. Files are written whole or appended in one piece (`src/leveler/stored.py`; half a line
  left at the end of a log is set aside in `<log>.incomplete`). Every call's record in
  `calls/<section>.jsonl` carries a digest of its request, and work started again answers the same
  request from the log instead of the model, so it goes on from the call the other one stopped
  at; each batch submitted is noted in `batches.jsonl`, and a batch a stopped process was still
  waiting for is collected by the next (`src/leveler/rewrite/paid.py`). A reused reply counts
  against the same cost ceilings as the call that paid for it.
  Calls logged there carry `"batch": true` when a batch served them. A batch takes about
  70 to 100 seconds whatever its size and batches submitted together take no longer than one, so
  calls that do not depend on each other go out together from threads (each its own one-request
  batch): a section's fact chain and quiz chain (and the quiz's closed-book and open-book answers), the chunk calls of a chapter's meanings, and its word and grammar meanings
  (`rewrite meanings`; the passage carries no cache marker there, as no call could read another's
  cache), and the fact check of each attempt, which runs while the next `ease` is written.
- **Output:** a run is a directory `rewrites/<book>/<timestamp>/` in the private repository, with
  every call (messages, reply, usage, cost) and one record per finished section, which says what
  made it (learner model, code, models, prompts, settings). `run --run-dir` resumes a run,
  `--continue-from` starts a new one from another run's finished sections, and `--publish` writes
  the finished sections as the book the reader shows.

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

The tests use only committed data, and give the same result with and without the private data in
the checkout: their default data folder holds the committed sources alone (`tests/committed_data.py`).
`kiwipiepy` is pinned exactly because a different Kiwi model can change
the scores.

The suite also needs `node` on the path (tested with Node 22.22): the study page's
exchange with the server (`static/study_block_flow.js`) and the reader's question before a book
(`static/reader.js`) are tested in JavaScript (`tests/js`, Node's own test runner, no packages),
run by `tests/test_study_block_page.py` and `tests/test_read_before.py`. Without `node` those tests
fail; they are not skipped.

The tests run in parallel (`pytest-xdist`; `-n auto` is the default in `pyproject.toml`): five
processes, fewer on a small machine, and one process for a single test file
(`pytest_xdist_auto_num_workers` in `tests/conftest.py`). `-n 0` runs everything in one process,
`-n 8` in eight. Several runs may overlap, in one checkout or in several: a test writes only to
folders of its own, and a server thread it starts ends with it.

Every run prints the peak memory of its largest process and fails when that is over the budget in
`tests/conftest.py`, even if all tests pass. The budget is there to catch a leak: a process keeps
one analyser per Kiwi model (`leveler.text.analyser.shared_analyser`; the two models are about
700 MiB), one lexicon table per revision of its file (`leveler.cli.load_lexicon`) and one parsed
KRDict gloss table per revision, and a test or a reader must not load its own copy of any of
these.

On the laptop every test run goes into one systemd slice, `leveler-tests.slice`, which limits all
runs together to 20 GiB of memory and 12 cores. A cap on each run does not protect the machine:
several runs, each under its own, can use up the memory together. A full run needs about 7 GiB, so
two of them and a run of a single file fit. When the runs together need more, the kernel stops a
test process inside the slice: run fewer at once or with fewer workers.

```bash
systemd-run --user --scope -q --slice=leveler-tests.slice uv run --extra anthropic pytest -q
```

The slice is the file `~/.config/systemd/user/leveler-tests.slice` (then `systemctl --user
daemon-reload`):

```ini
[Slice]
MemoryMax=20G
MemorySwapMax=0
CPUQuota=1200%
```

---

Built with the assistance of AI coding agents.
