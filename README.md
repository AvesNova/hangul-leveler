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
leveler lexicon headwords STANDARD KRDICT   # which Standard dictionary headword each entry is
leveler names FILE > FILE.names          # propose a names list; edit it by hand
leveler score FILE --names FILE.names    # coverage, lookups (all, and first-time only), unknowns, validity
leveler books add BOOK.epub --book-language ko --reading-language ko --explaining-language en --reading retold
                                         # add a book (epub or Markdown): text, chapters, quality check, record; no model call (docs/intake.md)
leveler books wanted SLUG yes|no         # whether the server prepares the book without being asked
leveler books status SLUG                # what intake recorded, and how far the book's term list reaches
leveler prepare status SLUG              # the state of every part of every section; no model call (docs/preparation.md)
leveler books glossary run SLUG --through-chapter 2   # make or extend the term list by chapters (docs/glossary.md)
leveler explain "그는 아침 일찍 일어나서 서울역으로 걸어갔다." --names names.txt
leveler learner check --report PATH      # the model's checks: held-out words, later answers, calibration
leveler app                              # the web app on http://127.0.0.1:8765
```

`score`, `explain`, `rewrite` and `learner check` need a learner model, fitted to the observation
log `data/external/learner/observations.jsonl` (private data repository) and the KRDict facts in
`data/external/glosses/`; the model behind `score`, `explain` and `rewrite` also uses the reading
log. A fit takes a few seconds and is cached in `data/user/cache/`; it is refitted automatically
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
number of your choice) and results (estimate with its 90% range, answer
counts, θ by rank, answers by rank band, out-of-fold calibration; tap near a dot to see its word). Pages
and charts follow the phone's light or dark setting. The installed app stays
upright when the phone is turned (the manifest's `orientation`); a page in a browser tab turns
with the phone. In the reader, pressing and holding a word and then dragging highlights a
passage to flag as odd or wrong; after the finger is lifted, a tap on another word moves the end
of the highlight to it, and a note can be added. Flags go to
`reader/passage_flags.jsonl` in the private repository, each with its text and paragraph.

What a quiz asks is set in `src/leveler/learner/quiz_types.py` (draw, follow-up paths and their
probabilities). The server plans a session once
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
(`static/quiz_screens.js`, markup in `templates/item_screens.html`), Back button and the item
flag (`item_flag` lines, notes for the developers only) included. Under the meaning the card has
two closed sections, Definitions and Examples (KRDict's senses with English definitions, and its
short example phrases), to check a word; opening one is only noted in the item's screen timeline.
Everything is logged to `reader/word_lanes.jsonl` in the private repo, from which the server's
state is rebuilt; a changed answer is a new `answer_correction` line, never an edit.

Each section has 6 tracked words per lane (`words_per_lane`). A block after section N assigns the
words of every written section from N+1 up to N + 1 + the longest lead (7 sections ahead in
steady state, which is how far ahead the book is kept written: `ahead(retelling)` in
`src/leveler/preparation/depth.py`, derived from the lane settings), so a word's first card can be
shown well before its section. A lane B or C word's first card comes either after its section
(first shown in the block after the section is read; chance `first_card_after_probability`, 0.2)
or with a lead L from `lead_sections` (0, 2, 4, 6): first shown in the block before section T - L
is read, T being the word's section; L = 0 is the block right before it. The lead is drawn
uniformly among those the section's distance allows, and the draw and its probability are logged
(`first_card`, `lead_sections`, `first_card_probability`). A lane A card (its word is not in the
text) may start in the block before its assigned section. The point is to compare how likely the
gloss is to be opened at a meeting when the word's card is in different states. So that the
meeting is the word's section's own, a section assigned with `sections_before` > 0 leaves out
of its in-text candidates every word that also occurs in the sections read before it
(`occurs_in_a_section_read_before` in `in_text_excluded`).

When the reader reaches the end of the written text, the next section's assignment is skipped
(`assignment_skipped`, reason `section_not_written_yet`) and the page says that the next section
is not written yet, then that it is ready; going on from there opens a second block for the
section just read: it assigns the new section's words and shows the cards that fell due in the
wait. Sections further ahead that are not written yet are left for a later block. A written
section whose text has no per-word record yet offers no words either: which distinct word a
position is, is settled by the record, and a card of the word code alone reads there could
never meet its word. It is skipped the same way (reason `section_has_no_word_record`) and
assigned by a later block once the record is written. A section the
reader had already opened, or the one just read, has `sections_before` null: no lead is possible
and its lane B and C words get the `after` first card.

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
  before it appeared, and its buttons look inactive meanwhile (`NEW_ITEM_GUARD_MS` in
  `static/quiz_screens.js`; on the owner's phone no deliberate first tap came sooner).

Whether an item has a reveal is decided by the server before the answer and logged
(`with_reveal`). The page is told nothing else about an item: never the lane, the lead,
or whether it is a card, a probe or an extra item.

- **A card** (lanes A, B and C) always has a reveal, and every finished showing of it is an
  FSRS review, the word's first showing included. The grade (`lanes/memory.py: card_grade`):
  Known then Known is Good, Guess then Known is Hard, everything else is Again; the second
  tap can lower the grade, never raise it.
- **The back of a card** shows the meaning the reader is about to meet
  (`src/leveler/app/card_back.py`): the meaning in context stored for the word's next use in
  the reading after the block and the written sections after it (the per-word record of those
  sections holds it, `books/word_record.py`; no model is called for a card). A card is of one
  distinct word: a use of another word with the same spelling is not its use. The popup reads
  the same record, so the card and a tap on the page show the same text. When a later use
  ahead has a clearly different meaning (the two share no word), the first such meaning
  follows after a semicolon: two at most. A word with no stored meaning for
  any use ahead (its uses are all behind the reader, or the meanings of the sections ahead are
  missing) shows the meaning the book used last: the stored meaning of its latest use behind
  the reader that has one, and that one alone, so a card reviewed after the word's last use
  still says what the book said. Only a word with no stored meaning for any use in the written
  text (a word that is not in the book, missing meanings) shows its dictionary meaning, the
  `gloss` of its assignment, as every card did before 2026-12-25. One rule for every lane.
  The card's `item_shown` line keeps what was shown: `card_back` holds the text (`meaning`),
  its `source` (`meaning_in_context`: of coming uses; `meaning_in_context_of_last_use`;
  `dictionary`), why it is not a coming use's (`fallback`: `no_coming_use` or
  `no_stored_meaning`, null for a coming use's), the uses the text came from, where the coming
  uses were looked for and how many there were. With a meaning from the text on show, the
  dictionary meaning is the first line of the card's Definitions section.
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
A card that a repair (`card_repair`) started again as a new one writes none either: only a word's
first finished card ever is such an answer.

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

In lane C one meeting with the word while reading is one review of its card
(`src/leveler/lanes/reading_reviews.py`). A meeting is one unit of the text that is the card's
distinct word, read for the first time, exactly as the learner model counts them, and the reader's
last mark on it says how it went, as the learner model reads the same marks: not tapped, or the
tap undone as a misclick, is Good; "just checking" is Hard; a tap that was left standing (the
meaning was needed) is Again. However often the word is opened on that occurrence, it is one
review, timed at the first tap after the last undo (an untapped word at an estimated time). A
meeting is reviewed once, when the next block starts; a mark made on it after that reaches the
learner model only.

A card whose word, meaning or reviews turn out to be wrong is put right by a `card_repair` line in
the log, never by editing old lines (`src/leveler/lanes/state.py`): it gives the distinct word the
card stands for (`word_after`), its dictionary meaning, its memory computed again from the reviews
that really were of that word (null: the card starts again as a new one), and whether the card is
closed for good; it names the lines whose reviews were left out and why. The app writes no such
line itself, and an answer given before a repair can no longer be corrected. Data format 11 added
this line.

An `assignment` line can hold `words_joined`: the tracked words that turned out to be the same
distinct word as another tracked one when data format 12 changed which dictionary entries are one
word, and that had no line but their assignment. Each is the word's row as it stood in `words`,
plus `entry` (its identity as it was) and `joined_to` (the tracked word that was kept, the one
dealt first). They are no longer tracked: nothing reads the key, and the identities in `word` and
`entry` name an entry that is not the first of its word, on purpose. The app never writes it.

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

The page holds one item ahead, so the next item appears at the tap with no wait for the
server (from 2026-12-26; `block.py`, "One item ahead"). Each item is decided when the answer to
the item two before it arrives (the first two when the block starts), while the item before it
is still on show, unanswered; the item on show counts as a showing for spacing. After a probe
item or an extra item on show the rule above decides. After a card on show it decides too when
another card is showable (step 1); when none is, the item ahead is drawn whatever the card's
answer turns out to be: a card that is better early, let through by spacing and not due within
the minute, uniformly (`better_early_ahead`); else a due probe item, uniformly
(`spacer_ahead`); else an extra item (`extra_ahead`). A probe item that is not due yet is never
drawn. When no extra item can be had either, the item after the card is decided at its answer
and the page waits.

The end of a block is never decided ahead: when the rule gives nothing after the item on show,
nothing is sent after it, and the page waits for the reply to its answer. At that answer the
rule decides again, so a card that fell due or became better early while the item was on screen
is still shown in the block. A block whose last item is a card so ends with one filler after it.

On the page (`static/word_block_flow.js`, tested with Node in `tests/js`) the answer is sent in
the background. The page shows at most one item beyond what the server has taken: an item
answered before the reply to the answer before it came waits, its button marked and "Saving…"
shown after 0.3 seconds, and meanwhile two answers can be stored unsent. Answers, corrections
and "Later" wait in one ordered outbox in localStorage (the real reader and the dev view each
have their own), kept by id so that two tabs keep each other's entries, and are sent in order,
again after 1 s, doubling to 15 s, without limit, until the server takes them; the server takes
a repeated one once. Flags have a queue of their own and never hold anything back. Once a send
has failed, the panel says "The server cannot be reached. Trying again…" and offers "Go on
reading" (Later), inside a block as while one opens, until a send succeeds. "Later" closes the
block at once and is sent behind what waits. A block opens only once the outbox is empty. So an
entry that keeps failing with a server error (5xx) holds every entry behind it, and every block
after it needs "Go on reading", until the server is fixed; it is never dropped.

Three things do not happen in normal use and take one loud path: a notice that stays at the
top of the page (over a later panel too) until OK dismisses it, and the block stops on this
page without its end. Reading goes on and the block is not asked for again. The server still
has it open: opening the same section's block again (a reload at its end) takes it up at the
item the server has on show, which can be one whose answer the server refused (it was not
saved) but never one whose answer it took; the next block that opens ends it as another block
started, and what was left in it stays due. One of the three is
an answer, correction or Later the server refuses for good (4xx): the page drops it, the server
keeps it in `refused_word_block_requests.jsonl` beside the word-lanes log with the reason (a
malformed request is refused before it reaches the block, and only the server's console says
why), and the entries behind it are still sent in order, each handled the same way. An error
once the request has been recorded is a server error (500), not a refusal. Another is an answer
or correction this page waits on that another tab sent, while this page is not sending it
itself: the notice says the cards were continued elsewhere. The last is an answer this browser
cannot store (storage is the only copy of what waits): it is not shown as answered and the
notice says so. A flag the server refuses is let go.

An extra item is a word that is not tracked, drawn uniformly from the quiz-bank words that
occur nowhere in the book and were never an extra item, and shown like any item (for three in
ten with the reveal). Its answer
is ordinary vocabulary-quiz evidence (source `word-block-extra/...`), it touches no tracked
word, and its word is never assigned to a lane later. A block shows as many as its waits
take; only when no word can be drawn (the pool is empty, or there is no learner model to list
it with) is a waiting card left for after the reading.

Each `item_shown` line is written when the item is decided and sent to the page (from
2026-12-26: at the answer to the item two before it, so its time, the state's
`Showing.shown_at`, is one item earlier than the item appears, and the line comes before the
answer to the item before it); when it was on screen is in its answer's screen times, from the
phone. It says why the item was shown (`new`, `due`, `better_early`, `probe`, `spacer`,
`extra`, `better_early_ahead`, `spacer_ahead`, `extra_ahead`), at which step, how many items of each kind the decision saw, the card's
due time and its recall now and at its next opportunity, and for an extra item the draw of its
word; each `block_end` line lists the cards not shown again, each with its reason
(`due_after_return`, `closer_after_reading`, `spacing`, `no_spacer_before_due`, `leech`; `cap`
in blocks from the time a card was shown three times at most), its showings and failures in the
block, and the same numbers. Its `showings` counts the items the server knows were put on
screen: up to the item the reader left on ("Later"), or the item on show when another block
started. An item held ahead then was not shown, and the state drops it from the block
(`Showing.withdrawn`), so it counts as no showing anywhere, the lead-time analysis included;
a withdrawn extra item's word stays free to be drawn or assigned. An item held ahead that the
page did show while the answer before it never reached the server also counts as not shown;
and a block the server opened while the reader went on reading (the opening request was still
under way) counts its first item as shown when the next block replaces it.

Every command takes `--json`. `FILE` may be
`-` to read from stdin.

## How a text is scored

The scorer places a rewrite at a level (below, at, above or far above the learner's) and may
become an RL reward, so every rule below is written to close a way of getting high coverage
without a good rewrite. Each rule is documented again where it lives.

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
6. **Score** (`text/scorer.py`). The learner model gives θ for each unit's word: the chance of
   reading it without a tap (the shared continuous strength model, from the word's own answers and
   reading outcomes where there are any, from the dictionary features for all others). A Hangul
   word with no lexicon match gets the estimate for a word without a rank; θ is 0 for a partial
   match, foreign script, hanja and a matched word with no rank. Coverage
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
| Proper nouns *not* on the names list | 구글, 웹툰, 뷁뛇 (Kiwi: NNP) | **counted**, lexicon rank if any, else the model's estimate for a word without a rank | Kiwi tags anything unfamiliar NNP; trusting it let any word leave the count |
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

`leveler.learner` estimates θ, the chance the learner recalls word w, for any word. Text scoring,
the reader and rewriting use the shared continuous strength model
(`learner/current_strength.py`); the three-class quiz model described below serves the results page
and `leveler learner check` ([docs/SPEC.md](docs/SPEC.md), section 3).

- **Observations** (`learner/observations.py`): an append-only JSONL log, one line per question
  asked (the word, what was pressed, the follow-up that was asked and how it was drawn, any manual
  correction). It lives
  in the private data repository.
- **Features** (`learner/features.py`): ln(frequency rank) plus one-hot KRDict facts (origin, part
  of speech, level, topic; "no entry" is its own category, and a 하다/되다/시키다 word with a noun
  stem borrows the stem's facts).
- **Three classes** (`learner/class_model.py`): each word is unknown, learning or known. The
  features give the class probabilities (an ordered logit); every answer (first tap, self-grade)
  is evidence with its own probabilities per class, estimated by EM, and
  made-up words (always unknown) anchor the guessing rates. θ is the chance of a "knew"
  self-grade, averaged over the word's class probabilities. The model is fitted to the quiz
  answers (a real word's answers after the first one that showed its meaning are left out), and
  `leveler learner check` scores it on held-out words (`learner/model_checks.py`).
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

The live shared continuous learner uses quiz answers and completed reading encounters. Reader
chapter data includes the expected number of lookups and rates by paragraph. Text scoring and
rewrite plans use the reading forecast. General quiz selection uses the bare-quiz forecast and
its uncertainty. The results page retains the three-class quiz baseline diagnostics.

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
leveler rewrite quiz-filter RUN_DIR --max-cost USD      # rerun the closed-book quiz filter
leveler rewrite pairs --compare LABEL=RUN_DIR LABEL=RUN_DIR COUNT   # add pairs to the blind page
```

- **Cost:** `sections`, `plan` and `pairs` make no model calls. Every other subcommand does and
  requires `--max-cost`, a ceiling in US dollars (`run` stops before exceeding it).
  A section's own spending is bounded more gently: its passes are a fixed list, and once the
  section has cost `--section-cost` (default 0.30) no further pass starts and the text it has
  is the retelling, so `--max-cost` is only the emergency stop.
- **Models:** every model call belongs to a role. The loop's roles are `rewriter`, `editor`,
  `fact_writer`, `fact_auditor`, `quiz_writer`, `quiz_filter`, `checker` and `answerer`
  (defaults in `src/leveler/rewrite/roles.py`); `breaks` has the role `segmenter`, `meanings` has `glosser`
  and `ambiguity` has `ambiguity`. Change one setting of a role with
  `--role ROLE.SETTING=VALUE`, where the setting is `provider`, `model`, `effort`, `thinking` or
  `max_tokens`, e.g. `--role rewriter.provider=openrouter --role rewriter.model=MODEL`.
- **Providers** (`src/leveler/rewrite/providers.py`): `anthropic` needs `uv sync --extra anthropic`
  and `ANTHROPIC_API_KEY`; `openrouter` needs `OPENROUTER_API_KEY`; `openai-compatible` talks to a
  `/v1/chat/completions` server (default `http://localhost:11434/v1`) and reads an optional
  `OPENAI_API_KEY`; `fake` is for tests.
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
  `calls.jsonl` carries a digest of its request, and work started again answers the same
  request from the log instead of the model, so it goes on from the call the other one stopped
  at; each batch submitted is noted in `batches.jsonl`, and a batch a stopped process was still
  waiting for is collected by the next (`src/leveler/rewrite/paid.py`). A reused reply counts
  against the same cost ceilings as the call that paid for it.
  Calls logged in `calls.jsonl` carry `"batch": true` when a batch served them. A batch takes about
  70 to 100 seconds whatever its size and batches submitted together take no longer than one, so
  calls that do not depend on each other go out together from threads (each its own one-request
  batch): a section's fact chain and quiz chain (and the quiz's closed-book and open-book answers), the chunk calls of a chapter's meanings, and its word and grammar meanings
  (`rewrite meanings`; the passage carries no cache marker there, as no call could read another's
  cache), and the fact check of each attempt, which runs while the next `ease` is written.
- **Output:** a run is a directory `rewrites/<book>/<timestamp>/` in the private repository, with
  every call (messages, reply, usage, cost) and one record per finished section. `run --run-dir`
  resumes a run, `--continue-from` starts a new one from another run's finished sections, and
  `--publish` writes the finished sections as the book the reader shows.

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

The suite also needs `node` on the path (tested with Node 22.22): the word block page's
exchange with the server (`static/word_block_flow.js`) is tested in JavaScript
(`tests/js`, Node's own test runner, no packages), run by `tests/test_word_block_page.py`.
Without `node` that test fails; it is not skipped.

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
