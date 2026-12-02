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

Out of the box the lexicon is built from the small lists in `data/sources/`.
A much better frequency source (a 100,000-word rank list) is kept outside this
repository because it is not ours to redistribute. If you have access to the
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
leveler lexicon kimchi-from-master       # regenerate data/sources/kimchi_from_master.csv
leveler names FILE > FILE.names          # propose a names list; edit it by hand
leveler score FILE --known-rank 5000 --names FILE.names   # coverage, unknowns, validity
leveler fit FILE                         # coverage for N = 500 ... 20000
leveler explain "그는 아침 일찍 일어나서 서울역으로 걸어갔다." --names names.txt
leveler vocabtest serve --host 0.0.0.0   # vocabulary test in a browser (see below)
leveler score FILE --vocabtest           # use the test result instead of --known-rank
```

Every command except `lexicon kimchi-from-master` takes `--json`. `FILE` may be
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
6. **Score** (`text/scorer.py`). A known-word model maps a lexicon entry to P(known):
   `RankCutoff(N)` (known iff rank ≤ N) or the vocabulary test's curve. Coverage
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

## Vocabulary test

`--known-rank N` is a guess. `leveler vocabtest` measures it instead: a yes/no
test of single words, chosen adaptively, that fits
P(know | rank) = sigmoid(a · (θ − ln rank)) to your answers.

```bash
leveler vocabtest serve --host 0.0.0.0   # then open the printed http://192.168.x.x:8765/ on your phone
leveler vocabtest results                # 50% rank, known words in the top 30k, false alarms
leveler vocabtest simulate               # how accurate is it after 40 / 80 / 120 / 200 items?
leveler vocabtest bank                   # item bank size, gloss coverage, sample pseudowords
```

The phone must be on the same Wi-Fi as the computer, and the firewall must allow
the port. There is no login: anyone on the network can open the page while it runs.
The first start runs Kiwi over the lexicon to build the item bank (a few seconds;
cached in `data/user/cache/`).

- **Items** are content words (nouns, verbs and adjectives, adverbs) from the
  lexicon that Kiwi reads back as exactly one unit, shown in dictionary form. No word
  is shown twice, across all sessions. Answers: *Know it*, *Not sure*, *Don't know*;
  only *Know it* counts as known.
- **Selection** (`learner/vocabtest/session.py`): a short sweep from rank 50 to 30,000, then
  mostly words where the current fit gives P between 0.2 and 0.8, with some
  exploration everywhere else.
- **Overclaiming checks**: about 1 item in 6 is a made-up word (a real word with one
  jamo or syllable changed, in no word list, not readable by Kiwi, and not one jamo
  away from another top-10,000 word, which would read as a typo of it;
  `learner/vocabtest/pseudo.py`). About 1 in 5 *Know it* answers on a word with an English
  gloss is followed by a four-option meaning check: the gloss and three glosses of
  words of the same POS and similar rank that share no content word with any meaning
  of the word.
- **Glosses** (`text/lexicon/glosses.py`, meanings only, never ranks): with the private data
  checkout, `data/external/glosses/krdict_glosses.csv`, built from the
  [한국어기초사전 (KRDict)](https://krdict.korean.go.kr) dump of the National Institute
  of Korean Language (CC BY-SA 2.0 KR; provenance and rebuild steps are in the data
  repository's README). It glosses about 85% of the items, at every rank (98% of the
  top 1,000, 79% of ranks 20k-30k). Words whose homographs are equally basic
  (연기 smoke / acting / delay) get no gloss unless `master_words.csv` says which one
  is meant, because a learner who knows the other one would fail the check. Without
  the checkout, the LLM-generated glosses in `master_words.csv` cover about 3,000
  common words. Options in one check always come from the same source.
- **Results**: the raw curve takes every *Know it* at face value. The adjusted curve
  is refitted assuming you say *Know it* to unknown words as often as to made-up ones.
  A *Know it* followed by a failed meaning check counts as not known in both.
- **Statistics rules** (`learner/vocabtest/storage.py`): the false-alarm rate is not used
  below 5 pseudoword answers. If more than 40% of them (counted against at least
  5) are *Know it*, the result is marked invalid and `--vocabtest` refuses it.
  The curve needs at least 20 real-word answers. A truncated last line in a
  session log (a crash mid-write) is skipped.
- **Storage**: one append-only JSONL file per session in `data/user/vocabtest/`
  (gitignored). Every answer, and every question before it is shown, is fsynced
  before the server replies, so killing the server (or the machine) loses nothing
  the page showed as accepted: start it again and reload the page, and the session
  continues at the same question, including a pending meaning check. `--vocabtest` on `score`, `fit` and `explain` merges all sessions.
  Every untested word gets the adjusted curve's P. A word answered *Don't know* or
  *Not sure*, or whose meaning check failed, counts as unknown. A word answered
  *Know it* counts as known if its meaning check passed or the false-alarm rate is
  below 5%; otherwise it gets P(known | said *Know it*) =
  curve / (rate + (1 − rate) · curve).
- **Theme**: the page follows the system's light or dark mode; the button at the
  top right of every screen switches between auto, light and dark, and the choice is
  remembered in that browser.

## Rewriting (v0, experimental)

`leveler rewrite` asks an LLM to rewrite a text chunk by chunk and checks every
attempt with the scorer. It exists to answer: how close does prompting alone get,
at which model tier, and how much does scorer feedback help?

```bash
leveler rewrite plan FILE --known-rank 3000                  # chunks + plans, no model calls
leveler rewrite plan FILE --known-rank 3000 --prompt plan    # ... and the exact prompts
leveler rewrite run FILE --provider anthropic --model claude-sonnet-5-5 \
    --condition feedback --known-rank 3000 --label sonnet-fb
leveler rewrite run FILE --provider openai-compatible --base-url http://localhost:11434/v1 \
    --model qwen3:14b --condition plan --known-rank 3000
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

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

The tests use only committed data. They do not need the gitignored full Kimchi
list. `kiwipiepy` is pinned exactly because a different Kiwi model can change
the scores.

---

Built with the assistance of AI coding agents.
