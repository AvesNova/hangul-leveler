# hangul-leveler

A deterministic scorer for Korean text against one learner's vocabulary. Given
a text and a model of which words the learner knows, it reports what share of
the content words are known (coverage), which words are unknown, and how
coverage changes with vocabulary size. It is the first part of a tool that will
rewrite Korean novels down to a learner's level. Later it will check those
rewrites.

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
`data/user/` (test results, caches) are gitignored. Delete `data/lexicon.csv`
after adding or changing sources so it is rebuilt.

## Commands

```bash
leveler lexicon build                    # merge word lists -> data/lexicon.csv
leveler lexicon match-report             # how many list headwords Kiwi round-trips
leveler lexicon kimchi-from-master       # regenerate data/sources/kimchi_from_master.csv
leveler score FILE --known-rank 5000     # coverage, unknown / out-of-lexicon / proper nouns
leveler fit FILE                         # coverage for N = 500 ... 20000
leveler explain "그는 아침 일찍 일어나서 서울역으로 걸어갔다."
leveler vocabtest serve --host 0.0.0.0   # vocabulary test in a browser (see below)
leveler score FILE --vocabtest           # use the test result instead of --known-rank
```

Every command except `lexicon kimchi-from-master` takes `--json`. `FILE` may be
`-` to read from stdin.

## How a text is scored

1. **Analyse** (`analyser.py`). [Kiwi](https://github.com/bab2min/kiwipiepy) splits
   the text into morphemes. The analyser groups them into *lexical units*, which
   use the same dictionary form as the word lists:
   - verb and adjective stems get 다: `먹/VV` → 먹다.
   - a root followed directly by derivational suffixes becomes one unit with
     several candidate forms, longest first: `공부/NNG 하/XSV` → [공부하다, 공부].
     The same applies to `깨끗/XR 하/XSA`, `사람/NNG 들/XSN` and `잘/MAG 하/XSV`.
   - every other morpheme is its own unit.
2. **Categorise** (`tags.py`). Each unit falls into one category:
   - `content`: nouns, pronouns, numerals, verbs, adjectives, adverbs, determiners, interjections, roots. Counted.
   - `grammar`: particles, endings, affixes, auxiliary verbs (VX), copula, bound nouns. Assumed known in v0.
   - `proper`: NNP. Reported but not counted.
   - `other`: numbers, foreign script, symbols. Ignored.
3. **Look up** (`lexicon/table.py`). Candidates are tried in order. Each candidate
   is looked up as (lemma, POS), then (lemma, no POS), then (lemma, any POS). The
   first match wins. `explain` shows which lookup matched.
4. **Score** (`scorer.py`). A known-word model maps a lexicon entry to P(known).
   v0 uses `RankCutoff(N)`: known iff rank ≤ N. Coverage is the expected number
   of known tokens divided by the number of content tokens. Because it is an
   expected value, a probabilistic model can replace the cutoff without changing
   the arithmetic.

## The lexicon

`lexicon/sources.py` has one small importer per word list, plus a registry
(`SOURCES`). `lexicon/build.py` merges them into one table keyed by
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
leveler vocabtest bank                   # item bank size and sample pseudowords
```

The phone must be on the same Wi-Fi as the computer, and the firewall must allow
the port. There is no login: anyone on the network can open the page while it runs.
The first start runs Kiwi over the lexicon to build the item bank (a few seconds;
cached in `data/user/cache/`).

- **Items** are content words (nouns, verbs and adjectives, adverbs) from the
  lexicon that Kiwi reads back as exactly one unit, shown in dictionary form. No word
  is shown twice, across all sessions. Answers: *Know it*, *Not sure*, *Don't know*;
  only *Know it* counts as known.
- **Selection** (`vocabtest/session.py`): a short sweep from rank 50 to 30,000, then
  mostly words where the current fit gives P between 0.2 and 0.8, with some
  exploration everywhere else.
- **Overclaiming checks**: about 1 item in 6 is a made-up word (a real word with one
  jamo or syllable changed, in no word list and not readable by Kiwi;
  `vocabtest/pseudo.py`). About 1 in 5 *Know it* answers on a word with an English
  gloss is followed by a four-option meaning check.
- **Results**: the raw curve takes every *Know it* at face value. The adjusted curve
  is refitted assuming you say *Know it* to unknown words as often as to made-up ones.
- **Storage**: one append-only JSONL file per session in `data/user/vocabtest/`
  (gitignored). `--vocabtest` on `score`, `fit` and `explain` merges all sessions:
  words you answered count as answered, every other word gets the adjusted curve's P.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

The tests use only committed data. They do not need the gitignored full Kimchi
list. `kiwipiepy` is pinned exactly because a different Kiwi model can change
the scores.
