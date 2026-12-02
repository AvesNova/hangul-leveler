# Data

## `sources/` (committed)

| File | What it is | Origin |
|---|---|---|
| `topik_words.csv` | 5,965 TOPIK/NIKL learner words: `Index\|순위\|단어\|품사\|풀이\|등급`. 순위 = rank in a 2002 NIKL frequency survey (blank for 68 rows), 등급 = A/B/C. Headwords carry homograph numbers (하다01). | Copied from `hangul-toolbox/data/topik_words.csv`. **Exact upstream source still unconfirmed** (the toolbox's DATA.md has the same TODO). |
| `master_words.csv` | hanbox's merged master list (3,810 words): Kimchi rank + TOPIK level/POS + Yonsei volume + English gloss + two example phrases. | Copied from `hangul-toolbox/data/master_words.csv`. The glosses and example phrases are **LLM-generated** and hand-edited; only the `Word` and `Kimchi Rank` columns are used here. |
| `kimchi_from_master.csv` | 3,458 `Rank\|Word` pairs pulled from `master_words.csv` (homograph numbers stripped). Fallback when the full Kimchi list is absent. Many very common words have implausible ranks here (주다 56778, 그리고 36095; the full list has 32 and 45), so with only this file the default rank priority puts TOPIK first. | Generated: `leveler lexicon kimchi-from-master`. |

## `external/` (gitignored, not redistributed)

| File | Used as |
|---|---|
| `kimchi_words.csv` | `kimchi` source when present: 100,000 `Rank\|Word` rows from Kimchi Reader (corpus: YouTube, Netflix subtitles, books, per the site). About 30% of headwords contain hyphens marking morpheme boundaries (교수-님, 소-곱창), almost all below rank 20k. They are stripped on import. |
| `kimchi_community_words.csv` | Optional `kimchi_community` column: 35,102 words that the site's users are learning, in a different order. Not in the default rank priority. |
| `kimchi_grammar.csv`, `kimchi_idioms.csv` | Not used yet. |

## `lexicon.csv` (gitignored, built)

Built by `leveler lexicon build` from whichever source files exist. Its first line,
`# leveler-lexicon {...}`, records the sources, row count and a sha256 fingerprint of
the source files (`src/leveler/text/lexicon/provenance.py`). Every command that reads the
default table builds it if it is missing and rebuilds it when the fingerprint no longer
matches the files on disk.
