# Data

## `sources/` (committed)

| File | What it is | Origin |
|---|---|---|
| `topik_words.csv` | 5,965 TOPIK/NIKL learner words: `Index\|순위\|단어\|품사\|풀이\|등급`. 순위 = rank in a 2002 NIKL frequency survey (blank for 68 rows), 등급 = A/B/C. Headwords carry homograph numbers (하다01). | Copied from `hangul-toolbox/data/topik_words.csv`. **Exact upstream source still unconfirmed** (the toolbox's DATA.md has the same TODO). |

## `external/` (gitignored, not redistributed)

| File | Used as |
|---|---|
| `kimchi_words.csv` | `kimchi` source when present (without it, ranks come from TOPIK alone): 100,000 `Rank\|Word` rows from Kimchi Reader (corpus: YouTube, Netflix subtitles, books, per the site). About 30% of headwords contain hyphens marking morpheme boundaries (교수-님, 소-곱창), almost all below rank 20k. They are stripped on import. |
| `glosses/krdict_glosses.csv` | Meanings, word classes and learner levels: one row per sense of 한국어기초사전 (KRDict, 국립국어원, CC BY-SA 2.0 KR), whose entry ids name the distinct words. |
| `glosses/krdict_standard_headwords.csv` | Which numbered headword of 표준국어대사전 (Standard Korean Dictionary, 국립국어원, CC BY-SA 2.0 KR) each KRDict entry sits under. It decides which entries of one spelling are one distinct word. Built by `leveler lexicon headwords`; required wherever `krdict_glosses.csv` is present. |
| `glosses/master_words.csv` | Fallback English glosses where KRDict has none: hanbox's merged master list (3,810 words), whose glosses and example phrases are LLM-generated and hand-edited. It also carries Kimchi ranks, so it lives only in the private repo. |
| `kimchi_community_words.csv` | Optional `kimchi_community` column: 35,102 words that the site's users are learning, in a different order. Not in the default rank priority. |
| `kimchi_grammar.csv`, `kimchi_idioms.csv` | Not used yet. |

## `lexicon.csv` (gitignored, built)

Built by `leveler lexicon build` from whichever source files exist. Its first line,
`# leveler-lexicon {...}`, records the sources, row count and a sha256 fingerprint of
the source files (`src/leveler/text/lexicon/provenance.py`). Every command that reads the
default table builds it if it is missing and rebuilds it when the fingerprint no longer
matches the files on disk.
