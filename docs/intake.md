# Adding a book

Adding a book is one function, `leveler.books.intake.add_book`, and one thin command over it:

    leveler books add BOOK.epub --book-language ko --reading-language ko --explaining-language en
    leveler books status SLUG

It does everything that needs no model, for the whole book, at once, and never calls a model.
Nobody is asked anything and nobody checks the result: what a rule of the code cannot do is
refused with a reason, and a refused book leaves nothing behind. What costs money (the term
list, the retelling) is made afterwards, a chapter at a time (docs/glossary.md).

## What it does

1. **Languages.** The language the book is written in, the one it is read in and the one words
   are explained in are three inputs, stored with the book. One combination is accepted today
   (`SUPPORTED_LANGUAGES`: book `ko`, reading `ko`, explaining `en`); any other is refused.
   The command has no default for them.
2. **Text.** An epub is converted (`epub.py`: chapters in spine order, images as image blocks,
   scene breaks as `* * *`, footnotes taken out into `notes.md`); a Markdown file is cleaned the
   same way (`blocks.clean_markdown`). Footnote numbers left on words without markup are taken
   out too (`footnote_numbers.py`: a run 1, 2, 3... through a chapter, each on another word); any
   other word with a number is listed in the quality check. The original is kept beside the text (`book.epub`, or
   `source.md`), because the conversion rules may change.
3. **Chapters** (`chapters.py`). The chapters the source marks with headings, repaired by two
   rules; each chapter records how it was found.
   - *Number paragraphs.* Some books mark a part's chapters only with a paragraph that is a bare
     number (`6`, `-1-`). A heading chapter is such a part when paragraphs of one number style
     count upwards by one through it, the first stands before any text of the chapter (images
     may come first), there are two or more (or one that continues the count of the part
     before), and the pieces between them are chapter-sized (median at least 500 eojeol). Each
     number then starts a chapter `<part title> – <n>`. This was a per-book script a person ran
     with the pattern typed (`number_chapters.py`); it is a rule now, and numbered sub-sections
     of a short story (a few dozen to a few hundred eojeol) are left alone.
   - *Stretches too long to be a chapter.* A book whose chapters cannot be found is not
     refused. A chapter longer than 12,000 eojeol (a whole book under one heading, a part with
     no numbers) is cut into pieces of about 4,000 eojeol: at the author's scene break nearest
     each even cut point when one lies within half a piece of it, else at the nearest paragraph
     boundary. The pieces are named `<title> – <n>`. On the nine novels stored on 2026-12-25 the
     longest real chapter is 9,554 eojeol, the median chapters 1,700 to 6,100, and the shortest
     part that was no chapter 14,639.
4. **Quality check** (`quality_check.py`), with the reader's analyser (`READER_MODEL`), stored
   in the record and acted on: a text that fails is refused. It judges only what can be judged
   before a term list exists: markup left in the text, the share of Latin-script tokens (limit 1
   percent of content tokens), and a gross share of content tokens that match no dictionary
   entry (limit 25 percent). The unmatched share itself is stored and not judged more finely:
   every name is unmatched until the list is made, and whether names are explained is judged
   chapter by chapter then (docs/glossary.md, "Acceptance through a chapter"). On the fourteen
   source books stored on 2026-12-25 the unmatched share is 0.1 to 8.3 percent of content
   tokens and the Latin-script share 0 to 0.4 percent, so both limits are tripwires far above
   anything seen. One stored book, converted before the cleaning rules, still holds markup in
   its text (18 tags); it would be refused today, and its record says so.
5. **Record.** `books/<slug>/book.json` (`BookRecord`): title, languages, the kept original and
   its hash, the hash of the stored text, the chapter list (title, length in eojeol, how found),
   the number of footnotes and the quality check's numbers. It holds what is the same for every
   reader of the text; nothing about a reader is stored with a book. Whole-book word counts are
   not in it: they depend on the term list (a name is not a word) and are counted when the
   retelling is planned.

The book is written into `books/.adding-<slug>` and renamed when complete, so a half-made book is
never listed. The slug is the file's name in lowercase ASCII words; a name with none gives
`book-` and the start of the text's hash; a taken name gets a number (`--slug` names it).

## Refusals

`add_book` raises `BookRefused` with a reason (`Refusal`) and a sentence:

| Reason | When |
|---|---|
| `unsupported languages` | any combination but the supported one |
| `unsupported file` | neither `.epub` nor `.md` (a text file of a whole series, a PDF) |
| `unreadable file` | missing, damaged, not an epub inside, not UTF-8 |
| `copy protected` | the epub is DRM-encrypted |
| `no text` | images only, or nothing the analyser reads as words |
| `markup left` | HTML is left in the converted text |
| `not the book language` | Latin-script or unmatched tokens above the limits |
| `invalid slug`, `slug taken` | a `--slug` that is no folder name, or is in use |
| `same text already added` | another source book holds exactly this text |

**The same book again.** A text that is already a book's text is refused with the slugs that
hold it (`BookRefused.same_text_as`), which is what a screen needs to warn. Called again with
`separate_copy=True` (`--separate-copy`) the book is added as a book of its own, and its record
names the books that held the text. Nothing is shared between the copies. The comparison is of
the stored text, so the same novel from another edition or file is another text.

## What is not here

A screen to upload a book, starting the first paid step, states of a book's parts, and cost
records across the pipeline are later work. Splitting one file that holds a whole series into
books was done by a per-series script; there is no rule for it, and such a file is refused
(`unsupported file`).
