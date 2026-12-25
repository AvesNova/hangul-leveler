# Preparing a book for its reader

After a book is added (docs/intake.md), what costs money is made piece by piece while the reader
reads. This page says what the pieces are, how their state is known, when a section is offered,
and where every paid call is recorded. What decides the next piece of work and how far ahead is
not built yet.

## Parts

`preparation/parts.py`. Two parts belong to a chapter of the source book, four to a section of
the text the reader reads:

| Part | Of | Needs | Done when |
|---|---|---|---|
| `term_list` | chapter | the book | the active list (`glossary/active`) reaches the chapter |
| `breaks` | chapter | the book | `breaks/chNN.json` rates the chapter's present paragraphs |
| `questions` | section | term list, breaks | `rewrites/<book>/reading/prepared/<id>.json` was made with the writer's present fingerprint, or the section is published |
| `retelling` | section | term list, breaks, questions, the section before | the section is in `rewrite.json`; skipped by design for a book read as written |
| `ambiguity` | section | term list, retelling | a record of the section in the rewritten book's `glossary/ambiguity.jsonl` made with the active list, or its per-word record; skipped for a book with no term list |
| `record` | section | ambiguity | the per-word record of the section's present text (`books/word_record.py`); one made without a model says so |

## States

`preparation/states.py` works every state out from what is stored, so it cannot go stale:
`done`; `running` (a process holds the lock of the work: the writer's lock for a retelling, the
meanings lock for ambiguity answers and records, `rewrite/ahead.py`); `failed` with a reason;
`skipped` by design; `waiting` for a prerequisite; `not_started`. The rows of a retold book are
its published sections, the sections prepared ahead with the present fingerprint, and the next
section when its preparation failed after the book was last published; sections not yet cut
from their chapter have no row, and the chapter parts are counted per chapter. A book read as
written is not prepared by this pipeline yet: the status says so, and that every chapter is
offered, as the app offers it (`states.offered_sections`, one rule for both).

    leveler prepare status SLUG [--json]     # the same as GET /preparation/SLUG

**Outcomes.** A failure is the one state no artefact shows. The writer appends it to
`rewrites/<book>/outcomes.jsonl` (time, book, part, section id or source chapter, `failed` or
`made_without_model`, reason): the break ratings, the next section's questions, the retelling, the ambiguity answers
and the record. A part whose artefact exists is done whatever that file says.

## Ready

A section is offered to the reader, listed, served, counted as what follows, and offers card
words, only when the parts the reader needs (`READER_NEEDS`: its text, retold or as written, and
its per-word record) are done, and every section before it is ready
(`states.ready_prefix`; `Reader.ready_sections`). A section published while its record is
being written, or whose record failed, is "not written yet" to the page. The cards already
offered words only from sections with a record (`assign_sections`); that check is unchanged.

A book whose sections are not ready again keeps the reader's place: it stays listed, and a
position beyond the ready sections is kept (the page says the next section is not ready yet).

**Never kept from reading for good.** The meanings catch-up of every writer makes the records
the ready rule finds missing, by the same test (`states.sections_lacking_record`: no record of
the section's present text, in reading order from the first section not ready), so a record left
stale by a mend whose remaking failed is made again. When a section's record cannot be had from
the model (its cost limit was reached, the provider refused the request for good, or the reply
was cut off), it is made without one (`meanings.record_without_model`: the code's analysis, each
word the most basic one of its spelling), noted as `made_without_model` with the reason, and
shown as "record made without a model"; the section is then ready. Ambiguity answers that cannot
be had leave the records to be made without them. A network error or an outage is tried again
by a later writer.

**Stale at once is a code change.** Records are stored under the version of their text
(`blocks.section_version`); tests pin the version of a fixed text and of a published section, so
a change that would make every record stale fails the suite and needs a stored-format
conversion. Until per-part ceilings exist, one catch-up makes at most `CATCH_UP_CHAPTERS` (3)
records by paid calls; stale records beyond those are made without a model at once, and said so.

Not changed yet: a book read as written still offers every chapter, and the write-ahead still
counts published sections when it decides whether to write the next one, so its depth is the
same.

## The ledger

Every paid call goes through one function (`rewrite/paid.py` `paid_call`), whichever pass makes
it: the rewrite loop's `Calls`, and the term list's, recall check's and ambiguity pass's
attempts. As soon as a reply is in hand its full record is appended to its directory's
`calls.jsonl` (with `prompts/`), and a batch it submits is noted in `batches.jsonl`, so a process
stopped at any moment loses no paid reply: inside `reusing_paid_work` the next process is
answered from the log and collects owed batches. Then one line goes to the book's ledger,
`rewrites/<book>/ledger.jsonl` (`preparation/ledger.py`): book, part, label, role, model, tokens,
cost, batch or direct, queued, started, finished, the raw log and the request id. Booking is
exactly-once: a reused reply is not booked again, unless its request id (or, without one, its
log, label and start) is not in the ledger, as when a process stopped between the call log and
the ledger; then it is booked by the process that reuses it. Typed experiments are booked as
`experiment`.

Known and left as is: the reuse digest of a glossary attempt covers its provider, model, prompts
and schema, not its effort or output limit, so a run started again with only those changed
reuses the earlier replies.

Data format 8 seeded each book's ledger from the logs written before it (queued is null there).
