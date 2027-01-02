# Preparing a book for its reader

After a book is added (docs/intake.md), what costs money is made piece by piece while the reader
reads. This page says what the pieces are, how their state is known, what starts them, how far
ahead and by which route, what a failure does, and where every paid call is recorded.

## Parts

`preparation/parts.py`. Three parts belong to a chapter of the source book, four to a section
of the text the reader reads:

| Part | Of | Needs | Done when |
|---|---|---|---|
| `term_list` | chapter | the book | the active list (`glossary/active`) reaches the chapter and was made from the book's present text |
| `breaks` | chapter | the book | `breaks/chNN.json` rates the chapter's present paragraphs |
| `chapter_quiz` | chapter | term list, breaks | `chapter_quizzes/chNN.json` holds the quiz of the chapter's present text, whatever settings it was made with |
| `questions` | section | term list, breaks | `rewrites/<book>/reading/prepared/<id>.json` was made with the writer's present fingerprint, or the section is published |
| `retelling` | section | term list, breaks, questions, the section before; the chapter's last section also its chapter quiz (or its stop) | the section is in `rewrite.json` |
| `ambiguity` | section | term list, retelling | a record of the section in the rewritten book's `glossary/ambiguity.jsonl` made with the active list, or a `nothing_to_ask` outcome of that list (no term in it is ambiguous, so there is nothing to store), or its per-word record when no failure of the answers is noted; skipped for a book with no term list |
| `record` | section | retelling, ambiguity (or its stop) | the per-word record of the section's present text (`books/word_record.py`); one made without a model says so |

The only series is the retelling: a section's retelling needs the one before (its context), so
one rewriter works on a book. Everything else runs as soon as its prerequisites are done.

## The quiz of a chapter

One quiz per source chapter (`rewrite/chapter_quiz.py`, SPEC §5), asked when the reader turns past the
chapter's last section. It is made once and stored whole with the source book, as
`books/<book>/chapter_quizzes/chNN.json`; a change of its roles or prompts makes no quiz again. The
last section of a chapter is not published before its quiz is made, so the reader never comes to a
chapter's end before it. A quiz that stopped (its ceiling, a permanent failure) is shown like any
stopped piece, in the status and on the home page, and holds nothing up: the last section is
retold and the chapter is rated without a quiz. A quiz of which the filters kept no question is
made too, and is empty.

A quiz that waits for money is not one that stopped: it holds the chapter's last section until it
is made. A piece starts only when its whole ceiling fits in the money left, and a quiz's is $0.20
while the retelling of a section of a book read as written is $0.05, so near the reader's or the
book's ceiling a chapter's last section can wait although its own retelling would fit. Meanwhile
the reader comes to the end of the section before it and is told "The next section is not written
yet." (in the source's last chapter: "No further section is written yet. This may be the end of the
book."); nothing there names the quiz. The status and the home page show the quiz as `waiting`
(`held`), with its ceiling, the money left and when it goes on, and the section's retelling as
`waiting`.

The quizzes missing of a book already prepared are made by the same rule as any part, with
nothing retold: every check of the book finds the chapters without one whose last section is at
most 8 sections after the one being read, published or not. A chapter the reader has finished
(a later section was shown, or its last section was asked a quiz or a rating of its own, as until
data format 20) gets none (`skipped`).

## When the term list is replaced

A book's list is extended chapter by chapter, by one run (the active one). Another run replaces it
(`listing.activate`) when that run

- is of the book's present text,
- was made with the preparation's step size (`DEFAULT_STEP_CHARACTERS`), and every step and
  recall batch of it with the present settings of its role (`terms`, `recall`; see "The model of
  each step") and the present
  prompt (`run.made_like`), and
- is accepted at least as far as the active list reaches. A list made from another text of the
  book (the stored text was cleaned again since) reaches no chapter of the present text.

A run of other settings of either role (an experiment's, `--role terms.*` or `--role recall.*`) or
another step size is never made active. What tells it apart is only its settings and prompts, so a
run started by hand with no `--role` (`--new-run`) counts as the preparation's own and replaces the
list once it is accepted as far.

The preparation makes such a run by itself in two cases, and otherwise extends the active one
(`listing.run_in_progress`):

- **The list is of another text** (`store.list_of_another_text`). In the product a reader who adds
  a changed text gets a new copy of the book, so it happens only in development. Such a list is
  done for no chapter, so nothing waiting for it starts: the chapter quizzes, and the questions,
  retelling, ambiguity answers and record of every section, wait, and the status says why in one line
  (`term_list_replacing`, on the home page too). Answers made with it no longer count;
  questions and quizzes already made do (the questions are made from the source text alone, and a
  quiz is made once). The run is made through the chapter due in one piece, as any extension.
- **An extension of the list failed acceptance** (`RunNotAccepted`) **and the terms role's settings
  or the prompt have changed since** (they are not those of the run's last step; a changed setting
  also needs `leveler prepare retry`, as the piece has stopped). Until then the
  piece is stopped, and the list stays usable through the chapter it reached, also while the new
  run is made. The new run starts from the first chapter and goes **one chapter a piece**
  (`listing.replacement_chapter`): each piece makes one chapter, checks the run through it, and
  is under the ceilings of any term-list piece; the check that follows a piece starts the next.
  When the run is accepted as far as the old list reached, it becomes the active list and is
  extended as usual.

A change of the acceptance limits alone starts no new run: the active run is judged again.

The run continued is, of the runs that could replace the list and have no hole, the newest accepted,
else the newest, else a new one. **It cannot start again and again**: a run that failed is still one
of these, so one state of the settings and prompts (of both roles) starts one run at most. When it
fails acceptance the piece stops with the numbers. Other code judges it once more through the same
chapter, with every step kept, and it goes on only if it passes. So a book spends at most one run
per change of the settings or prompts on replacements, each piece of it within the term-list piece's
ceiling and all of it within the book's and the reader's ceilings.

At a replacement `glossary/replacements.jsonl` gets one line: the old run, the new run,
`first_section` (the number of sections published until then: the first one prepared with the new
list) and the reason. The line is written before the pointer, and not written again when the last
line already names the same two runs, so a process stopped between the two leaves a log that the
next try completes.

**A replacement never reaches back into published sections.** Their per-word records are frozen
and are what the page, the cards and the learner read; their ambiguity part stays done by the
record. A published section whose text changes later gets its record from the list
active then. Such pages are the one exception (see the known limits below). Re-making
published sections with the new list would be a one-time conversion of stored data, not a step
of the pipeline.

## The owner's choice of a book

`books/<book>/preparation.json` (`preparation/books.py`): `reading` (`retold` or `as_written`)
and `wanted` (prepared without being asked). `leveler books add` takes `--reading` with no
default and marks the book wanted; `leveler books wanted SLUG yes|no` changes the mark.

**Read before.** How often a book's names will be looked up depends on whether the reader had read the
book before, in any language (SPEC §3), and a section is planned and scored before its first page is
opened. So the retelling of a book, also of one read as written, waits until the reader has
answered; the status and the home page say so, and nothing is assumed. The reader lists a wanted
book without an answer even when it has no section yet, asks there, and the answer starts a check
of the book. The term list, breaks, quizzes and questions, which forecast nothing, are made meanwhile.

Both readings go through the same pipeline into the reader's book `books/<book>-rewrite/` (the
name is kept for both): cut into sections, questions, ambiguity answers, per-word record, the
ready rule, the status, the decisions and the ceilings. The one difference is the retelling of a
book read as written (`rewrite run --publish` picks the recipe `retelling.AS_WRITTEN_PASSES`):
its pass `as_written` makes the section's source paragraphs the text, with no rewriter call (at
publishing they must be exactly the source's, in order, braces kept as text, or the piece fails
with the reason: `run.published_text`); the
facts of the questions are still checked on that text (a reply stored for the same request,
such as the questions' own check of the source, is reused), so the section has its level like any
other, and its chapters have their quizzes. On a three-chapter invented story (384
eojeol) the three retellings asked four small calls in all ($0.0007); the whole preparation of
the three sections cost $0.063.

**Which books are listed.** Only a reader's book of the pipeline (`rewrite.json` names its
source) is listed in the library, in the reading and the dev view, and has its chapters and quizzes
served (`states.offered_sections`: any other stored book offers none, so no link leads to it). Some
source books were once read directly from `books/<book>/book.md`. Kept for the learner's evidence
replay of those pages (every page shown is resolved back to its units, `Reader.units_of_shown_page`): the book's
entry and text, its per-chapter records under `books/<book>/words/`, its `preparation.json`
(as written, not wanted, so it is never re-cut or prepared) and its reading events (still
accepted from a page left open). A page whose record is gone or of another text is resolved by
analysing the text its event stored (`Reader.resolve_page`). Such a book is read again by
preparing it: `leveler books wanted SLUG yes`.

## States

`preparation/states.py` works every state out from what is stored, so it cannot go stale:

| State | When |
|---|---|
| `done` | the artefact exists for the present text |
| `running` | a process holds the part's lock and works on the piece, or was started for it in the last 2 minutes (`locks.py`) |
| `failed` | the latest failure is tried again: at once (free with the network back; permanent of other code) or on a page view (possibly paid) |
| `waiting_for_network` | a free failure while its provider's requests fail; since when, and the probes tried |
| `stopped` | the piece's ceiling is reached, or a permanent failure of the code that runs, or the probe of the provider it waits for failed other than as a request; the reason is shown, with what lets it go on |
| `skipped` | by design (no term list: no ambiguity answers; the chapters before the one the reading began at; a chapter with no text; the quiz of a chapter the reader finished without one) |
| `waiting` | a prerequisite is not done (a record also goes on after an ambiguity pass that stopped), or the reader was not asked yet whether they had read the book before (the retelling, below), or the reader's or the book's ceiling is reached, or what they leave is less than the piece's ceiling (`held`): the reason says when it goes on |
| `not_started` | none of these |

The rows of a retold book are its published sections, then the sections planned in the chapters
whose breaks are rated (cut as the writer cuts them), numbered on from them; a book to retell
with nothing published yet has only planned rows. The chapter parts are counted per chapter. A
source chapter with no text to read (a title page: 4 of the 11 books stored as written begin
with one) makes no section and blocks nothing: its chapter parts are `skipped`, and the
status names it (`empty_chapters`).

    leveler prepare status SLUG [--json]     # the same as GET /preparation/SLUG

**Outcomes.** What no artefact shows is appended to `rewrites/<book>/outcomes.jsonl`: a failed
piece (part, section id or source chapter, `kind`, reason, the commit of the code; a possibly
paid one with `charged_usd`, a free one with its `provider`), a record `made_without_model`,
a piece made and used with something missing (`incomplete`: explanations the
model never gave, quotation marks a retelling lost or that cannot be compared),
an ambiguity pass with `nothing_to_ask` in a section (with its term list's `source_run`),
`network_down` and `network_back` (with the probes it took), and `cleared` (`leveler prepare
retry SLUG`: try again what stopped, and take away the messages of what is incomplete). A part
whose artefact exists is done whatever that file says.

## What starts work, and when

`preparation/decide.py`, `preparation/work.py`. A check of a book starts every piece of work that
is due: not started, or failed and tried again now, within its part's depth. All the due pieces
of one part go in one work item, one process (`leveler prepare work BOOK PART --piece ... --route
...`), whose pieces run side by side; one process per part of a book at a time (its lock). A
work item started takes its lock, decides again which of its pieces are still due, does them,
notes each failure with its kind, and then checks the book itself: the preparation goes on by
itself, part after part, with no timer. A piece that ends without its artefact and without a
failure is noted as a permanent failure (a fault that repeats cannot start the same work again
and again); a piece of a replacement run has done its work when the run is accepted through one
more chapter. The term list is extended through the chapter of the section at its depth (`books
glossary run --through-chapter`), so no step meets a chapter beyond the list.

The server (`app/preparer.py`, `leveler app --prepare`) checks the chosen books when it starts and when the reader is shown a page; it also
probes the providers waited for. All of it runs in one thread of the server's own: a request
that stores the reader's events only says a page was shown and returns, never waiting for the
preparation, its files or the network. The thread publishes the status of each book prepared
now and what the owner should know of it, with the time it was made, when something changed (a
check, work started or ended, a failure, a payment, a probe) and otherwise every minute only
while the reader was shown a page in the last ten minutes; the home page and
`GET /preparation/{book}` read only that (with `published` and `running`), never computing a
status. A fault of the preparation (anything raised in the thread, `SystemExit` too) is logged
(the journal) and shown on the home page, never an HTTP error; a thread that ended is shown as
"the preparation is not running", with why. Library code raises `errors.Refusal`, never
`SystemExit`: only the command line turns it into an exit. The thread is stopped and joined when
the server stops (a probe under way ends within its 10-second timeout). Only the books chosen
now are prepared (`books.chosen_books`): wanted, at most `books_at_once` (1) of them, those the
reader was shown last. Every check obeys it, the server's and the one a work process runs as
it ends (from the reader's event log), so a book un-wanted or left for another stops after the
work under way. A work item is a
detached process (an intermediate one in a new session), so stopping or restarting the server
leaves it, and its paid work, alone; under systemd it stays in the unit's group, which
`KillMode=process` leaves alone (`tools/hangul-leveler.service`).

`leveler books glossary run`, run by hand, is one foreground command: a failed request ends it
with its kind and nothing is tried again inside it; run again, it goes on where it stopped and
reuses every reply paid for. The preparation runs the same command as a term-list piece and
retries it by the rules below; the command does not keep a second set of retries of its own.

## How far ahead, and by which route

`preparation/depth.py`, one function of each part's time and cost (`preparation/settings.py`,
medians from the pilot book's ledger), the reader's pace `P` (30 minutes a section: the fast end
of the reading log) and what the reader needs. With `chain(part, route)` the minutes of the
longest chain of parts from `part` to the record:

    ahead(part)  = written + ceil(chain(part, batch) / P) - ceil(chain(retelling, batch) / P)
    route(part, d): the cheapest route with d - 1 - 1 >= ceil(chain(part, route) / P), else the fastest

`written` is the setting `sections_written_ahead`, 7: how far ahead the retelling may be started.
A part is started for a section at most `ahead(part)` sections after the one being read;
section `d` after it is made by batch (half price, no time limit) unless the reader would wait.
The staggering falls out: the questions go one section deeper than the retelling (8 against 7),
the term list and the breaks are asked of the chapter of the section at their depth (an uncut
chapter counts as the sections its length makes), and a chapter's quiz goes by the place of the
chapter's last section, as that one needs it. With the present numbers the retelling is
made up to 7 sections ahead and directly within 2, the questions and quizzes up to 8 and directly within 3; the
ambiguity answers and records are direct within 2.
The learner model's view of how far ahead the book is written (`rolling_origin.SECTIONS_AHEAD`)
is `ahead(retelling)`, 7.

Each piece takes the route its own distance gives: with the reader at section 31, the questions
of 34 go direct and those of 35 and 36 in batches, in one work item (the route is set per piece
in the thread it runs in, `roles.calling_in_batches`). Each section of a part is its own
one-request batch, submitted side by side with the others: a batch takes about as long whatever
its size, so this costs no wall time and keeps a section's failure its own. A batch call asks at
every call and poll whether the reader came close, and is then made directly.

The owner may set a part to go always or never in batches (`PART.batching`, below) instead.

## The model of each step

Every model call has a role, with its provider, model, effort, thinking and output limit. The
defaults are one table (`DEFAULT_ROLES` in `rewrite/roles.py`); what the owner changed is in
`reader/step_settings.json` of the private repository, with each part's batching
(`rewrite/step_settings.py`, which says the names and every side effect). Every check reads
the file, and every work process once as it starts, so a change counts for the work started from
then on, with no commit and no restart; work under way ends, and is judged, by the settings it
started with. In short:

- a changed role that makes questions puts the questions prepared for sections not yet published
  out of date: they are made, and paid for, again;
- a changed role of the quizzes (`quiz_writer`, `quiz_filter`) counts for the quizzes still to be
  made only;
- after a change of `terms` or `recall` an accepted list is extended with the new settings; an
  active run that failed is replaced after a change of `terms` only (a change of `recall` alone
  goes on with the same run); a run not active yet is given up for a new one after either;
- a piece that stopped for a permanent failure waits for `leveler prepare retry BOOK`;
- the expected times, costs and ceilings in `preparation/settings.py` are of the default models and
  do not follow: a costlier model can pass a piece's ceiling, and a record whose ceiling is
  reached is made without a model.

A file with an unknown name, a value that cannot be, a model with no listed price, or a provider
without batch calls for a part that is not `never` batched, is refused whole: the server does not
start with it, and a running one starts no work, notes no failure and shows the fault on the home
page until the file is mended.

## Ceilings and failures

Every piece has a ceiling in US dollars over all its tries (settings: about five times its median
direct cost; the retelling's is the owner's $0.40 a section, and a book read as written has a
retelling ceiling of its own, `as_written_retelling_usd`, $0.05, since it calls no rewriter). A
chapter quiz's is $0.20, about six times its direct cost of $0.034 ($0.017 in batches): room for a
writer's reply and an option repair that both reach the output limit, with the filters after them. The
term list's piece is the step
of its run the list goes on with (`<run>/step-N`): a step that stopped is asked again in the same
run, so its tries add up whichever chapter the reader is at. Its work is one command, though:
the step's room is the `--max-cost` of every step it extends the list by and of its recall
check together, so a long extension can stop at that ceiling before its chapter. The list is
one series: its latest failure beyond the chapter it reaches is the state of every chapter not
listed yet, so a later chapter coming due does not try it again sooner (a possibly paid failure
waits for a page view), until the step it failed in is done. The
reader has one ceiling over all
their books, $3 in any 24 hours (rolling, not a calendar day), and a book one in all that grows
with it: $1 plus $0.20 per prepared section (`book_base_usd`, `book_usd_per_section`,
`settings.book_ceiling`), so a runaway on a young book stops early. A prepared section is one
published (its retelling done) or, of a book read as written, published with its per-word record
(its retelling costs a cent or less); experiments are not counted. The pilot book at 33 sections
had spent $4.70 of its $7.60. What
was spent comes from the ledgers, plus the possibly paid failures.

**Settings that fit together** (`settings.check_settings`). A piece starts only when its whole
ceiling fits in the money left, so settings alone could keep a new book waiting for ever (a
retelling ceiling of $1 never fits a $1 base once the term list, breaks and questions are paid).
The settings are refused, with the numbers that clash, when they are loaded for the preparation
(`preparation_settings`: every `prepare` command, every work process) and when the server starts
with `--prepare`, unless for either reading:

- every piece's ceiling fits in the reader's window (`reader_usd_per_window`);
- `book_base_usd` >= a first section with its chapter at the parts' median direct costs (`parts`:
  $0.298) + the largest piece ceiling ($0.50, the breaks): $0.80 <= $1.00;
- `book_usd_per_section` >= a section without its chapter's parts at median costs ($0.153):
  $0.15 <= $0.20, so at median costs the room does not shrink from section to section.

The rule holds at median costs, not at every ceiling: a book whose pieces keep costing far more
than their medians still reaches the book's ceiling, which is what the ceiling is for. A piece
held there says what frees it: a prepared section only when a piece that prepares one (the
retelling; of a book read as written, the record) is running or can start now, else only raising
`book_base_usd` or `book_usd_per_section` and a restart.

One account: a piece's work is given its ceiling minus its possibly paid charges only (what
has no stored reply). Its ledger lines have stored replies, which the work replays and charges
at their recorded cost, so a run started again spends, decides (the retelling's soft cost limit
included) and reports exactly as the run it continues would have; the ledger's total is never
counted on top of the replays. A possibly paid failure of the term list is charged to the step
it failed in, so a new step starts with nothing charged.

Known fault, to be fixed on its own: a reply cut off at the output limit is paid for but is not
counted against its piece's ceiling and is tried again after a code update, so a piece can pass its
ceiling by the cost of such replies (bounded by the book's and the reader's ceilings).

Reservations: a piece started reserves what it was given, so the work under
way together can never take the reader or the book past a ceiling; a check gives the money left
to the pieces nearest the reader first, and a piece that does not fit waits for a later check
(a line in the book's `preparation.log`). A piece whose ceiling is more than the money left is
`waiting` (`held`) with the reason and when it goes on, in the status and on the home page;
the thread checks the chosen books again at the first such time (`resume_at`).

Known and left as is:

- A page logged for a text version that has no per-word record (a section shown before its
  text changed, whose old record was not kept) is analysed again at every replay, with the
  term list active then: a replaced list changes the units of such a page a little.
- Possibly paid charges are never cleared: on a flaky connection, a direct retelling at the
  reader's edge that fails mid-stream about 5 times ($0.08 each) reaches the $0.40 ceiling and
  stops that section until the ceiling is raised.
- Sections never cross chapters (`rewrite/sections.py`), so a book whose chapters are far
  shorter than a section gets one small section per chapter, each chapter with its own quiz and the
  fixed costs of every part (the-hand-in-the-darkness: 11 chapters of 66 to 231 words;
  online-short-stories: 18 chapters, 10 of them under 100 words). At the parts' median costs
  such a section of a book read as written (both of those) costs about $0.22 with its chapter's
  parts and of a retold book about $0.30, more than the $0.20 the book's ceiling grows by, so a
  retold book of such chapters loses about $0.10 of room a section and its next chapter's breaks
  ($0.50) stop fitting after about 5 sections.
- The book's ceiling grows only as sections are prepared: a book whose spending outruns $0.20 a
  section (about 1.4 times the pilot's) ends `waiting` until the owner raises the setting.
- The reader's and the book's ceilings are not reserved atomically between the server's thread
  and a work process that ends: the overshoot is at most one check's reservations.
- One lost call of the ambiguity pass is charged once per section in it.
- On a resume, the fact checks that ran alongside a pass finish at once, so the soft cost limit
  can see more spend and stop a pass earlier than the uninterrupted run would; cut-off replies
  are never replayed.
- A clock that jumps (forward or back) can let about one day's ceiling through once, or delay
  the next probe; a page view still probes. The reservations count this book's work under way;
with `books_at_once` above 1 the reader's ceiling could be passed by at most the reservations of
the other books under way.

A piece at its own ceiling is `stopped`: a higher ceiling lets it go on (`ceilings_usd` or
`as_written_retelling_usd` in `preparation/settings.py`, then a restart of the server);
`leveler prepare retry` does not. The reader's or the book's ceiling makes the work `waiting`
with the reason and the time it goes on (when enough of the window's spending has left it); it
never makes a record without a model, which is only for the record's own ceiling or its own
permanent failure.

`preparation/retry.py`. A failed request is never asked again where it failed (the SDK's own
retries are off, `max_retries=0`); its kind decides:

- **free** (no connection, a name not resolved, a refused or timed-out connection, 408, 409,
  425, 429, 5xx, 529, any failed question about a submitted batch): nothing was paid. The work
  waits for the network: one probe per provider (a free `models.list`), shared by every book
  waiting for it, after 1, 5, 15, 60, 300, 1200 s and then hourly, each spread by 20 %, never
  sooner than a retry-after. A page view of a waiting book probes at once, at most every 30 s,
  and a failed one leaves the schedule as it was. When far more time passed between two looks
  of the probe loop than it waits (the computer slept), every schedule starts again from 1 s.
  When a probe is answered, the books that waited are checked. A provider that fails again
  within the hour goes on from the probes it took. A probe that fails other than as a request
  (no key, a reply the SDK cannot read) stops the waiting with its reason (`stopped`), so it is
  not asked every second; `leveler prepare retry` ends it. When even that cannot be written,
  the thread probes the provider no more before the schedule's longest wait (an hour), and the
  fault is shown. The probes run in the server's one preparation thread, and every change of a
  provider's state holds its file's lock.
- **possibly paid** (a read timeout or a connection broken after the request was sent; a
  streamed reply ended by an overloaded, API or rate-limit `error` event after its content had
  begun, a content block's start or delta, so tokens may have been made; before that the event
  is free): counted at the part's direct price against its ceiling, and tried again on a page
  view of the book. A direct call writes a note (`rewrites/<book>/in_flight/`) just before it is
  sent and removes it when its reply is stored and booked or it fails in any way; a note whose
  process is gone (killed during the call) becomes a possibly paid failure of its piece at the
  next check, counted once under a lock on the book's notes (two checks may run at once).
- **permanent** (400, 401, 403, 404, 413, a billing error, a reply the step cannot use, a fault of
  the code): stopped at once with the reason, until the code changes or the owner asks
  (`leveler prepare retry BOOK`, also after a change of the step settings). A fault
  of the code after a direct request went (`FaultAfterSending`) is also charged once at the
  part's direct price: the reply may have been paid for.
- **ceiling**: the piece's own: stopped until the ceiling is raised.

## Ready

A section is offered to the reader, listed, served, and counted as what follows, only when the parts the reader needs (`READER_NEEDS`: its text and its per-word record)
are done, and every section before it is ready (`states.ready_prefix`;
`Reader.ready_sections`). A book whose sections are not ready again keeps the reader's place.

**Never kept from reading for good.** When a section's record cannot be had from the model (its
ceiling, a permanent failure), it is made without one (`meanings.record_without_model`), noted
as `made_without_model`, and the section is ready. A record in which some explanations are still
missing after the last round of asking is used as it is: it is noted as `incomplete`, logged by
the server as an error and shown on the home page. Ambiguity answers that stopped leave the
record to be made without them. When a section's text changes, the
preparation makes its record again.

**Stale at once is a code change.** Records are stored under the version of their text
(`blocks.section_version`); tests pin the version of a fixed text and of a published section, so
a change that would make every record stale fails the suite and needs a stored-format conversion.

## The ledger

Every paid call goes through one function (`rewrite/paid.py` `paid_call`), whichever pass makes
it: the rewrite loop's `Calls`, and the term list's, recall check's and ambiguity pass's
attempts. As soon as a reply is in hand its full record is appended to its label's
file in its directory's `calls/` (one per section, and one per chapter quiz, `chNN-quiz`; with `prompts/`), and a batch it submits is noted in `batches.jsonl`, so a process
stopped at any moment loses no paid reply: inside `reusing_paid_work` the next process is
answered from the log and collects owed batches. The preparation runs inside it, and so do the
typed commands that go on with work; those that ask for new answers (`rewrite breaks --again`,
`rewrite meanings --remake`, a `rewrite run` without `--publish`) do not. Then one line goes to the book's ledger,
`rewrites/<book>/ledger.jsonl` (`preparation/ledger.py`): book, part, label, role, model, tokens
(the thinking among the output tokens too), cost, batch or direct, queued, started, finished, the
raw log and the request id. Booking is exactly-once: a reused reply is not booked again, unless its
request id (or, without one, its log, label and start) is not in the ledger, as when a process
stopped between the call log and the ledger; then it is booked by the process that reuses it. Typed
experiments are booked as `experiment`.

Known and left as is: the reuse digest of a glossary attempt covers its provider, model, prompts
and schema, not its effort or output limit, so a run started again with only those changed
reuses the earlier replies.

In the oldest ledger lines `queued` is null (they were made from the raw logs), and `reasoning_tokens`
is null where the reply did not report them.
