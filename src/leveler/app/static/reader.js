import { reloadIfOutOfDate } from "/static/app_version.js";
import { postEvents } from "/static/reader_events.js";
import { base, stateKey } from "/static/reader_mode.js";
import { endPending, leaveQuiz, openQuiz, quizOpen } from "/static/reader_quiz.js";
import { passageFlags, sendFlags } from "/static/passage_flag.js";
import { storeChapter, storedChapter } from "/static/reader_store.js";
import { syncButton } from "/static/sync.js";

const element = (id) => document.getElementById(id);
const library = JSON.parse(element("reader-data").textContent);
const surface = element("reading-surface");
const viewport = element("reading-window");
const flow = element("reading-text");
const gloss = element("reading-gloss");
const menu = element("reader-menu");
const status = element("reader-status");
const bookSelect = element("reader-book");
const contents = element("reader-chapters");
const readBefore = element("read-before"); // "Have you read … before?", asked about a book
const visit = crypto.randomUUID();
const cache = new Map(); // section -> the request for it, made during this visit
const fetched = new Map(); // section -> its content, once a request of this visit has answered
const askedEnds = new Map(); // section -> the chapter's end this visit asked about, and its version
const NEXT_RETRY_MS = 20000;
const NEWEST_END_MS = 2000; // how long a page turn waits for the newest copy of a chapter's end
let nextRetry;
let endingSection = false; // between the last page turn and what it opens
const queueKey = stateKey("events");
const resumeKey = (book) => stateKey(`${book}:resume`);

function read(key, fallback) {
  try {
    return JSON.parse(localStorage.getItem(key)) ?? fallback;
  } catch {
    return fallback;
  }
}

function save(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // The server can still restore the reading position when browser storage is unavailable.
  }
}

let queue = read(queueKey, []);
let textSize = read("reader:text-size", 1.2);
let alignment = read("reader:alignment", "left");
let data, state, storageKey, pageView, opened, retry, visiblePage;
let groups = [], pages = [], current = 0;
let sending = false;
let opening = 0;
let loading = false;

// Flagging a passage as odd or wrong (static/passage_flag.js): a press held on a word starts it,
// and dragging stretches it.
const flagPanel = element("passage-flag");
const flags = passageFlags({
  panel: flagPanel,
  shownText: element("passage-flag-text"),
  note: element("passage-flag-note"),
  cancelButton: element("passage-flag-cancel"),
  surface,
  page: () => ({ groups, book: data.book, chapter: data.chapter, version: data.version }),
  // The panel stops the reading clock, and a layout that came due under it is done once it closes.
  changed: () => {
    syncReadingClock();
    if (!flags.open() && layoutPending && gloss.hidden) {
      layoutPending = false;
      paginate();
    }
  },
  flagged: (first, last) => {
    state.flagged.push([first, last]);
    save(storageKey, state);
    markFlagged(first, last);
    flashStatus("Flagged");
  },
});

// Shows the eojeol `first` to `last` as flagged: a reminder of what was already reported.
function markFlagged(first, last) {
  for (let index = first; index <= last && index < groups.length; index++) {
    groups[index].group.classList.add("flagged");
  }
}

async function sendQueued() {
  if (sending || !queue.length) return;
  clearTimeout(retry);
  sending = true;
  try {
    // Events recorded while a batch is in flight are sent on the next turn of the loop. A batch
    // cut short by a network error is resent whole: the server ignores ids it already has.
    while (queue.length) {
      const batch = queue.slice();
      const sent = await postEvents(base, batch);
      queue.splice(0, sent);
      save(queueKey, queue);
      if (sent < batch.length) throw new Error("Reading log unavailable");
    }
  } catch {
    retry = setTimeout(sendQueued, 5000);
  } finally {
    sending = false;
  }
}

// The reading clock that page times are logged in (`elapsed_ms`): the phone's monotonic clock,
// stopped while the menu, the comprehension quiz or the question before a book is over the page,
// so that the time from a page's "shown" to its "advance" is reading time only. The panel that
// flags a passage stops it too.
let pausedMs = 0; // the clock's stopped time so far in this visit
let pausedSince = null; // when the clock stopped, while it is stopped
const readingClock = () => (pausedSince ?? performance.now()) - pausedMs;

// Stops or restarts the reading clock to match what is over the page now. Called whenever the
// menu, the quiz or the question opens or closes.
function syncReadingClock() {
  const covered = menu.open || quizOpen() || flags.open() || !readBefore.hidden;
  if (covered && pausedSince === null) pausedSince = performance.now();
  if (!covered && pausedSince !== null) {
    pausedMs += performance.now() - pausedSince;
    pausedSince = null;
  }
}

function record(kind, fields = {}) {
  const page = pages[current];
  if (!page) return;
  queue.push({
    id: crypto.randomUUID(), visit, book: data.book, chapter: data.chapter, version: data.version,
    time: new Date().toISOString(), elapsed_ms: readingClock(),
    kind, page_view: pageView, start: page.start, end: page.end, ...fields,
  });
  save(queueKey, queue);
  void sendQueued();
}

const sectionKey = (book, chapter) => `${base}:${book}:${chapter}`;

// The server may have sent `content` before it had the answers this visit gave at its chapter's
// end: they stand. While the questions are on the screen the end being asked stays the one in use.
function keepAnswersGiven(key, content) {
  const asked = askedEnds.get(key);
  if (!asked || !content.chapter_end || asked.version !== content.version) return;
  const { end } = asked, newest = content.chapter_end;
  if (quizOpen() && sectionKey(data.book, data.chapter) === key) {
    content.chapter_end = end;
    return;
  }
  newest.rated ||= end.rated;
  if (newest.quiz === end.quiz) newest.answered = { ...newest.answered, ...end.answered };
}

// Asks the server for a section. Its answer replaces what this visit and this device hold of
// the section; while it is on its way, and if it fails, the earlier copy stays in use.
function fetchChapter(book, chapter) {
  const key = sectionKey(book, chapter);
  const request = fetch(`${base}/books/${book}/chapters/${chapter}`).then((response) => {
    if (!response.ok) throw new Error("Chapter unavailable");
    return response.json();
  }).then((content) => {
    if (content.chapter_end === undefined) throw new Error("A section without chapter_end");
    keepAnswersGiven(key, content);
    return content;
  });
  request.then((content) => {
    // A section written while this page was open is in the list from now on.
    library.books[book].chapters = content.chapters;
    fetched.set(key, content);
    cache.set(key, request);
    void storeChapter(key, content);
  }, () => {
    if (cache.get(key) === request) cache.delete(key);
  });
  if (!cache.has(key)) cache.set(key, request);
  return request;
}

function loadChapter(book, chapter) {
  return cache.get(sectionKey(book, chapter)) ?? fetchChapter(book, chapter);
}

// Fetches the section after the open one, so that turning to it never waits. Until it answers
// (it may not be written yet, or the server may be out of reach) it is asked for again: a
// section written while this one is read is fetched before the reader reaches its end.
function keepNextReady() {
  clearTimeout(nextRetry);
  if (!data) return;
  const { book, chapter } = data;
  fetchChapter(book, chapter + 1).then(() => {
    // The reader is waiting at the end of the written text: say that it goes on.
    if (data.book !== book || data.chapter !== chapter || element("end-of-text").hidden) return;
    element("end-of-text-message").textContent = NEXT_SECTION_READY;
    element("end-of-text-recheck").textContent = "Continue";
  }, () => {
    nextRetry = setTimeout(() => {
      if (data.book === book && data.chapter === chapter) keepNextReady();
    }, NEXT_RETRY_MS);
  });
}

// The newest copy of the open section arrived after the stored one was shown.
function useFresh(shown, fresh) {
  if (data !== shown || !readBefore.hidden) return;
  if (fresh.version !== shown.version) {
    void openChapter(fresh.book, fresh.chapter); // the section was written again since
  } else {
    shown.chapter_end = fresh.chapter_end; // answers given on another device are not asked again
  }
}

// A chapter's quiz may have been made while its last section was read: a chapter's end without
// questions is asked for once more, and the copy in hand stands when no answer comes in time.
async function newestChapterEnd(section) {
  if (section.chapter_end === null || section.chapter_end.questions.length) return;
  const limit = new Promise((resolve) => { setTimeout(resolve, NEWEST_END_MS); });
  const fresh = await Promise.race([
    fetchChapter(section.book, section.chapter).catch(() => {}), limit,
  ]);
  if (fresh?.version === section.version) section.chapter_end = fresh.chapter_end;
}

// A section's content for showing now: what this visit fetched, else the copy kept on this
// device (the newest then follows in the background), else the server's answer.
async function chapterToShow(book, chapter) {
  const key = sectionKey(book, chapter);
  if (fetched.has(key)) return fetched.get(key);
  const fresh = loadChapter(book, chapter);
  fresh.catch(() => {});
  const stored = await storedChapter(key);
  if (fetched.has(key) || !stored) return fresh;
  fresh.then((content) => useFresh(stored, content), () => {});
  return stored;
}

function prepareChapter(content) {
  data = content;
  storageKey = stateKey(`${data.book}:${data.chapter}:${data.version}`);
  const previous = read(storageKey, {});
  if (previous.queue?.length) {
    const queuedIds = new Set(queue.map(({ id }) => id));
    queue.push(...previous.queue.filter(({ id }) => !queuedIds.has(id)));
    save(queueKey, queue);
  }
  state = {
    anchor: previous.anchor ?? data.position,
    marked: {
      // true: looked up; "check": looked up to confirm a guess (just checking)
      ...Object.fromEntries(data.marks.map((word) => [word, true])),
      ...Object.fromEntries(data.checks.map((word) => [word, "check"])),
      ...previous.marked,
    },
    completed: previous.completed ?? {},
    flagged: previous.flagged ?? [], // [first, last] eojeol of each passage flagged in this text
  };
  save(storageKey, state);

  groups = [];
  pages = [];
  visiblePage = undefined;
  flow.replaceChildren();
  const fragment = document.createDocumentFragment();
  for (const paragraph of data.paragraphs) {
    const block = document.createElement("p");
    for (const pieces of paragraph) {
      if (block.childNodes.length) block.append(" ");
      const group = document.createElement("span");
      group.className = "reading-group";
      group.dataset.index = groups.length; // its place in `groups`, for a press or tap on it
      group.inert = true;
      const words = [];
      for (const [text, word, english] of pieces) {
        if (english) {
          const gloss = document.createElement("span");
          gloss.className = "english-gloss";
          gloss.textContent = text;
          group.append(gloss);
          continue;
        }
        if (!word) {
          group.append(text);
          continue;
        }
        const button = document.createElement("button");
        button.className = "reading-word";
        button.type = "button";
        button.textContent = text;
        showMark(button, state.marked[word]);
        button.dataset.lookup = word;
        button.dataset.kind = data.words[word].kind;
        button.addEventListener("click", () => tap(word, button));
        group.append(button);
        words.push(word);
      }
      groups.push({ group, words });
      block.append(group);
    }
    fragment.append(block);
  }
  flow.append(fragment);
  measureSpace();
  indexGroups();
  for (const unit of groupOf.keys()) showRun(unit);
  for (const [first, last] of state.flagged) markFlagged(first, last);
}

// The width of a space in the text's own font, in em, for the highlight of a grammar point
// that reaches back over a space (run-gap in reader.css): fonts differ, and a fixed width
// either leaves a gap or runs into the syllable before.
function measureSpace() {
  const probe = document.createElement("span");
  probe.style.whiteSpace = "pre";
  probe.textContent = " ";
  flow.append(probe);
  const width = probe.getBoundingClientRect().width;
  const fontSize = parseFloat(getComputedStyle(probe).fontSize);
  probe.remove();
  if (width > 0 && fontSize > 0) flow.style.setProperty("--reader-space", `${width / fontSize}em`);
}
document.fonts?.ready.then(measureSpace); // a font that arrives late has its own space width

function renderContents(book, chapter) {
  const entries = library.books[book].chapters.map((title, index) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.lang = "ko";
    button.dataset.chapter = index;
    button.textContent = title;
    if (index === chapter) button.setAttribute("aria-current", "true");
    item.append(button);
    return item;
  });
  contents.replaceChildren(...entries);
}

// The header, the browser tab and the menu say what the open section is.
function nameOpenSection() {
  const { book, chapter } = data;
  const { title, chapters } = library.books[book];
  document.title = `${chapters[chapter]} · ${title}`;
  element("reading-title").textContent = chapters[chapter];
  bookSelect.value = book;
  renderContents(book, chapter);
}

async function openChapter(book, chapter, position = "resume") {
  const request = ++opening;
  loading = true;
  closeReadBefore();
  if (!visiblePage) status.textContent = "Opening book…";
  const indicator = setTimeout(() => {
    if (request === opening) status.textContent = "Opening chapter…";
  }, 300);
  try {
    const content = await chapterToShow(book, chapter);
    if (request !== opening) return;
    closeGloss();
    prepareChapter(content);
    if (position === "end") state.anchor = Number.MAX_SAFE_INTEGER;
    if (position === "start") state.anchor = 0;
    nameOpenSection();
    paginate();
    keepNextReady();
    if (chapter > 0) void loadChapter(book, chapter - 1).catch(() => {});
  } catch {
    if (request === opening) {
      if (data) bookSelect.value = data.book;
      status.textContent = "Couldn’t open chapter. Choose it again from the menu.";
    }
  } finally {
    clearTimeout(indicator);
    if (request === opening) loading = false;
  }
}

let layoutPending = false;

// Every way a gloss closes comes through here, while its page is still the current one: the log
// gets one "closed" for each "gloss" (none when the page is left with the gloss open).
function closeGloss(restoreFocus = false) {
  if (opened) {
    if (restoreFocus) opened.focus({ preventScroll: true });
    record("closed", { word: opened.dataset.word });
    opened = undefined;
    gloss.hidden = true;
  }
  if (layoutPending) {
    layoutPending = false;
    paginate();
  }
}

function showPageNumber() {
  if (!readBefore.hidden) return; // the page under the question is of another book
  status.textContent = `${current + 1} / ${pages.length}`;
}
const MESSAGE_SHOWN_MS = 2500;

// A short message in the status line, in place of the page number for a moment.
function flashStatus(message) {
  status.textContent = message;
  setTimeout(() => { if (visiblePage) showPageNumber(); }, MESSAGE_SHOWN_MS);
}

function showPage(index, preserveAnchor = false) {
  closeGloss();
  if (visiblePage) {
    for (let group = visiblePage.start; group < visiblePage.end; group++) groups[group].group.inert = true;
  }
  current = index;
  const page = pages[index];
  visiblePage = page;
  flow.style.transform = `translateX(${-page.offset}px)`;
  for (let group = page.start; group < page.end; group++) groups[group].group.inert = false;
  if (!preserveAnchor) state.anchor = page.start;
  save(storageKey, state);
  save(stateKey("book"), data.book);
  save(resumeKey(data.book), data.chapter);
  pageView = crypto.randomUUID();
  showPageNumber();
  record("shown", {
    baseline_model: data.baseline_model,
    baseline: Object.fromEntries(page.words.map((word) => [word, data.words[word].baseline])),
    lemmas: Object.fromEntries(page.words.map((word) => [word, data.words[word].lemma])),
    kinds: Object.fromEntries(page.words.map((word) => [word, data.words[word].kind])),
    tappable_kinds: [...new Set(page.words.map((word) => data.words[word].kind))],
    analysis_version: data.analysis_version,
    ...pageContext(page),
  });
}

// Copies the server's precomputed paragraphs and word places; offsets add its character counts.
function pageContext(page) {
  const { separator, paragraphs, groups: layoutGroups, words } = data.layout;
  const first = layoutGroups[page.start];
  const last = layoutGroups[page.end - 1];
  const starts = {};
  let offset = 0;
  for (let paragraph = first.paragraph; paragraph <= last.paragraph; paragraph++) {
    starts[paragraph] = offset;
    offset += paragraphs[paragraph].length + separator.length;
  }
  const spans = {};
  const surfaces = {};
  for (const word of page.words) {
    const place = words[word];
    spans[word] = [starts[place.paragraph] + place.start, starts[place.paragraph] + place.end];
    surfaces[word] = place.surface;
  }
  return {
    context_text: paragraphs.slice(first.paragraph, last.paragraph + 1).map(({ text }) => text).join(separator),
    page_window: [starts[first.paragraph] + first.start, starts[last.paragraph] + last.end],
    spans,
    surfaces,
  };
}

function paginate() {
  if (!data || !groups.length) {
    if (data) status.textContent = "Empty chapter";
    return;
  }
  if (flags.open()) { // laying out again would move the text under the highlight
    layoutPending = true;
    return;
  }
  layoutPending = false; // this is the layout that was due
  closeGloss();
  flow.style.transform = "";
  const left = flow.getBoundingClientRect().left;
  // CSS column dimensions include fractional pixels.
  const step = viewport.getBoundingClientRect().width + parseFloat(getComputedStyle(flow).columnGap);
  const measured = [];
  for (const [index, { group, words }] of groups.entries()) {
    const column = Math.max(0, Math.floor((group.getBoundingClientRect().left - left + 0.5) / step));
    if (measured.at(-1)?.column !== column) {
      measured.push({ column, offset: column * step, start: index, end: index, words: [] });
    }
    measured.at(-1).end = index + 1;
    measured.at(-1).words.push(...words);
  }
  if (pages.length === measured.length && pages.every((page, index) =>
    page.start === measured[index].start && page.offset === measured[index].offset)) {
    flow.style.transform = `translateX(${-pages[current].offset}px)`;
    return;
  }
  pages = measured;
  const anchor = Math.max(0, Math.min(state.anchor, groups.length - 1));
  const index = pages.findIndex((page) => page.start <= anchor && anchor < page.end);
  state.anchor = anchor;
  showPage(Math.max(index, 0), true);
}

// After the last written section: asks the server once whether one has been written since
// (the section list comes with the section), then goes on to it or says there is none. The
// server's `following` says why: the source has more text, or the book may be at its end.
const endOfText = element("end-of-text");
const NEXT_SECTION_READY = "The next section is ready.";
const END_OF_TEXT_MESSAGES = {
  not_written_yet: "The next section is not written yet.",
  unknown: "No further section is written yet. This may be the end of the book.",
};

async function showEndOfText() {
  const { book, chapter } = data;
  let following = data.following;
  try {
    following = (await fetchChapter(book, chapter)).following;
  } catch { /* out of reach: the message of the copy in hand stands */ }
  if (data.book !== book || data.chapter !== chapter || !readBefore.hidden) return;
  if (chapter + 1 < library.books[book].chapters.length) {
    void openChapter(book, chapter + 1, "start");
    return;
  }
  element("end-of-text-message").textContent = END_OF_TEXT_MESSAGES[following]
    ?? END_OF_TEXT_MESSAGES.unknown;
  element("end-of-text-recheck").textContent = "Check again";
  endOfText.hidden = false;
  keepNextReady(); // asks until the section is written, and says so here when it is
}

element("end-of-text-recheck").addEventListener("click", () => {
  endOfText.hidden = true;
  void showEndOfText();
});
element("end-of-text-back").addEventListener("click", () => { endOfText.hidden = true; });
element("end-of-text-menu").addEventListener("click", () => {
  endOfText.hidden = true;
  element("open-reader-menu").click();
});

function turn(direction) {
  if (!data || menu.open || loading || endingSection || !endOfText.hidden || quizOpen()) return;
  if (!readBefore.hidden) return;
  if (flags.open()) return;
  const page = pages[current];
  if (page && direction > 0) {
    const key = `${page.start}:${page.end}`;
    if (!state.completed[key]) {
      state.completed[key] = true;
      save(storageKey, state);
      record("advance");
    }
  }
  const next = current + direction;
  if (page && next >= 0 && next < pages.length) {
    showPage(next);
  } else {
    const chapter = data.chapter + direction;
    const go = () => {
      if (chapter >= 0 && chapter < library.books[data.book].chapters.length) {
        void openChapter(data.book, chapter, direction < 0 ? "end" : "start");
      } else if (direction > 0) {
        void showEndOfText();
      } else {
        closeGloss();
      }
    };
    // The end of a section, going forward: the next section. Where a chapter ends with it, "How
    // was it?" and the chapter's comprehension quiz come first (while unanswered).
    if (direction > 0) {
      closeGloss();
      keepNextReady(); // again while the quiz is answered: the newest copy of what comes next
      const section = data;
      // An out-of-date page reloads here, before the quiz, which needs the server's newest
      // scripts; the reader comes back to this page and turns it again.
      // (The events still to send are kept in this browser, so a reload loses none.)
      endingSection = true;
      void reloadIfOutOfDate().then(() => newestChapterEnd(section)).then(() => {
        endingSection = false;
        if (!readBefore.hidden) return; // another book was chosen meanwhile
        if (endPending(section.chapter_end)) {
          askedEnds.set(
            sectionKey(section.book, section.chapter),
            { version: section.version, end: section.chapter_end },
          );
          openQuiz(section, () => {
            syncReadingClock();
            go();
          });
          syncReadingClock();
        } else {
          go();
        }
      });
    } else {
      go();
    }
  }
}

function showMark(button, mark) {
  button.classList.toggle("marked", mark === true);
  button.classList.toggle("checked", mark === "check");
  showRun(button.dataset.lookup);
}

// A grammar point marked as a whole is drawn as one highlight where its units touch: touching
// units lose their inner corners, and a unit right after a space reaches back over it
// (run-gap). Units with other text between them (a number, another word) are separate pieces
// with their own round corners. A unit of a grammar point marked on its own (a word tapped by
// itself) keeps its own highlight.
let groupOf = new Map();

function indexGroups() {
  groupOf = new Map();
  for (const { group } of Object.values(data.constructions ?? {})) {
    if (group.length > 1) for (const unit of group) groupOf.set(unit, group);
  }
}

// How `later` follows `earlier` on the page: "touching" (nothing between them), "space" (the
// end of one eojeol and the start of the next), or null (something else stands between).
function joint(earlier, later) {
  if (!earlier || !later) return null;
  if (earlier.nextSibling === later) return "touching";
  const acrossSpace = earlier.parentElement !== later.parentElement
    && earlier.parentElement.lastChild === earlier
    && later.parentElement.firstChild === later
    && earlier.parentElement.nextElementSibling === later.parentElement;
  return acrossSpace ? "space" : null;
}

function showRun(word) {
  const group = groupOf.get(word);
  const button = flow.querySelector(`[data-lookup="${word}"]`);
  if (!button) return;
  const mark = state.marked[word];
  const whole = Boolean(group && mark && group.every((unit) => state.marked[unit] === mark));
  const index = whole ? group.indexOf(word) : -1;
  const unit = (position) => flow.querySelector(`[data-lookup="${group[position]}"]`);
  const before = index > 0 ? joint(unit(index - 1), button) : null;
  const after = whole && index < group.length - 1 ? joint(button, unit(index + 1)) : null;
  button.classList.toggle("run", whole);
  button.classList.toggle("run-first", whole && !before);
  button.classList.toggle("run-last", whole && !after);
  button.classList.toggle("run-gap", before === "space");
}

// The units a tap on `word` looks up: a grammar point of several units (-기도 전에) is one.
function lookupUnits(word) {
  const group = data.constructions?.[word]?.group;
  return group && group.length > 1 ? group : [word];
}

function setMark(units, mark) {
  for (const unit of units) state.marked[unit] = mark;
  for (const unit of units) {
    const button = flow.querySelector(`[data-lookup="${unit}"]`);
    if (button) showMark(button, mark);
  }
  save(storageKey, state);
}

// Logs a tap, undo or check; a grammar point's names all of its units.
function recordMark(kind, word, units) {
  record(kind, units.length > 1 ? { word, construction: units } : { word });
}

// A tap looks the word up. Reopening a word marked "just checking" shows it again without a new
// tap; the check button then shows pressed, and pressing it again turns the check into a tap.
function tap(word, button) {
  closeGloss();
  const units = lookupUnits(word);
  const checked = state.marked[word] === "check";
  if (!checked) {
    setMark(units, true);
    recordMark("tap", word, units);
  }
  opened = button;
  opened.dataset.word = word;
  element("check-lookup").setAttribute("aria-pressed", String(checked));
  const { lemma, label, meanings, meaning_found, description } = data.words[word];
  const construction = data.constructions?.[word];
  element("reading-lemma").textContent = construction?.form || lemma;
  element("reading-kind").textContent = units.length > 1 ? "grammar point" : label;
  // The meaning in this passage, when one was written, comes first; the dictionary's list is
  // folded under it and opens when the popup is tapped.
  const context = data.context?.[word];
  const contextLine = element("reading-context");
  contextLine.textContent = context ?? "";
  contextLine.hidden = !context;
  const definitions = element("reading-meanings");
  definitions.textContent = meanings.join(" · ");
  definitions.hidden = Boolean(context);
  const more = element("reading-more");
  more.hidden = !context || !meaning_found;
  more.textContent = "▾";
  gloss.hidden = false;
  definitions.scrollTop = 0;
  const bounds = surface.getBoundingClientRect();
  const line = button.getBoundingClientRect();
  const below = line.bottom - bounds.top + 8;
  const above = line.top - bounds.top - gloss.offsetHeight - 8;
  const top = below + gloss.offsetHeight <= bounds.height ? below : above;
  gloss.style.top = `${Math.max(0, top)}px`;
  record("gloss", {
    word,
    meaning_shown: meaning_found || Boolean(context),
    description_shown: Boolean(description),
  });
}

// Tapping the bubble opens the dictionary's list under the meaning in context, and folds it
// away again; the arrow shows which way it goes.
gloss.addEventListener("click", (event) => {
  const more = element("reading-more");
  if (event.target.closest("button") || more.hidden) return;
  const definitions = element("reading-meanings");
  definitions.hidden = !definitions.hidden;
  more.textContent = definitions.hidden ? "▾" : "▴";
});

element("undo-lookup").addEventListener("click", () => {
  if (!opened) return;
  const word = opened.dataset.word;
  const units = lookupUnits(word);
  setMark(units, false);
  recordMark("undo", word, units);
  closeGloss(true);
});

// "Just checking": the tap confirmed a guess. The word keeps an outline (it was looked up), and
// the learner model reads the check as knowing the word. The bubble closes: the check is the
// acknowledgement.
element("check-lookup").addEventListener("click", () => {
  if (!opened) return;
  const word = opened.dataset.word;
  const units = lookupUnits(word);
  const undoCheck = state.marked[word] === "check";
  setMark(units, undoCheck ? true : "check");
  recordMark(undoCheck ? "tap" : "check", word, units);
  closeGloss(true);
});

element("close-gloss").addEventListener("click", () => closeGloss(true));
element("open-reader-menu").addEventListener("click", () => {
  closeGloss();
  flags.cancel();
  const openNow = quizOpen();
  element("stop-quiz").hidden = !openNow;
  // Sync ends in a reload, which would drop an open quiz (as an app update never reloads over
  // it); with nothing open the reader comes back to this page.
  element("sync").hidden = openNow;
  menu.showModal();
  syncReadingClock();
});
menu.addEventListener("close", syncReadingClock);
// The status line shows how the sync is going; the menu closes so that it can be seen.
syncButton(element("sync"), (text) => {
  menu.close();
  status.textContent = text;
});
// Later, in the quiz: the reading goes on and the questions not yet answered stay unasked.
element("stop-quiz").addEventListener("click", () => {
  menu.close();
  leaveQuiz();
});
menu.addEventListener("click", (event) => {
  const button = event.target.closest("[data-chapter]");
  if (!button) return;
  menu.close();
  const chapter = Number(button.dataset.chapter);
  if (data && data.chapter !== chapter) void openChapter(data.book, chapter, "start");
});
bookSelect.addEventListener("change", () => {
  const chosen = bookSelect.value;
  menu.close();
  closeReadBefore();
  if (chosen !== data?.book) openBook(chosen);
});
document.addEventListener("keydown", (event) => {
  if (menu.open) return;
  if (flags.open()) { // the arrow keys belong to the note being typed
    if (event.key === "Escape") flags.cancel();
    return;
  }
  if (event.key === "Escape") closeGloss(true);
  if (event.key === "ArrowLeft") turn(-1);
  if (event.key === "ArrowRight") turn(1);
});

let gesture;
let suppressClickUntil = 0;
const HOLD_MS = 500; // a press this long on a word starts a flag
const HOLD_SLACK_PX = 10; // how far the finger may wander during it
let hold; // the timer of a press that may become a flag
let held = false; // this press became a flag: its release is neither a lookup nor a page turn
let heldPointerId; // the finger dragging out the highlight while `held`
// The place in `groups` of the eojeol that `target` is in, if it is in one.
const groupIndexAt = (target) => {
  const group = target?.closest?.(".reading-group");
  return group ? Number(group.dataset.index) : undefined;
};
// Whether the eojeol `index` is on the page shown: a flag never reaches over a page turn.
const onShownPage = (index) => index >= pages[current].start && index < pages[current].end;

// The lifted finger ends the drag: the highlight stays and the panel opens for it.
function endHeldPress() {
  held = false;
  suppressClickUntil = performance.now() + 350;
  flags.showPanel();
}
surface.addEventListener("pointerdown", (event) => {
  if (!event.isPrimary || event.button !== 0 || gloss.contains(event.target)) return;
  suppressClickUntil = 0;
  gesture = { id: event.pointerId, x: event.clientX, y: event.clientY };
  held = false;
  clearTimeout(hold);
  const index = groupIndexAt(event.target);
  if (index === undefined || !gloss.hidden) return;
  hold = setTimeout(() => {
    held = true;
    heldPointerId = gesture.id;
    gesture = undefined;
    flags.start(index);
    navigator.vibrate?.(10);
  }, HOLD_MS);
});
surface.addEventListener("pointermove", (event) => {
  if (held && event.pointerId === heldPointerId) {
    // Between words, or outside the text, the highlight keeps its last range.
    const index = groupIndexAt(document.elementFromPoint(event.clientX, event.clientY));
    if (index !== undefined && onShownPage(index)) flags.extend(index);
    return;
  }
  if (gesture?.id !== event.pointerId) return;
  const moved = Math.hypot(event.clientX - gesture.x, event.clientY - gesture.y);
  if (moved > HOLD_SLACK_PX) clearTimeout(hold);
});
// Once a hold has started, the finger's movement belongs to the highlight and not to scrolling.
// The browser decides at the first movement past its own slop whether the touch is a scroll, so
// the listener must not be passive.
surface.addEventListener("touchmove", (event) => {
  if (held) event.preventDefault();
}, { passive: false });
surface.addEventListener("pointercancel", (event) => {
  clearTimeout(hold);
  gesture = undefined;
  if (held && event.pointerId === heldPointerId) endHeldPress();
});
// A held press must not open the phone's own menu for the word under the finger.
surface.addEventListener("contextmenu", (event) => {
  if (held || flags.open() || event.pointerType === "touch") event.preventDefault();
});
surface.addEventListener("pointerup", (event) => {
  clearTimeout(hold);
  if (held) {
    if (event.pointerId === heldPointerId) endHeldPress();
    return;
  }
  if (gesture?.id !== event.pointerId) return;
  const x = event.clientX - gesture.x;
  const y = event.clientY - gesture.y;
  gesture = undefined;
  if (Math.abs(x) < 45 || Math.abs(x) < 1.4 * Math.abs(y)) return;
  suppressClickUntil = performance.now() + 350;
  turn(x < 0 ? 1 : -1);
});
surface.addEventListener("click", (event) => {
  if (performance.now() < suppressClickUntil && event.detail) {
    event.stopImmediatePropagation();
    return;
  }
  // While a passage is being flagged, a tap on a word stretches the highlight to it and is
  // never a lookup; the panel's own buttons work as usual.
  if (flags.open()) {
    if (flagPanel.contains(event.target)) return;
    event.stopImmediatePropagation();
    event.preventDefault();
    const index = groupIndexAt(event.target);
    if (index !== undefined && onShownPage(index)) flags.extend(index);
    return;
  }
  // With a bubble open, a tap anywhere outside it only closes it: it never looks up the word
  // under the finger (the capture phase stops the click before it reaches the word).
  if (!gloss.hidden && !gloss.contains(event.target)) {
    event.stopImmediatePropagation();
    event.preventDefault();
    closeGloss();
  }
}, true);

function setSize(size) {
  textSize = Math.min(2, Math.max(0.9, size));
  flow.style.setProperty("--reading-size", `${textSize}rem`);
  save("reader:text-size", textSize);
}

element("smaller").addEventListener("click", () => { setSize(textSize - 0.1); paginate(); });
element("larger").addEventListener("click", () => { setSize(textSize + 0.1); paginate(); });
for (const option of menu.querySelectorAll("[name=alignment]")) {
  option.checked = option.value === alignment;
  option.addEventListener("change", () => {
    alignment = option.value;
    flow.style.textAlign = alignment;
    save("reader:alignment", alignment);
    paginate();
  });
}

function readingPreference(control, storage, fallback, apply) {
  const select = element(control);
  const saved = read(storage, fallback);
  select.value = [...select.options].some(({ value }) => value === saved) ? saved : fallback;
  apply(select.value);
  select.addEventListener("change", () => {
    apply(select.value);
    save(storage, select.value);
    paginate();
  });
}

readingPreference("reader-spacing", "reader:spacing", "1.65", (value) => {
  flow.style.setProperty("--reading-spacing", value);
});
readingPreference("reader-font", "reader:font", "serif", (value) => { flow.dataset.font = value; });
readingPreference("reader-gloss", "reader:gloss", "inline", (value) => { flow.dataset.gloss = value; });

document.addEventListener("visibilitychange", () => {
  record(document.hidden ? "hidden" : "visible");
  // Coming back to the reader is a good moment to pick up a server update: nothing is open.
  if (!document.hidden && !quizOpen() && !flags.open()) void reloadIfOutOfDate();
});
window.addEventListener("online", sendQueued);
window.addEventListener("online", sendFlags);
setSize(textSize);
flow.style.textAlign = alignment;
new ResizeObserver(paginate).observe(viewport);
document.fonts.ready.then(paginate);
// Web fonts arrive in character ranges as pages need them: lay the pages out again when one does,
// once an open bubble is closed (laying out closes it).
document.fonts.addEventListener("loadingdone", () => {
  if (gloss.hidden) paginate();
  else layoutPending = true;
});
void sendQueued();
void sendFlags();
// Asked once, before the first page of a book: the server serves no page of it without an answer.
let askedAbout; // the book the question is about, while it is shown

function askReadBefore(book) {
  leaveQuiz();
  opening += 1; // a section still on its way is not opened under the question
  loading = false;
  closeGloss();
  endOfText.hidden = true;
  askedAbout = book;
  const { title } = library.books[book];
  element("read-before-question").textContent = `Have you read ${title} before?`;
  // Nothing of the book open until now is shown beside the question.
  document.title = title;
  element("reading-title").textContent = "";
  contents.replaceChildren();
  bookSelect.value = book;
  status.textContent = "";
  readBefore.hidden = false;
  syncReadingClock();
}

function closeReadBefore() {
  if (readBefore.hidden) return;
  readBefore.hidden = true;
  if (data) { // the page under the question is on screen again
    nameOpenSection();
    if (visiblePage) showPageNumber();
  }
  syncReadingClock();
}

readBefore.addEventListener("click", async (event) => {
  const answer = event.target.closest("[data-read-before]")?.dataset.readBefore;
  if (!answer) return;
  const book = askedAbout;
  const response = await fetch(`${base}/books/${book}/read-before`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ read_before: answer === "yes" }),
  }).catch(() => null);
  if (response?.ok) library.books[book].answered = true;
  if (readBefore.hidden || askedAbout !== book) return; // another book was chosen meanwhile
  if (!response?.ok) {
    status.textContent = "Couldn’t save the answer. Try again.";
    return;
  }
  closeReadBefore();
  openBook(book);
});

function openBook(book) {
  const { answered, chapters, resume, first } = library.books[book];
  if (!answered) {
    askReadBefore(book);
    return;
  }
  const saved = read(resumeKey(book), resume ?? first);
  if (Number.isInteger(saved) && saved >= chapters.length) {
    // the reader's place is a section not ready yet: wait there rather than go back to the start
    bookSelect.value = book;
    status.textContent = "The next section is not ready yet.";
    return;
  }
  void openChapter(book, saved >= 0 ? saved : first);
}

const bookIds = Object.keys(library.books);
if (bookIds.length) {
  const last = read(stateKey("book"), library.active);
  openBook(bookIds.includes(last) ? last : bookIds[0]);
}
