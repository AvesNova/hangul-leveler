// The reader's page (static/reader.js), run on a stand-in for the browser. The question before a
// book: when it is asked, what is on the screen with it, and that the reading clock stands. The
// gloss: each opening is logged, and its closing once, however it closes. The end of a section: the
// next one at once, or the questions at a chapter's end.
// Run by tests/test_read_before.py with `node --test`.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { test } from "node:test";

const APP = new URL("../../src/leveler/app/", import.meta.url);
registerHooks({ // the page's scripts name each other by their address on the server
  resolve: (name, context, next) =>
    next(name.startsWith("/static/") ? new URL(name.slice(1), APP).href : name, context),
});

let eojeolPerPage = Infinity; // how the stand-in lays the text out; each page is 300 wide

// An element of the page, as far as the reader uses one.
class PageElement {
  constructor({ id, hidden = false } = {}) {
    Object.assign(this, {
      id, hidden, children: [], dataset: {}, listeners: {}, options: [], value: "", open: false,
    });
    this.style = { setProperty() {} };
    this.classList = { add() {}, remove() {}, toggle() {}, contains: () => false };
  }
  get childNodes() { return this.children; }
  get textContent() { return this.children.map((child) => child.textContent ?? child).join(""); }
  set textContent(value) { this.children = value === "" ? [] : [value]; }
  append(...nodes) {
    for (const node of nodes) if (node instanceof PageElement) node.parent = this;
    this.children.push(...nodes);
  }
  replaceChildren(...nodes) { this.children = nodes; }
  remove() { this.parent.children = this.parent.children.filter((child) => child !== this); }
  setAttribute() {}
  querySelector() { return null; }
  querySelectorAll() { return []; }
  closest() { return this.dataset.readBefore ? this : null; }
  contains(other) { return other === this; }
  focus() {}
  getBoundingClientRect() {
    const left = 300 * Math.floor((this.dataset.index ?? 0) / eojeolPerPage);
    return { left, top: 0, bottom: 10, width: 300, height: 500 };
  }
  addEventListener(kind, listener) { (this.listeners[kind] ??= []).push(listener); }
  fire(kind, event = { target: this }) {
    return Promise.all((this.listeners[kind] ?? []).map((listener) => listener(event)));
  }
  showModal() { this.open = true; }
  close() {
    if (!this.open) return;
    this.open = false;
    void this.fire("close");
  }
}

const realTimeout = setTimeout; // the page is given one of its own
const settled = () => new Promise((resolve) => { setImmediate(() => setImmediate(resolve)); });
const html = readFileSync(new URL("templates/reader.html", APP), "utf-8");

// One section of a book, of `eojeol` eojeol of one word each.
const section = (book, chapter, eojeol = 1) => ({
  book, chapter, version: "v", position: 0, marks: [], checks: [], chapter_end: null,
  following: "unknown",
  chapters: [0, 1].map((number) => `${book} section ${number}`),
  baseline_model: null, analysis_version: "a",
  paragraphs: [places(eojeol).map(([word]) => [[`${book} text`, word]])],
  words: Object.fromEntries(places(eojeol).map(([word]) => [word, {
    kind: "content", lemma: "말", baseline: 0.5, label: "noun", meanings: ["word"],
    meaning_found: true, description: null,
  }])),
  layout: {
    separator: "\n",
    paragraphs: [{ text: Array(eojeol).fill("말").join(" "), length: 2 * eojeol - 1 }],
    groups: places(eojeol).map(([, place]) => place),
    words: Object.fromEntries(places(eojeol).map(([word, place]) => [word, { ...place, surface: "말" }])),
  },
});
// [word id, place] of each eojeol of a paragraph of `count`, each one syllable long.
function places(count) {
  return Array.from({ length: count }, (_, index) =>
    [`0:${2 * index}`, { paragraph: 0, start: 2 * index, end: 2 * index + 1 }]);
}

let opened = 0;

// Opens the page on `active`. `one` and `two` have two sections, `empty` has none yet; only `one`
// has an answer, and the server holds one for the books of `answeredElsewhere` too. `held`: what
// the server waits for before it sends a section. `eojeol`: of each section, `perPage` on a page.
// `chapterEnd(asked)`: what the first section holds as its chapter's end at the `asked`th request
// (or a promise of it: the server answers when it is kept). `wait`: how long a timer of the page
// waits, in ms, for one set for `ms`.
async function openReader(
  active, {
    answeredElsewhere = {}, held = null, eojeol = 1, perPage = Infinity, chapterEnd = () => null,
    wait = (ms) => ms,
  } = {},
) {
  eojeolPerPage = perPage;
  const books = {
    one: { answered: true, title: "One", chapters: section("one", 0).chapters, first: 0 },
    two: { answered: false, title: "Two", chapters: section("two", 0).chapters, first: 0 },
    empty: { answered: false, title: "Empty", chapters: [], first: 0 },
  };
  const page = { now: 0, events: [], posted: [], asked: [], answers: [], elements: new Map(), listeners: {} };
  for (const [tag, id] of html.matchAll(/<[^<>]*\bid="([^"]+)"[^<>]*>/g)) {
    page.elements.set(id, new PageElement({ id, hidden: /\shidden[\s>]/.test(tag) }));
  }
  const element = (id) => page.elements.get(id);
  element("reader-data").textContent = JSON.stringify({ books, active });
  const stored = new Map();
  const given = { one: true, ...answeredElsewhere };
  const reply = (status, body) => ({ ok: status < 400, status, json: async () => body });
  const serve = async (url, options) => {
    const body = options?.body && JSON.parse(options.body);
    if (url === "/app-version") return reply(200, { version: "v1" });
    if (url === "/reader/events") {
      page.events.push(...body.events);
      return reply(200, {});
    }
    const answered = url.match(/^\/reader\/books\/one\/chapters\/0\/(quiz|rating)$/);
    if (answered) {
      page.answers.push([answered[1], body]);
      if (answered[1] === "rating") return reply(200, {});
      return reply(200, { key: "B", correct: body.choice === "B", id: body.id });
    }
    const [, book, what, chapter] = url.match(/^\/reader\/books\/(\w+)\/([\w-]+)\/?(\d*)$/);
    if (what === "read-before") {
      page.posted.push([book, body.read_before]);
      given[book] ??= body.read_before;
      return reply(200, { read_before: given[book] });
    }
    page.asked.push([book, Number(chapter)]);
    await held;
    if (given[book] === undefined || chapter > 1) return reply(given[book] === undefined ? 409 : 404);
    const content = section(book, Number(chapter), eojeol);
    if (book === "one" && Number(chapter) === 0) {
      content.chapter_end = await chapterEnd(page.asked.filter(([, number]) => number === 0).length);
    }
    return reply(200, content);
  };
  const later = realTimeout;
  const globals = {
    document: {
      hidden: false, title: "", fonts: { ready: Promise.resolve(), addEventListener() {} },
      addEventListener: (kind, listener) => { (page.listeners[kind] ??= []).push(listener); },
      getElementById: (id) => element(id) ?? null,
      querySelector: () => ({ content: "v1" }),
      createElement: () => new PageElement(),
      createDocumentFragment: () => new PageElement(),
    },
    window: { addEventListener() {} },
    location: { pathname: "/reader", reload: () => assert.fail("the page was reloaded") },
    localStorage: {
      getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => stored.set(key, value),
    },
    performance: { now: () => page.now },
    getComputedStyle: () => ({ columnGap: "0", fontSize: "20" }),
    ResizeObserver: class {
      constructor(resized) { page.resized = resized; }
      observe() {}
    },
    fetch: serve,
    setTimeout: (run, ms) => later(run, wait(ms)).unref(), // a retry keeps no test running
  };
  for (const [name, value] of Object.entries(globals)) {
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  }
  opened += 1;
  await import(new URL(`static/reader.js?${opened}`, APP).href); // the page's state starts anew
  await settled();
  page.choose = async (book) => {
    await element("open-reader-menu").fire("click");
    element("reader-book").value = book;
    await element("reader-book").fire("change");
    await settled();
  };
  page.answer = async (answer) => {
    const button = new PageElement();
    button.dataset.readBefore = answer;
    await element("read-before").fire("click", { target: button });
    await settled();
  };
  // What the reader sees: null for what is not on the screen.
  page.screen = () => ({
    question: element("read-before").hidden ? null : element("read-before-question").textContent,
    header: element("reading-title").textContent,
    tab: document.title,
    text: element("read-before").hidden ? element("reading-text").textContent : null,
    status: element("reader-status").textContent,
  });
  page.element = element;
  // The questions at a chapter's end: null when they are not on the screen.
  page.quiz = () => (element("chapter-quiz").hidden ? null : element("quiz-question").textContent);
  page.choose_option = async (index) => {
    element("quiz-choices").children[index].onclick();
    await settled();
  };
  page.next = async (button = "quiz-next") => {
    element(button).onclick();
    await settled();
  };
  // Every page of this file shares the quiz's script: a test that leaves a quiz open stops it.
  page.stopQuiz = async () => {
    await element("stop-quiz").fire("click");
    await settled();
  };
  page.turn = async () => {
    page.press("ArrowRight");
    await settled();
  };
  page.press = (key) => page.listeners.keydown.forEach((listener) => listener({ key }));
  // A tap on the eojeol `index`; the browser hands a click to the reading surface first.
  page.tap = async (index) => {
    const button = element("reading-text").children[0].children[0].children
      .filter((child) => child instanceof PageElement)[index].children[0];
    let stopped = false;
    const click = {
      target: button, detail: 1, preventDefault() {},
      stopImmediatePropagation() { stopped = true; },
    };
    await element("reading-surface").fire("click", click);
    if (!stopped) await button.fire("click", click);
    await settled();
  };
  // The events logged so far, but for the pages shown: [kind, word, reading clock].
  page.log = () => page.events.filter(({ kind }) => kind !== "shown")
    .map(({ kind, word, elapsed_ms: at }) => [kind, word, at]);
  return page;
}

const READING_ONE = {
  question: null, header: "one section 0", tab: "one section 0 · One", text: "one text",
  status: "1 / 1",
};
const ASKED_ABOUT_TWO = {
  question: "Have you read Two before?", header: "", tab: "Two", text: null, status: "",
};

test("a book without an answer is asked about, by name, before any of it is asked for", async () => {
  const page = await openReader("two");
  assert.deepEqual(page.screen(), ASKED_ABOUT_TWO);
  assert.deepEqual([page.asked, page.events], [[], []]);
  await page.answer("no");
  assert.deepEqual(page.posted, [["two", false]]);
  assert.deepEqual(page.screen(), {
    question: null, header: "two section 0", tab: "two section 0 · Two", text: "two text",
    status: "1 / 1",
  });
  await page.choose("one");
  await page.choose("two");
  assert.equal(page.screen().question, null); // asked once
});

test("a book with an answer opens without the question", async () => {
  assert.deepEqual((await openReader("one")).screen(), READING_ONE);
});

test("nothing of the book open before is on the screen with the question", async () => {
  const page = await openReader("one");
  assert.equal(page.element("reader-chapters").children.length, 2);
  page.element("end-of-text").hidden = false; // at the end of what is written of it
  await page.choose("two");
  assert.deepEqual(page.screen(), ASKED_ABOUT_TWO);
  assert.equal(page.element("reader-chapters").children.length, 0);
  assert.equal(page.element("end-of-text").hidden, true);
  await page.choose("one"); // back, without an answer
  assert.deepEqual(page.screen(), READING_ONE);
  assert.equal(page.element("reader-chapters").children.length, 2);
  assert.deepEqual(page.posted, []);
});

test("a section still on its way does not open under the question", async () => {
  let arrive;
  const held = new Promise((resolve) => { arrive = resolve; });
  const page = await openReader("one", { held });
  assert.deepEqual(page.asked, [["one", 0]]);
  await page.choose("two");
  arrive();
  await settled();
  assert.deepEqual(page.screen(), ASKED_ABOUT_TWO);
});

test("an answer stored on another device stands, and the reader goes on to the book", async () => {
  const page = await openReader("two", { answeredElsewhere: { two: true } });
  await page.answer("no");
  assert.deepEqual([page.screen().question, page.screen().text], [null, "two text"]);
});

test("a book without a section yet says so after the answer", async () => {
  const page = await openReader("one");
  await page.choose("empty");
  assert.equal(page.screen().question, "Have you read Empty before?");
  await page.answer("yes");
  assert.deepEqual(page.screen(), {
    ...READING_ONE, status: "The next section is not ready yet.",
  });
});

test("the reading clock stands while the question is shown", async () => {
  const page = await openReader("one");
  page.now = 1000;
  await page.choose("two");
  page.now = 61_000; // a minute under the question
  await page.answer("no");
  const shown = page.events.filter(({ kind }) => kind === "shown");
  assert.deepEqual(shown.map(({ book, elapsed_ms: at }) => [book, at]), [["one", 0], ["two", 1000]]);
});

const OPENED = [["tap", "0:0", 1000], ["gloss", "0:0", 1000]];

// The page with the gloss of its first word opened at 1000, and the clock at 3000.
async function openGloss(options = {}) {
  const page = await openReader("one", { eojeol: 2, ...options });
  page.now = 1000;
  await page.tap(0);
  assert.deepEqual(page.log(), OPENED);
  assert.equal(page.element("reading-gloss").hidden, false);
  page.now = 3000;
  return page;
}

test("a gloss closed by hand is logged once, after what closed it", async () => {
  const closed = ["closed", "0:0", 3000];
  const ways = {
    "close-gloss": [closed],
    "undo-lookup": [["undo", "0:0", 3000], closed],
    "check-lookup": [["check", "0:0", 3000], closed],
    "open-reader-menu": [closed],
  };
  for (const [button, logged] of Object.entries(ways)) {
    const page = await openGloss();
    await page.element(button).fire("click");
    page.press("Escape"); // nothing is open any more
    await settled();
    assert.deepEqual(page.log(), [...OPENED, ...logged], button);
    assert.equal(page.element("reading-gloss").hidden, true);
  }
  const page = await openGloss();
  page.press("Escape");
  page.press("Escape");
  await settled();
  assert.deepEqual(page.log(), [...OPENED, closed]);
});

test("a tap outside a gloss closes it, and the next opens the other word's", async () => {
  const page = await openGloss();
  await page.tap(1);
  page.now = 4000;
  await page.tap(1);
  page.now = 5000;
  await page.tap(0);
  assert.deepEqual(page.log(), [
    ...OPENED, ["closed", "0:0", 3000], ["tap", "0:2", 4000], ["gloss", "0:2", 4000],
    ["closed", "0:2", 5000],
  ]);
});

test("a page turn closes the gloss, in the view of the page it was on", async () => {
  for (const perPage of [1, Infinity]) { // to the next page, and to the next section
    const page = await openGloss({ perPage });
    page.press("ArrowRight");
    await settled();
    assert.deepEqual(page.log(), [...OPENED, ["advance", undefined, 3000], ["closed", "0:0", 3000]]);
    const [first, ...later] = page.events.filter(({ kind }) => kind === "shown");
    assert.equal(later.length, 1);
    const closed = page.events.find(({ kind }) => kind === "closed");
    assert.deepEqual([closed.page_view, closed.chapter], [first.page_view, 0]);
  }
});

test("a new layout closes the gloss, on the page as it was laid out before", async () => {
  for (const perPage of [Infinity, 1]) { // the same pages again, and other pages
    const page = await openGloss();
    eojeolPerPage = perPage;
    page.resized();
    page.resized();
    await settled();
    assert.deepEqual(page.log(), [...OPENED, ["closed", "0:0", 3000]]);
    const shown = page.events.filter(({ kind }) => kind === "shown");
    assert.equal(shown.length, perPage === 1 ? 2 : 1);
    const { page_view: view, start, end } = page.events.find(({ kind }) => kind === "closed");
    assert.deepEqual([view, start, end], [shown[0].page_view, 0, 2]);
  }
});

test("nothing is closed where no gloss was open", async () => {
  const page = await openReader("one", { eojeol: 2, perPage: 1 });
  page.press("Escape");
  page.press("ArrowRight");
  await page.element("open-reader-menu").fire("click");
  await settled();
  assert.deepEqual(page.log(), [["advance", undefined, 0]]);
});

const chapterEnd = (questions, changes = {}) => ({
  rated: false, quiz: questions.length ? "ch00-1234" : null, answered: {},
  questions: questions.map((question) => ({ question, options: ["v", "w", "x", "y", "z"] })),
  ...changes,
});

test("a section that does not end its chapter is followed by the next with nothing between", async () => {
  const page = await openReader("one");
  const before = page.asked.length;
  await page.turn();
  assert.equal(page.quiz(), null);
  assert.equal(page.screen().text, "one text");
  assert.equal(page.screen().header, "one section 1");
  assert.deepEqual(page.answers, []);
  // and nothing of the section left is asked for again on the way
  assert.equal(page.asked.slice(before).filter(([, number]) => number === 0).length, 0);
});

test("a chapter's end asks how it was, then the quiz, a question at a time", async () => {
  const page = await openReader("one", { chapterEnd: () => chapterEnd(["first?", "second?"]) });
  await page.turn();
  assert.equal(page.quiz(), "How easy was this chapter?");
  await page.choose_option(3);
  assert.equal(page.quiz(), "How much did you enjoy it?");
  await page.choose_option(4);
  assert.equal(page.quiz(), "first?");
  const [[kind, rating]] = page.answers;
  assert.deepEqual([kind, rating.ease, rating.enjoyment], ["rating", 4, 5]);

  assert.equal(page.element("quiz-choices").children.length, 6);
  assert.equal(page.element("quiz-choices").children[5].textContent, "I don't know");
  await page.choose_option(0);
  assert.equal(page.element("quiz-outcome").textContent, "Not quite: the answer is B.");
  await page.next("quiz-misclick"); // it was a misclick
  await page.choose_option(1);
  assert.equal(page.element("quiz-outcome").textContent, "Right.");
  const [, [, wrong], [, right]] = page.answers;
  assert.deepEqual([wrong.quiz, wrong.question, wrong.choice, wrong.replaces],
    ["ch00-1234", 0, "A", null]);
  assert.deepEqual([right.question, right.choice, right.replaces], [0, "B", wrong.id]);

  await page.next();
  assert.equal(page.quiz(), "second?");
  await page.choose_option(5);
  assert.equal(page.answers.at(-1)[1].choice, null);
  await page.next();
  assert.equal(page.quiz(), "You answered 1 of 2 right.");
  await page.next(); // Continue
  assert.deepEqual([page.quiz(), page.screen().header], [null, "one section 1"]);
});

test("a chapter without a quiz is rated and the reading goes on", async () => {
  const page = await openReader("one", { chapterEnd: () => chapterEnd([]) });
  await page.turn();
  await page.choose_option(2);
  await page.choose_option(2);
  assert.deepEqual([page.quiz(), page.screen().header], [null, "one section 1"]);
  assert.deepEqual(page.answers.map(([kind]) => kind), ["rating"]);
});

test("a chapter's end that was rated and answered is not asked again", async () => {
  const answered = { 0: { choice: "A", key: "B", id: "x" } };
  const end = chapterEnd(["first?"], { rated: true, answered });
  const page = await openReader("one", { chapterEnd: () => end });
  await page.turn();
  assert.deepEqual([page.quiz(), page.screen().header], [null, "one section 1"]);
});

test("stopping the quiz leaves the rest unasked and goes on", async () => {
  const end = chapterEnd(["first?", "second?"], { rated: true });
  const page = await openReader("one", { chapterEnd: () => end });
  await page.turn();
  assert.equal(page.quiz(), "first?");
  await page.element("open-reader-menu").fire("click");
  assert.equal(page.element("stop-quiz").hidden, false);
  await page.stopQuiz();
  assert.deepEqual([page.quiz(), page.screen().header], [null, "one section 1"]);
  assert.deepEqual(page.answers, []);
});

test("a quiz made while the chapter's last section was read is asked at its end", async () => {
  // the first answer of the server was given before the quiz was made
  const made = (asked) => chapterEnd(asked === 1 ? [] : ["first?"], { rated: true });
  const page = await openReader("one", { chapterEnd: made });
  await page.turn();
  assert.equal(page.quiz(), "first?");
  await page.stopQuiz();
});

for (const when of ["while it is rated", "after it was rated"]) {
  test(`a copy of the section that comes late, ${when}, does not ask the rating again`, async () => {
    let arrive;
    const late = new Promise((resolve) => { arrive = resolve; });
    // the second copy left the server before the rating reached it, and has a quiz by now
    const sent = (asked) => (asked === 2 ? late : chapterEnd([]));
    const wait = (ms) => (ms === 2000 ? 0 : ms); // the page turn's wait for the newest copy is over
    const page = await openReader("one", { chapterEnd: sent, wait });
    await page.turn();
    await new Promise((resolve) => { realTimeout(resolve, 20); });
    assert.equal(page.quiz(), "How easy was this chapter?");
    const arrives = async () => { arrive(chapterEnd(["first?"])); await settled(); };
    await page.choose_option(3);
    if (when === "while it is rated") await arrives();
    await page.choose_option(4);
    assert.deepEqual([page.quiz(), page.screen().header], [null, "one section 1"]);
    if (when === "after it was rated") await arrives();

    page.press("ArrowLeft");
    await settled();
    assert.equal(page.screen().header, "one section 0");
    await page.turn();
    await new Promise((resolve) => { realTimeout(resolve, 20); });
    // the quiz that the late copy brought is asked, unless the rating was still on the screen
    assert.equal(page.quiz(), when === "after it was rated" ? "first?" : null);
    if (page.quiz()) await page.stopQuiz();
    assert.deepEqual(page.answers.map(([kind]) => kind), ["rating"]);
  });
}

test("a section without the field chapter_end is an error, not a section without an end", async () => {
  const page = await openReader("one", { chapterEnd: () => undefined });
  assert.match(page.screen().status, /Couldn.t open chapter/);
  assert.notEqual(page.screen().text, "one text");
});
