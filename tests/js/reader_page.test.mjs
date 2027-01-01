// The question before a book on the reader's page (static/reader.js), run on a stand-in for the
// browser: when it is asked, what is on the screen with it, and that the reading clock stands.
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

// An element of the page, as far as the reader uses one. Everything is laid out on one page.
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
  getBoundingClientRect() { return { left: 0, top: 0, bottom: 10, width: 300, height: 500 }; }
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

const settled = () => new Promise((resolve) => { setImmediate(() => setImmediate(resolve)); });
const html = readFileSync(new URL("templates/reader.html", APP), "utf-8");

// One section of a book, of one eojeol.
const section = (book, chapter) => ({
  book, chapter, version: "v", position: 0, marks: [], checks: [], quiz: null, following: "unknown",
  chapters: [0, 1].map((number) => `${book} section ${number}`),
  baseline_model: null, analysis_version: "a",
  paragraphs: [[[[`${book} text`, "0:0"]]]],
  words: { "0:0": { kind: "content", lemma: "말", baseline: 0.5 } },
  layout: {
    separator: "\n",
    paragraphs: [{ text: "말", length: 1 }],
    groups: [{ paragraph: 0, start: 0, end: 1 }],
    words: { "0:0": { paragraph: 0, start: 0, end: 1, surface: "말" } },
  },
});

let opened = 0;

// Opens the page on `active`. `one` and `two` have two sections, `empty` has none yet; only `one`
// has an answer, and the server holds one for the books of `answeredElsewhere` too. `held`: what
// the server waits for before it sends a section.
async function openReader(active, { answeredElsewhere = {}, held = null } = {}) {
  const books = {
    one: { answered: true, title: "One", chapters: section("one", 0).chapters, first: 0 },
    two: { answered: false, title: "Two", chapters: section("two", 0).chapters, first: 0 },
    empty: { answered: false, title: "Empty", chapters: [], first: 0 },
  };
  const page = { now: 0, events: [], posted: [], asked: [], elements: new Map() };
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
    const [, book, what, chapter] = url.match(/^\/reader\/books\/(\w+)\/([\w-]+)\/?(\d*)$/);
    if (what === "read-before") {
      page.posted.push([book, body.read_before]);
      given[book] ??= body.read_before;
      return reply(200, { read_before: given[book] });
    }
    page.asked.push([book, Number(chapter)]);
    await held;
    if (given[book] === undefined || chapter > 1) return reply(given[book] === undefined ? 409 : 404);
    return reply(200, section(book, Number(chapter)));
  };
  const later = setTimeout;
  const globals = {
    document: {
      hidden: false, title: "", fonts: { ready: Promise.resolve(), addEventListener() {} },
      addEventListener() {},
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
    ResizeObserver: class { observe() {} },
    fetch: serve,
    setTimeout: (...given) => later(...given).unref(), // a retry keeps no test running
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
