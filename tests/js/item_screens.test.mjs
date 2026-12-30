// The screens of an item (static/quiz_screens.js) on a stand-in for the page: what the back shows.
// Run by tests/test_study_block_page.py with `node --test`.
import assert from "node:assert/strict";
import { test } from "node:test";

// An element of the page, as far as the screens use one: attributes, children and text.
class PageElement {
  constructor(tag = "div") {
    Object.assign(this, { tag, children: [], dataset: {}, hidden: false });
    this.classList = { add() {}, remove() {}, toggle() {} };
  }
  get textContent() { return this.children.map((child) => child.textContent ?? child).join(""); }
  set textContent(value) { this.children = [value]; }
  append(...nodes) { this.children.push(...nodes); }
  prepend(...nodes) { this.children.unshift(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  querySelector() { return new PageElement(); }
}

const elements = new Map();
globalThis.document = {
  addEventListener() {},
  createElement: (tag) => new PageElement(tag),
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new PageElement());
    return elements.get(id);
  },
  querySelectorAll: () => [],
};
document.getElementById("second-row").dataset.labels = JSON.stringify({ known: {} });

const { SCREENS, clearItem, editPrevious, newResponses } =
  await import("../../src/leveler/app/static/quiz_screens.js");

const item = (word, text, marked, firstMeaning = null) => ({
  word, front: { text, marked },
  follow_up: { screens: ["answer", "reveal"], meaning: "laugh", first_meaning: firstMeaning },
});
// The parts of the back, in order: [tag, text], or a plain text.
const back = () => document.getElementById("meaning").children
  .map((part) => (part instanceof PageElement ? [part.tag, part.textContent] : part));

function reveal(shownItem) {
  clearItem(shownItem);
  SCREENS.reveal(shownItem, { ...newResponses(), answer: "known" }, () => {});
  return back();
}

test("the dictionary form stands above the meaning when the phrase writes the word otherwise", () => {
  const inflected = item("웃다", "웃는 아이.", [0, 2], "smile");
  assert.deepEqual(reveal(inflected), [["b", "웃다"], "laugh", ["span", "(smile)"]]);
  clearItem(inflected);
  editPrevious(inflected, { answer: "known", self_grade: "known" }, () => {}, () => {});
  assert.deepEqual(back()[0], ["b", "웃다"]); // also when the item is shown again
});

test("no dictionary form when the front already shows it", () => {
  assert.deepEqual(reveal(item("웃다", "아이가 웃다.", [4, 6])), ["laugh"]);
  assert.deepEqual(reveal(item("웃다", "웃다", null)), ["laugh"]);
});
