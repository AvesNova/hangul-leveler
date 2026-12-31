// The screens of an item (static/quiz_screens.js) on a stand-in for the page: what the back shows,
// and which button a number key stands for.
// Run by tests/test_study_block_page.py with `node --test`.
import assert from "node:assert/strict";
import { test } from "node:test";

// An element of the page, as far as the screens use one: attributes, children and text.
class PageElement {
  constructor(tag = "div") {
    Object.assign(this, { tag, children: [], dataset: {}, hidden: false });
    this.classList = { add() {}, remove() {}, toggle() {}, contains: () => false };
  }
  click() { this.onclick?.({ detail: 0 }); } // as from the keyboard: no press
  get textContent() { return this.children.map((child) => child.textContent ?? child).join(""); }
  set textContent(value) { this.children = [value]; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  querySelector() { return new PageElement(); }
}

// The page's clock, moved by the tests.
let now = 0;
Object.defineProperty(globalThis, "performance", { value: { now: () => now } });

const elements = new Map();
const listeners = {};
globalThis.document = {
  addEventListener(kind, listener) { listeners[kind] = listener; },
  createElement: (tag) => new PageElement(tag),
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new PageElement());
    return elements.get(id);
  },
  querySelectorAll: () => [],
};
const ANSWERS = ["unknown", "familiar", "guess", "known"];
function buttons(row, attribute, names) {
  document.getElementById(row).children = names.map((name) => {
    const button = new PageElement("button");
    button.dataset[attribute] = name;
    return button;
  });
}
buttons("answer-row", "answer", ANSWERS);
buttons("second-row", "second", ["unknown", "known"]);
document.getElementById("second-row").dataset.labels =
  JSON.stringify(Object.fromEntries(ANSWERS.map((answer) => [answer, {}])));

const { NEW_ITEM_GUARD_MS, SCREENS, clearItem, editPrevious, newResponses } =
  await import("../../src/leveler/app/static/quiz_screens.js");
const press = (key, more = {}) => listeners.keydown({ key, ...more });

const item = (word, text, marked, firstMeaning = null) => ({
  word, front: { text, marked },
  follow_up: { screens: ["answer", "reveal"], meaning: "laugh", first_meaning: firstMeaning },
});
// The parts of the back that are on show, in the template's order: [id, text].
const PARTS = [
  "phrase-english", "phrase-divider", "dictionary-form", "meaning-here", "first-meaning",
];
const back = () => PARTS.map((id) => [id, document.getElementById(id)])
  .filter(([, part]) => !part.hidden)
  .map(([id, part]) => [id, part.textContent]);
const DIVIDER = ["phrase-divider", ""];

function reveal(shownItem) {
  clearItem(shownItem);
  SCREENS.reveal(shownItem, { ...newResponses(), answer: "known" }, () => {});
  return back();
}

test("the back of a phrase: its English, the divider, then the word and its meanings", () => {
  const shown = item("웃다", "웃는 아이.", [0, 2], "smile");
  shown.follow_up.phrase_english = "a laughing child";
  const parts = [
    ["phrase-english", "a laughing child"], DIVIDER, ["dictionary-form", "웃다"],
    ["meaning-here", "laugh"], ["first-meaning", "(smile)"],
  ];
  assert.deepEqual(reveal(shown), parts);
  clearItem(shown);
  editPrevious(shown, { answer: "known", self_grade: "known" }, () => {}, () => {});
  assert.deepEqual(back(), parts); // also when the item is shown again
});

test("a phrase without English keeps the divider, and the dictionary form it already shows", () => {
  reveal(item("웃다", "웃는 아이.", [0, 2], "smile")); // leaves parts behind
  assert.deepEqual(reveal(item("웃다", "아이가 웃다.", [4, 6])),
    [DIVIDER, ["dictionary-form", "웃다"], ["meaning-here", "laugh"]]);
});

test("the back of a bare word is its meanings alone", () => {
  reveal(item("웃다", "웃는 아이.", [0, 2])); // leaves parts behind
  assert.deepEqual(reveal(item("웃다", "웃다", null)), [["meaning-here", "laugh"]]);
  assert.deepEqual(reveal(item("웃다", "웃다", null, "smile")),
    [["meaning-here", "laugh"], ["first-meaning", "(smile)"]]);
});

test("keys 1 to 4 are the four answers, once a new item has been on show for a while", () => {
  for (const [index, name] of ANSWERS.entries()) {
    const shown = item("웃다", "웃다", null);
    const responses = newResponses();
    clearItem(shown);
    SCREENS.answer(shown, responses, () => {});
    now += NEW_ITEM_GUARD_MS - 1;
    press(String(index + 1));
    assert.equal(responses.answer, undefined); // too soon after the item appeared
    now += 1;
    press("5");
    press(String(index + 1), { repeat: true });
    press(String(index + 1), { ctrlKey: true });
    assert.equal(responses.answer, undefined);
    press(String(index + 1));
    assert.equal(responses.answer, name);
  }
});

test("on the second screen key 1 is unknown and keys 2, 3 and 4 are known", () => {
  for (const [key, grade] of [["1", "unknown"], ["2", "known"], ["3", "known"], ["4", "known"]]) {
    const shown = item("웃다", "웃다", null);
    const responses = { ...newResponses(), answer: "guess" };
    clearItem(shown);
    SCREENS.reveal(shown, responses, () => {});
    press(key); // at once: the second screen has no wait
    assert.equal(responses.self_grade, grade);
  }
});

test("no key answers while the previous item is being changed", () => {
  const shown = item("웃다", "웃다", null);
  const responses = { answer: "known", self_grade: "known" };
  clearItem(shown);
  editPrevious(shown, responses, (field, old, value) => { responses[field] = value; }, () => {});
  now += NEW_ITEM_GUARD_MS;
  press("1");
  assert.deepEqual(responses, { answer: "known", self_grade: "known" });
});
