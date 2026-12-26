// The word block between two sections, or of what is due now when the reader asks for it from
// the menu: a panel over the page that shows one word at a time.
// The server decides every item, so there is no plan as in the vocabulary quiz. What is sent,
// when it is sent again and which item is on show is word_block_flow.js (tested on its own);
// this script gives it the browser and draws: it walks each item's screens with the quiz's
// screen components (quiz_screens.js) and the screen timeline (quiz_timeline.js), marks a tap
// the page cannot act on yet ("Saving…" after a moment), says when the server cannot be
// reached, with a way to go on reading, and shows what went wrong in a notice that stays until
// it is dismissed. Every item is the same: the word with the four answers
// and, when its list of screens has a reveal, the meaning with the two second taps; the script
// knows nothing else about it. "Change the last answer" in the reader's menu shows the item
// answered before, as Back does on the quiz page; a change made there is sent as a correction.
// The card's flag ("this item seems odd") is made on the item on show or on the previous one.
// No model or scheduling logic lives here.
"use strict";

import { base, stateKey } from "/static/reader_mode.js";
import {
  CHOICE_OF, SCREENS, clearItem, editPrevious, newResponses, setInactive, showDictionary, showFlag,
} from "/static/quiz_screens.js";
import { Timeline, localIsoNow } from "/static/quiz_timeline.js";
import { postJson, storage } from "/static/quiz_queue.js";
import { UNREACHABLE, WordBlockFlow } from "/static/word_block_flow.js";

const element = (id) => document.getElementById(id);
const SLOW_MS = 400; // the panel appears only if the first item takes longer than this
const SAVING_SHOWN_AFTER_MS = 300; // a wait for the server says so once it is this long
const SAVING = "Saving…";
const FAULT_SHOWN_MS = 4000; // how long a fault of the app stays on screen before reading goes on

let finished = null;
let startedAt = ""; // local ISO time the block was opened on this page
let slowTimer = null;
let savingTimer = null;
let item = null; // the item on show, as the flow gave it
let responses = null;
let timeline = null; // when each screen of the item on show was shown and answered
let screenIndex = 0;
let editing = false; // the previous item is being changed (the Back screen)
let flagStates = {}; // showing -> {flagged, note}: what the card shows of each item's flag
let flagNumber = 0;
let unreachable = false; // a send failed: the status line says so, with the way out
let status = ""; // what the status line says otherwise

// The status line; while the server cannot be reached it says that, whatever else happens.
const showStatus = (text) => {
  status = text;
  element("word-block-status").textContent = unreachable ? UNREACHABLE : text;
};
const showPanel = () => { element("word-block").hidden = false; };

const view = {
  preparing() {
    startedAt = localIsoNow();
    clearTimeout(slowTimer);
    slowTimer = setTimeout(() => {
      if (!flow.open || item) return;
      showStatus("Preparing words…");
      showPanel();
    }, SLOW_MS);
  },
  unreachable(on) {
    unreachable = on;
    element("word-block-go-on").hidden = !on;
    showStatus(status);
    if (on) showPanel();
  },
  notice(message) {
    const text = element("word-block-notice-text");
    text.textContent = text.textContent ? `${text.textContent}\n${message}` : message;
    element("word-block-notice").hidden = false;
  },
  show(shownItem) {
    clearTimeout(slowTimer);
    item = shownItem;
    showItem();
  },
  waiting(on) {
    clearTimeout(savingTimer);
    if (!on) return;
    setInactive(true);
    savingTimer = setTimeout(() => showStatus(SAVING), SAVING_SHOWN_AFTER_MS);
  },
  fault(error) {
    console.error(error);
    clearTimeout(slowTimer);
    element("word-block-session").hidden = true;
    showPanel();
    showStatus(`The word cards could not be shown: ${error.message}. Reading goes on.`);
    const block = flow.block;
    setTimeout(() => { if (flow.block === block) flow.close(); }, FAULT_SHOWN_MS);
  },
  closed(message, ended) {
    clearTimeout(slowTimer);
    clearTimeout(savingTimer);
    element("word-block").hidden = true;
    element("word-block-session").hidden = true;
    element("word-block-go-on").hidden = true;
    showStatus("");
    item = null;
    editing = false;
    flagStates = {};
    const done = finished;
    finished = null;
    done?.(message, ended);
  },
};

const flow = new WordBlockFlow(
  {
    post: (action, body) => postJson(`${base}/word-block/${action}`, body),
    // storage is the only copy of what waits, so a write that fails must say so
    storage: { read: storage.read, write: storage.writeOrThrow },
    setTimeout: (work, ms) => setTimeout(work, ms),
    clearTimeout: (timer) => clearTimeout(timer),
    now: () => Date.now(),
  },
  {
    outbox: stateKey("word-block-outbox"),
    flags: stateKey("word-block-flags"),
  },
  view,
);
window.addEventListener("online", () => flow.retryNow());
flow.retryNow(); // what a reload left waiting
element("word-block-go-on").addEventListener("click", () => flow.leave());
element("word-block-notice-dismiss").addEventListener("click", () => {
  element("word-block-notice").hidden = true;
  element("word-block-notice-text").textContent = "";
});
// another tab sent and removed an entry this page waits on: the cards went on there
window.addEventListener("storage", () => flow.checkTaken());

export function wordBlockOpen() {
  return flow.open;
}

const blockUrl = (content) =>
  `${base}/books/${encodeURIComponent(content.book)}/chapters/${content.chapter}/word-block`;

// Opens the block after the section `content` once `ready` has resolved; `onFinished(message,
// ended)` runs when the block is over, when there is none, and when the reader goes on while
// the server cannot be reached; `ended` says whether the block showed an item and came to its
// end (false when it was stopped by what cannot happen in normal use).
export function openWordBlock(content, onFinished, ready) {
  const request = () => fetch(blockUrl(content), { cache: "no-store" });
  return openBlock(request, onFinished, ready, false);
}

// Opens a block of the cards due now, asked for from the menu on the page of section `content`
// that begins at eojeol `position`; the reader comes back to that page. When nothing is due,
// no panel opens and `onFinished(message)` gets a line that says so.
export function studyNow(content, position, onFinished, ready) {
  const request = () => postJson(`${blockUrl(content)}/study-now`, { position });
  return openBlock(request, onFinished, ready, true);
}

async function openBlock(request, onFinished, ready, fromMenu) {
  finished = onFinished;
  await ready;
  try {
    await flow.openBlock(request, fromMenu);
  } catch (error) {
    view.fault(error); // a fault of the app, which must not look like a section without a block
  }
}

// ---- one item: walk its screens ----------------------------------------------------------

function showItem() {
  responses = newResponses();
  timeline = new Timeline(startedAt);
  screenIndex = 0;
  editing = false;
  clearTimeout(savingTimer);
  clearItem(item);
  showDictionary(item, (action) => timeline.act(action));
  showItemFlag(item);
  showStatus("");
  element("word-block-session").hidden = false;
  showPanel();
  showScreen();
}

function showScreen() {
  const screenName = item.follow_up.screens[screenIndex];
  timeline.show(screenName);
  SCREENS[screenName](item, responses, advance);
}

// A screen is done. After the last one the flow takes the answer: it shows the item it holds,
// or the page waits for the server (taps are then dropped, the tapped button stays marked).
function advance(button) {
  if (!flow.open || flow.answered) return;
  const screens = item.follow_up.screens;
  timeline.answer(CHOICE_OF[screens[screenIndex]](responses));
  screenIndex += 1;
  if (screenIndex < screens.length) return showScreen();
  button?.classList.add("selected");
  flow.answer({
    showing: item.showing, answer: responses.answer,
    self_grade: responses.self_grade ?? null, screen_times: timeline.toRecord(),
  });
}

// ---- back: fix a misclick on the previous item -------------------------------------------

function recordCorrection(field, old, value) {
  // The clock's milliseconds tell the corrections of one item apart, also after a reload.
  flow.correct({
    showing: flow.previous.item.showing, field, new: value, number: Date.now(), time: localIsoNow(),
  });
}

// Whether the last answer can be changed now: on the first screen of an item with one before it.
// The reader's menu shows its entry by this when it opens.
export function canChangeLastAnswer() {
  return flow.canChangeLastAnswer() && !editing && screenIndex === 0;
}

// Reopens the previous item to fix a misclick; the reader's menu offers it.
export function changeLastAnswer() {
  if (!canChangeLastAnswer()) return;
  editing = true;
  showStatus("");
  editPrevious(flow.previous.item, flow.previous.responses, recordCorrection, showItem);
  showItemFlag(flow.previous.item);
}

// ---- the flag of the card ------------------------------------------------------------------

function showItemFlag(shownItem) {
  showFlag(flagStates[shownItem.showing], (flagged, note) => {
    flagStates[shownItem.showing] = { flagged, note };
    // Date.now() tells the flags of one item apart, also after a reload; never twice the same.
    flagNumber = Math.max(flagNumber + 1, Date.now());
    flow.flag({ showing: shownItem.showing, flagged, note, number: flagNumber, time: localIsoNow() });
  });
}

// ---- later: go on reading; the block ends and what is left stays due ------------------------

// Leaves the block for the reading at once; the reader's menu offers it while a block is open.
// What waits to be sent stays stored and is sent behind it.
export function leaveWordBlock() {
  flow.leave();
}
