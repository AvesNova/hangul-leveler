// The word block between two sections, or of what is due now when the reader asks for it from
// the menu: a panel over the page that shows one word at a time.
// The server decides every item, so there is no plan as in the vocabulary quiz: this script
// asks for the item, walks its screens with the quiz's screen components (quiz_screens.js),
// posts what the reader did with the screen timeline (quiz_timeline.js) and gets the next
// item in the reply. Every item is the same: the word with the four answers and, when its
// list of screens has a reveal, the meaning with the two second taps; the script knows
// nothing else about it. "Change the last answer" in the reader's menu shows the item
// answered before, as Back does on the quiz page; a change made there is posted as a
// correction. The card's flag ("this item seems odd") is made on the item on show or on
// the previous one, and is posted the same way. No model or scheduling logic lives here.
"use strict";

import { base } from "/static/reader_mode.js";
import {
  CHOICE_OF, SCREENS, clearItem, editPrevious, newResponses, setInactive, showDictionary, showFlag,
} from "/static/quiz_screens.js";
import { Timeline, localIsoNow } from "/static/quiz_timeline.js";
import { postJson } from "/static/quiz_queue.js";

const element = (id) => document.getElementById(id);
const SLOW_MS = 400; // the panel appears only if the first item takes longer than this
const NOT_SAVED = "Could not save. Tap again.";
const SAVING_SHOWN_AFTER_MS = 300; // a wait for the server says so once it is this long
const SAVING = "Saving\u2026";

let open = false;
let finished = null;
let itemShown = false; // whether the block on show has shown an item
let startedAt = ""; // local ISO time the block was opened on this page
// The item on show: {showing, word, follow_up: {screens, meaning, dictionary_meaning}}.
let item = null;
// The item answered before it: {item, responses: {answer, self_grade}} (its two taps).
let previous = null;
let responses = null;
let timeline = null; // when each screen of the item on show was shown and answered
let screenIndex = 0;
let unsent = null; // the finished item's answer, kept until the server has taken it
let editing = false; // the previous item is being changed (the Back screen)
let busy = false; // a request is under way: taps wait for it
let corrections = []; // changes to the previous item that the server has not taken yet
let flags = []; // flags the server has not taken yet
let flagStates = {}; // showing -> {flagged, note}: what the card shows of each item's flag
let flagNumber = 0;
let flagsSending = null; // the exchange that is sending the waiting flags

export function wordBlockOpen() {
  return open;
}

const showStatus = (text) => { element("word-block-status").textContent = text; };

// Closes the panel; `message` (for the reader's status line) says why nothing was shown.
function close(message) {
  if (!open) return;
  open = false;
  element("word-block").hidden = true;
  element("word-block-session").hidden = true;
  showStatus("");
  item = previous = unsent = null;
  corrections = [];
  flags = [];
  flagStates = {};
  const done = finished;
  finished = null;
  done(message, itemShown);
}

// Posts to the block and returns the reply; throws when the server did not take it
// (`refused`: it answered that it never will, so sending again cannot help).
async function post(action, body) {
  const response = await postJson(`${base}/word-block/${action}`, body);
  if (!response.ok) {
    const refused = response.status >= 400 && response.status < 500;
    throw Object.assign(new Error(`word block ${action}: ${response.status}`), { refused });
  }
  return response.json();
}

const FAULT_SHOWN_MS = 4000; // how long a fault of the app stays on screen before reading goes on
const unlessRefused = (error) => { if (!error.refused) throw error; };

const blockUrl = (content) =>
  `${base}/books/${encodeURIComponent(content.book)}/chapters/${content.chapter}/word-block`;

// Opens the block after the section `content` once `ready` has resolved; `onFinished(message,
// shown)` runs when the block is over, when there is none, and when the server cannot be
// reached; `shown` says whether the block showed an item.
export function openWordBlock(content, onFinished, ready) {
  const request = () => fetch(blockUrl(content), { cache: "no-store" });
  return openBlock(request, onFinished, ready, false);
}

// Opens a block of the cards due now, asked for from the menu on the page of section `content`
// that begins at eojeol `position`; the reader comes back to that page. When nothing is due or
// the server cannot be reached, no panel opens and `onFinished(message)` gets a line that
// says so.
export function studyNow(content, position, onFinished, ready) {
  const request = () => postJson(`${blockUrl(content)}/study-now`, { position });
  return openBlock(request, onFinished, ready, true);
}

async function openBlock(request, onFinished, ready, fromMenu) {
  open = true;
  itemShown = false;
  finished = onFinished;
  await ready;
  const slow = setTimeout(() => {
    if (!open || item) return;
    showStatus("Preparing words…");
    element("word-block").hidden = false;
  }, SLOW_MS);
  let step;
  try {
    const response = await request();
    if (!response.ok) throw new Error(`word block: ${response.status}`);
    step = await response.json();
  } catch {
    // After a section reading simply goes on; from the menu the reader asked, so say so.
    return close(fromMenu ? "Could not open the cards" : undefined);
  } finally {
    clearTimeout(slow);
  }
  if (fromMenu && step.done) return close("No cards due");
  // Outside the try: an error in showing an item is a fault of the app, and it must not look
  // like a section without a block.
  startedAt = localIsoNow();
  try {
    take(step);
  } catch (error) {
    console.error(error);
    element("word-block-session").hidden = true;
    element("word-block").hidden = false;
    showStatus(`The word cards could not be shown: ${error.message}. Reading goes on.`);
    setTimeout(close, FAULT_SHOWN_MS);
  }
}

// A step from the server: the next item with the one before it, or the end of the block.
function take(step) {
  if (!open) return;
  if (step.done) return close();
  ({ item, previous } = step);
  showItem();
}

// ---- one item: walk its screens ----------------------------------------------------------

function showItem() {
  itemShown = true;
  responses = newResponses();
  timeline = new Timeline(startedAt);
  screenIndex = 0;
  unsent = null;
  editing = false;
  clearItem(item);
  showDictionary(item, (action) => timeline.act(action));
  showItemFlag(item);
  showStatus("");
  element("word-block-session").hidden = false;
  element("word-block").hidden = false;
  showScreen();
}

function showScreen() {
  const screenName = item.follow_up.screens[screenIndex];
  timeline.show(screenName);
  SCREENS[screenName](item, responses, advance);
}

// A screen is done. After the last one the answer is sent; if sending fails the screen stays
// and the next tap sends the same answer again, so none is lost and none goes on unsaved.
function advance(button) {
  if (busy) return;
  button?.classList.add("selected"); // the tap was taken, even while the server is waited for
  if (!unsent) {
    const screens = item.follow_up.screens;
    timeline.answer(CHOICE_OF[screens[screenIndex]](responses));
    screenIndex += 1;
    if (screenIndex < screens.length) return showScreen();
    // The first tap and, when the item had a reveal, the second.
    unsent = {
      showing: item.showing, answer: responses.answer,
      self_grade: responses.self_grade ?? null, screen_times: timeline.toRecord(),
    };
  }
  whileBusy(sendAnswer);
}

// Runs one exchange with the server; a failure leaves the screen as it is and says so.
// While it runs the buttons look inactive (taps are dropped) and, after a moment, the status
// line says the page is saving.
async function whileBusy(exchange) {
  if (busy) return;
  busy = true;
  showStatus("");
  setInactive(true);
  const saying = setTimeout(() => showStatus(SAVING), SAVING_SHOWN_AFTER_MS);
  try {
    await exchange();
    if (element("word-block-status").textContent === SAVING) showStatus("");
  } catch {
    showStatus(NOT_SAVED);
    setInactive(false); // the screen stays, and the next tap sends again
  } finally {
    clearTimeout(saying);
    busy = false;
  }
}

async function sendAnswer() {
  await flagsSent();
  await sendCorrections();
  take(await post("answer", unsent));
}

// ---- back: fix a misclick on the previous item -------------------------------------------

function recordCorrection(field, old, value) {
  // The clock's milliseconds tell the corrections of one item apart, also after a reload.
  corrections.push({
    showing: previous.item.showing, field, new: value, number: Date.now(), time: localIsoNow(),
  });
}

// Sends the waiting corrections in order. One the server refuses for good (4xx) is dropped;
// a network or server failure throws and the correction stays waiting.
async function sendCorrections() {
  while (corrections.length) {
    const response = await postJson(`${base}/word-block/correction`, corrections[0]);
    if (response.status >= 500) throw new Error(`word block correction: ${response.status}`);
    corrections.shift();
  }
}

// ---- the flag of the card ------------------------------------------------------------------

// Shows the flag of `shownItem` on the card; a change is kept and sent with the next exchange,
// and at once when the server can be reached.
function showItemFlag(shownItem) {
  showFlag(flagStates[shownItem.showing], (flagged, note) => {
    flagStates[shownItem.showing] = { flagged, note };
    // Date.now() tells the flags of one item apart, also after a reload; never twice the same.
    flagNumber = Math.max(flagNumber + 1, Date.now());
    const flag = { showing: shownItem.showing, flagged, note, number: flagNumber };
    flags.push({ ...flag, time: localIsoNow() });
    flagsSent();
  });
}

// The waiting flags have been tried. A flag is a note: one that could not be sent stays
// waiting and never holds back an answer or the way out of the block.
const flagsSent = () => sendFlags().catch(() => {});

// Sends the waiting flags in order. One the server refuses for good (4xx) is dropped; a
// network or server failure throws and the flag stays waiting. One exchange runs at a time.
function sendFlags() {
  flagsSending ??= (async () => {
    try {
      while (flags.length) {
        const response = await postJson(`${base}/word-block/flag`, flags[0]);
        if (response.status >= 500) throw new Error(`word block flag: ${response.status}`);
        flags.shift();
      }
    } finally {
      flagsSending = null;
    }
  })();
  return flagsSending;
}

// Whether the last answer can be changed now: on the first screen of an item with one before it.
// The reader's menu shows its entry by this when it opens.
export function canChangeLastAnswer() {
  return open && !busy && !editing && screenIndex === 0 && Boolean(previous);
}

// Reopens the previous item to fix a misclick; the reader's menu offers it.
export function changeLastAnswer() {
  if (!canChangeLastAnswer()) return;
  editing = true;
  showStatus("");
  // Continue: the server takes the changes first, since they can change what comes next.
  const leaveEdit = () => whileBusy(async () => { await sendCorrections(); showItem(); });
  editPrevious(previous.item, previous.responses, recordCorrection, leaveEdit);
  showItemFlag(previous.item);
}

// ---- later: go on reading; the block ends and what is left stays due ------------------------

// Leaves the block for the reading; the reader's menu offers it while a block is open.
export function leaveWordBlock() {
  if (!open || !item) return;
  whileBusy(async () => {
    // An answer that had not gone out yet is sent first. Whatever the server refuses for
    // good is let go: the reader is never held in the block.
    if (unsent) await sendAnswer().catch(unlessRefused);
    if (!open) return;
    await flagsSent();
    await sendCorrections();
    await post("later", { showing: item.showing }).catch(unlessRefused);
    close();
  });
}
