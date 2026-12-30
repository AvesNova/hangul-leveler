// The page of the study blocks: choose a length, run the block one word at a time, read why it
// ended. The server decides every item, so there is no plan as in the vocabulary quiz. What is
// sent, when it is sent again and which item is on show is study_block_flow.js (tested on its
// own); this script gives it the browser and draws: it walks each item's screens with the quiz's
// screen components (quiz_screens.js) and the screen timeline (quiz_timeline.js), marks a tap the
// page cannot act on yet ("Saving…" after a moment), says when the server cannot be reached or is
// still preparing, and shows what went wrong in a notice that stays until it is dismissed. "Back"
// shows the item answered before; a change made there is sent as a correction.
// No model or scheduling logic lives here.
"use strict";

import {
  CHOICE_OF, SCREENS, clearItem, editPrevious, newResponses, setInactive, showDictionary, showFlag,
} from "/static/quiz_screens.js";
import { Timeline, localIsoNow, timeZoneName } from "/static/quiz_timeline.js";
import { postJson, storage } from "/static/quiz_queue.js";
import { sendReading } from "/static/reader_events.js";
import { StudyBlockFlow, UNREACHABLE } from "/static/study_block_flow.js";

const element = (id) => document.getElementById(id);
const SAVING_SHOWN_AFTER_MS = 300; // a wait for the server says so once it is this long
const ASK_READINESS_AGAIN_MS = 2000;
// A request without its whole reply by then counts as failed, and is sent again. Opening a block is
// given longer: asked twice it opens two, of which the first ends at once.
const REPLY_WITHIN_MS = 20000;
const OPENED_WITHIN_MS = 60000;
const PANELS = ["start", "session", "finish"];

let startedAt = ""; // local ISO time the block was opened on this page
let savingTimer = null;
let overviewTimer = null;
let item = null; // the item on show, as the flow gave it
let responses = null;
let timeline = null; // when each screen of the item on show was shown and answered
let screenIndex = 0;
let editing = false; // the previous item is being changed (the Back screen)
let flagStates = {}; // showing -> {flagged, note}: what the card shows of each item's flag
let flagNumber = 0;
let unreachable = false; // a send failed: the status line says so
let status = ""; // what the status line says otherwise

const showPanel = (name) => {
  for (const panel of PANELS) element(panel).hidden = panel !== name;
};
const minutes = (seconds) => Math.round(seconds / 60);

// The status line; while the server cannot be reached it says that, whatever else happens.
const showStatus = (text) => {
  status = text;
  element("block-status").textContent = unreachable ? UNREACHABLE : text;
};
const showDay = (id, done, commitment) => {
  element(id).textContent = `Today: ${minutes(done)} of ${minutes(commitment)} minutes done.`;
};

// ---- the start panel ---------------------------------------------------------------------------

const lengthButtons = () => [...document.querySelectorAll("#block-lengths button")];

function showStart() {
  showPanel("start");
  void showOverview();
}

// The day so far, and whether a block can be opened: asked again while the numbers are prepared.
async function showOverview() {
  clearTimeout(overviewTimer);
  const again = () => { overviewTimer = setTimeout(showOverview, ASK_READINESS_AGAIN_MS); };
  let day;
  try {
    const url = `/study/overview?time_zone=${encodeURIComponent(timeZoneName())}`;
    const response = await fetch(url, { cache: "no-store" });
    day = await response.json();
    if (!response.ok) throw new Error(day.detail);
  } catch (error) {
    element("readiness").textContent = `Not ready: ${error.message}. Trying again…`;
    return again();
  }
  if (element("start").hidden) return;
  showDay("day", day.done_today_seconds, day.commitment_seconds);
  element("due").textContent = day.due_today === null ? ""
    : `Due today: ${day.due_today} cards, about ${minutes(day.due_today_seconds)} minutes.`;
  const ready = day.readiness === "ready";
  element("readiness").textContent = day.readiness_message ?? "";
  for (const button of lengthButtons()) button.disabled = !ready;
  const open = day.open_block;
  element("open-block").hidden = !open;
  if (open) {
    element("open-block-text").textContent =
      `A block is open: ${minutes(open.block_seconds)} of ${minutes(open.chosen_seconds)} minutes done. `
      + "Starting another ends it; what is left stays due.";
  }
  if (day.readiness === "preparing") again();
}

for (const button of lengthButtons()) {
  button.addEventListener("click", () => {
    const body = { minutes: Number(button.dataset.minutes), time_zone: timeZoneName() };
    void open(() => postJson("/study/blocks", body, within(OPENED_WITHIN_MS)));
  });
}
const within = (ms) => ({ signal: AbortSignal.timeout(ms) });
const current = () => fetch("/study/current", { cache: "no-store", ...within(REPLY_WITHIN_MS) });
element("go-on").addEventListener("click", () => void open(current));

async function open(request) {
  if (flow.open) return;
  try {
    await flow.openBlock(request);
  } catch (error) { // a fault of the app, which must not look like a block that is over
    console.error(error);
    flow.stop(`The block could not be shown: ${error.message}`);
  }
}

// ---- what the flow shows -----------------------------------------------------------------------

// No item on screen: only the status line, and the way out.
function hideItem() {
  item = null;
  element("item").hidden = true;
  element("back").hidden = true;
}

const view = {
  opening() {
    clearTimeout(overviewTimer);
    startedAt = localIsoNow();
    flagStates = {};
    element("position").textContent = "";
    element("bar").style.width = "0%";
    hideItem();
    showStatus("Opening the block…");
    showPanel("session");
  },
  preparing(trouble) {
    clearTimeout(savingTimer);
    hideItem();
    showStatus(trouble
      ? `The next word could not be chosen (${trouble}). Your answers are saved. Trying again…`
      : "Your answers are saved. The numbers are being prepared, which can take some minutes…");
  },
  unreachable(on) {
    unreachable = on;
    showStatus(status);
  },
  notice(message) {
    const text = element("notice-text");
    text.textContent = text.textContent ? `${text.textContent}\n${message}` : message;
    element("notice").hidden = false;
  },
  progress(progress) {
    const { block_seconds: done, chosen_seconds: chosen } = progress;
    element("position").textContent = `${minutes(done)} of ${minutes(chosen)} min`;
    element("bar").style.width = `${Math.min(100, (100 * done) / chosen)}%`;
  },
  show(shownItem) {
    item = shownItem;
    showItem();
  },
  waiting(on) {
    clearTimeout(savingTimer);
    if (!on) return;
    setInactive(true);
    savingTimer = setTimeout(() => showStatus("Saving…"), SAVING_SHOWN_AFTER_MS);
  },
  closed({ end, left, message }) {
    clearTimeout(savingTimer);
    showStatus("");
    hideItem();
    editing = false;
    if (left) {
      showStart(); // at once; the numbers of the day again when the server has everything
      void flow.drain().then(() => { if (!flow.open) void showOverview(); });
    } else if (end?.end_reason) {
      element("end-message").textContent = end.end_message;
      showDay("end-day", end.progress.today_seconds, end.progress.commitment_seconds);
      showPanel("finish");
    } else {
      if (message) view.notice(message);
      showStart();
    }
  },
};

const flow = new StudyBlockFlow(
  {
    post: (action, body) => postJson(`/study/${action}`, body, within(REPLY_WITHIN_MS)),
    current,
    sendReading,
    // storage is the only copy of what waits, so a write that fails must say so
    storage: { read: storage.read, write: storage.writeOrThrow },
    setTimeout: (work, ms) => setTimeout(work, ms),
    clearTimeout: (timer) => clearTimeout(timer),
    now: () => Date.now(),
  },
  { outbox: "study:outbox", flags: "study:flags" },
  view,
);
window.addEventListener("online", () => flow.retryNow());
// another tab sent and removed an entry this page waits on: the block went on there
window.addEventListener("storage", () => flow.checkTaken());
element("notice-dismiss").addEventListener("click", () => {
  element("notice").hidden = true;
  element("notice-text").textContent = "";
});
element("stop").addEventListener("click", () => flow.leave());
element("another").addEventListener("click", showStart);

// ---- one item: walk its screens ----------------------------------------------------------------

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
  element("item").hidden = false;
  showScreen();
}

function showScreen() {
  const screenName = item.follow_up.screens[screenIndex];
  element("back").hidden = !(screenIndex === 0 && flow.canChangeLastAnswer());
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
  element("back").hidden = true;
  flow.answer({
    showing: item.showing, answer: responses.answer,
    self_grade: responses.self_grade ?? null, screen_times: timeline.toRecord(),
  });
}

// ---- back: fix a misclick on the previous item -------------------------------------------------

function recordCorrection(field, old, value) {
  // The clock's milliseconds tell the corrections of one item apart, also after a reload.
  flow.correct({
    showing: flow.previous.item.showing, field, new: value, number: Date.now(), time: localIsoNow(),
  });
}

element("back").addEventListener("click", () => {
  if (editing || screenIndex !== 0 || !flow.canChangeLastAnswer()) return;
  editing = true;
  element("back").hidden = true;
  editPrevious(flow.previous.item, flow.previous.responses, recordCorrection, showItem);
  showItemFlag(flow.previous.item);
});

// ---- the flag of the card ----------------------------------------------------------------------

function showItemFlag(shownItem) {
  showFlag(flagStates[shownItem.showing], (flagged, note) => {
    flagStates[shownItem.showing] = { flagged, note };
    // Date.now() tells the flags of one item apart, also after a reload; never twice the same.
    flagNumber = Math.max(flagNumber + 1, Date.now());
    flow.flag({ showing: shownItem.showing, flagged, note, number: flagNumber, time: localIsoNow() });
  });
}

// What a reload left waiting is sent first: the day's numbers count it.
showStart();
flow.retryNow();
void flow.drain().then(() => { if (!flow.open) void showOverview(); });
