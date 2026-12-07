// Runs a quiz session from the plan the server sent: it walks each item's screens in order and
// posts what the learner did. No model or scoring logic lives here.
"use strict";

import {
  CHOICE_OF, INPUT_SCREENS, SCREENS, clearItem, editPrevious, newResponses,
} from "./quiz_screens.js";
import { Timeline, localIsoNow } from "./quiz_timeline.js";
import { confirmed, postJson, sleep, storage, submit } from "./quiz_queue.js";

// The session in progress: {plan, index, previous: {index, responses} | null,
// flags: {item index: {flagged, note}}, stars: {item index: true when starred}, counter: numbers the corrections and flags,
// startedAt: local ISO time the session began}.
const SESSION_KEY = "leveler.quiz.session.v2";
const element = (id) => document.getElementById(id);
const quiz = element("quiz");
const purpose = quiz.dataset.purpose;
const offersFlag = quiz.dataset.flag === "true";
const offersLearnLater = quiz.dataset.learnLater === "true";

let state = null;
let item = null;
let responses = null;
let timeline = null; // when each screen of the current item was shown and answered
let screenIndex = 0;
let submitted = false;
let shownIndex = 0; // the item on screen: the current one, or the previous one being edited
let screenName = "";
let deferred = []; // flags and corrections of the current item, sent after its answer

const saveState = () => storage.write(SESSION_KEY, state);
const showStatus = (text, isError = false) => {
  element("status").textContent = text;
  element("status").className = isError ? "error" : "note";
};

// ---- starting --------------------------------------------------------------------------

async function start(length) {
  showStatus("Starting ...");
  try {
    const response = await postJson("/quiz/sessions", { purpose, length });
    if (!response.ok) throw new Error((await response.json()).detail ?? response.statusText);
    state = {
      plan: await response.json(), index: 0, previous: null, flags: {}, stars: {}, counter: 0,
      startedAt: localIsoNow(),
    };
  } catch (error) {
    return showStatus(`Could not start the session: ${error.message}`, true);
  }
  saveState();
  begin();
}

function begin() {
  element("start").hidden = true;
  element("session").hidden = false;
  showItem();
}

for (const button of document.querySelectorAll("#length-presets button")) {
  button.addEventListener("click", () => start(Number(button.dataset.length)));
}
element("custom-length").addEventListener("submit", (event) => {
  event.preventDefault();
  const typed = element("length").value.trim();
  start(typed ? Number(typed) : undefined); // nothing typed: the quiz's default length
});

// ---- one item: walk its screens ----------------------------------------------------------

function showItem() {
  const items = state.plan.items;
  if (state.index >= items.length) return finish();
  item = items[state.index];
  responses = newResponses();
  timeline = new Timeline(state.startedAt);
  screenIndex = 0;
  submitted = false;
  shownIndex = state.index;
  element("position").textContent = `${state.index + 1} / ${items.length}`;
  element("bar").style.width = `${(100 * state.index) / items.length}%`;
  clearItem(item);
  showScreen();
}

function showScreen() {
  const screens = item.follow_up.screens;
  const isLast = screenIndex === screens.length - 1;
  screenName = screens[screenIndex];
  element("back").hidden = !(screenIndex === 0 && state.previous);
  renderMarks();
  timeline.show(screenName);
  SCREENS[screenName](item, responses, advance, isLast, recordCorrection);
}

function advance() {
  const screens = item.follow_up.screens;
  timeline.answer(CHOICE_OF[screenName](responses));
  screenIndex += 1;
  if (screenIndex < screens.length) return showScreen();
  submitItem();
  state.previous = { index: state.index, responses };
  state.index += 1;
  saveState();
  showItem();
}

// Sends the item's answer with its screen timeline, then the flags and corrections made meanwhile.
function submitItem() {
  submitted = true;
  const { shownAt, ...answer } = responses;
  const screenTimes = timeline.toRecord();
  const originalChoice = screenTimes.screens.find((screen) => screen.screen === "multiple_choice");
  if (originalChoice) answer.multiple_choice = { chosen: originalChoice.choice };
  submit(state.plan.session_id, "answer", { word: item.word, ...answer, screen_times: screenTimes });
  for (const [kind, record] of deferred) submit(state.plan.session_id, kind, record);
  deferred = [];
}

// Ending early on a reveal or card: the item was answered, so it is recorded too.
function submitIfAnswered() {
  if (!item || submitted) return;
  const remaining = item.follow_up.screens.slice(screenIndex);
  if (remaining.some((name) => INPUT_SCREENS.includes(name))) return;
  timeline.answer(null);
  submitItem();
}

// ---- back: fix a misclick on the previous item -------------------------------------------

// Sends a correction, flag or star; before the item's answer has gone out it waits for it.
function record(kind, fields) {
  state.counter += 1;
  const word = state.plan.items[shownIndex].word;
  const entry = [kind, { word, ...fields, number: state.counter, time: localIsoNow() }];
  if (shownIndex === state.index && !submitted) deferred.push(entry);
  else submit(state.plan.session_id, ...entry);
  saveState();
}

function recordCorrection(field, old, value) {
  record("correction", { field, old, new: value });
}

element("back").addEventListener("click", () => {
  const { index, responses: previousResponses } = state.previous;
  shownIndex = index;
  item = state.plan.items[index];
  screenName = "edit";
  element("position").textContent = `${index + 1} / ${state.plan.items.length}`;
  element("back").hidden = true;
  renderMarks();
  editPrevious(item, previousResponses, recordCorrection, showItem);
});

// ---- the star ("learn this later") and the flag ("this item seems odd", with a note) ------

function renderMarks() {
  const starred = Boolean(state.stars[shownIndex]);
  element("learn-later").hidden = !offersLearnLater;
  element("learn-later").classList.toggle("on", starred);
  element("learn-later").textContent = starred ? "\u2605" : "\u2606";
  element("learn-later").setAttribute("aria-pressed", String(starred));
  const entry = state.flags[shownIndex];
  element("flag").hidden = !offersFlag;
  element("flag").classList.toggle("on", Boolean(entry?.flagged));
  element("flag").setAttribute("aria-pressed", String(Boolean(entry?.flagged)));
  element("flag-note").hidden = !entry?.flagged;
  element("flag-note").value = entry?.note ?? "";
}

function sendFlag(flagged, note) {
  state.flags[shownIndex] = { flagged, note };
  record("flag", { screen: screenName, flagged, note });
  renderMarks();
}

element("learn-later").addEventListener("click", () => {
  const wanted = !state.stars[shownIndex];
  state.stars[shownIndex] = wanted;
  record("learn_later", { wanted });
  renderMarks();
});
element("flag").addEventListener("click", () => {
  sendFlag(!state.flags[shownIndex]?.flagged, null);
});
element("flag-note").addEventListener("change", () => {
  const note = element("flag-note").value.trim();
  if (note) sendFlag(true, note);
});

// ---- the end: confirm every answer, show the summary, ask for a backup --------------------

async function finish() {
  element("session").hidden = true;
  element("start").hidden = true;
  element("finish").hidden = false;
  const sessionId = state.plan.session_id;
  await confirmed(sessionId);
  await postJson(`/quiz/sessions/${sessionId}/finish`).catch(() => {});
  const summary = await fetch(`/quiz/sessions/${sessionId}/summary`);
  element("summary").innerHTML = summary.ok ? await summary.text() : "<p class='error'>No summary.</p>";
  storage.remove(SESSION_KEY);
  showBackupStatus();
}

// The backup runs in the background on the server; this only reports how it is going.
async function showBackupStatus() {
  const note = element("backup");
  for (;;) {
    try {
      const status = await (await fetch("/backup/status")).json();
      note.textContent = status.state === "running" ? "Backing up in the background ..."
        : status.state === "failed" ? `Backup failed: ${status.message}`
        : `Backup: ${status.message}`;
      note.className = status.state === "failed" ? "error" : "note";
      if (status.state !== "running") return;
    } catch { return; }
    await sleep(1500);
  }
}

element("finish-early").addEventListener("click", () => { submitIfAnswered(); finish(); });
const saved = storage.read(SESSION_KEY, null);
if (saved && saved.plan.purpose === purpose && saved.plan.items[0]?.follow_up) {
  state = { previous: null, flags: {}, stars: {}, counter: 0, startedAt: localIsoNow(), ...saved };
  begin();
}
