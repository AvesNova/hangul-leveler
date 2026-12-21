// Flagging a passage as odd or wrong, with a note. Press and hold a word: its eojeol is
// highlighted and a small panel opens; a tap on another word stretches the highlight to it, and
// the note is optional. Flags wait in the browser's storage and are sent in the background, as
// reading events are, so none is lost without a connection. A flag is about the text and never
// reaches the learner model: holding a word is not a lookup.
"use strict";

import { postFlags } from "/static/reader_events.js";
import { base, stateKey } from "/static/reader_mode.js";

const queueKey = stateKey("flags");
const RETRY_MS = 5000;

function storedQueue() {
  try { return JSON.parse(localStorage.getItem(queueKey)) ?? []; } catch { return []; }
}

const queue = storedQueue();
let sending = false;
let retry;

function saveQueue() {
  try {
    localStorage.setItem(queueKey, JSON.stringify(queue));
  } catch {
    // The copy in memory is still sent.
  }
}

// Sends the waiting flags, oldest first; tries again in a while when the server cannot be reached.
export async function sendFlags() {
  if (sending || !queue.length) return;
  clearTimeout(retry);
  sending = true;
  try {
    while (queue.length) {
      const batch = queue.slice();
      const sent = await postFlags(base, batch);
      queue.splice(0, sent);
      saveQueue();
      if (sent < batch.length) throw new Error("Flag log unavailable");
    }
  } catch {
    retry = setTimeout(sendFlags, RETRY_MS);
  } finally {
    sending = false;
  }
}

// The Korean of one eojeol as shown, without an English gloss written after a word.
const groupText = (group) => [...group.childNodes]
  .filter((node) => !node.classList?.contains("english-gloss"))
  .map((node) => node.textContent)
  .join("");

// The eojeol `first` to `last`: joined by a space within a paragraph, a line end between two.
function flaggedText(groups, first, last) {
  const lines = [];
  let paragraph;
  for (let index = first; index <= last; index++) {
    const { group } = groups[index];
    if (group.parentElement !== paragraph) {
      paragraph = group.parentElement;
      lines.push([]);
    }
    lines.at(-1).push(groupText(group));
  }
  return lines.map((line) => line.join(" ")).join("\n");
}

// The whole paragraphs that the eojeol `first` to `last` stand in, written the same way, so
// that the flagged text is a part of it.
function contextText(groups, first, last) {
  const paragraphs = new Set();
  for (let index = first; index <= last; index++) paragraphs.add(groups[index].group.parentElement);
  return [...paragraphs]
    .map((paragraph) => [...paragraph.querySelectorAll(".reading-group")].map(groupText).join(" "))
    .join("\n");
}

// Sets up flagging on the reader's page and returns its controls. `panel` is the form with the
// flagged text (`shownText`), the `note` field and the `cancelButton`; `surface` is the reading
// surface the panel lies over. `page()` gives what is shown now: {groups, book, chapter,
// version}, `groups` being the reader's eojeol in reading order. `changed()` is called when the
// panel opens or closes, `flagged(first, last)` when a flag is saved.
export function passageFlags(parts) {
  const { panel, shownText, note, cancelButton, surface, page, changed, flagged } = parts;
  let range; // {anchor, first, last}: the eojeol highlighted now; undefined while closed

  const open = () => range !== undefined;

  function paint() {
    const { groups } = page();
    groups.forEach(({ group }, index) => {
      group.classList.toggle("flagging", open() && index >= range.first && index <= range.last);
    });
    shownText.textContent = open() ? flaggedText(groups, range.first, range.last) : "";
  }

  // Opens the panel with the eojeol `index` highlighted, on the half of the surface the eojeol
  // is not in.
  function start(index) {
    range = { anchor: index, first: index, last: index };
    paint();
    const bounds = surface.getBoundingClientRect();
    const pressed = page().groups[index].group.getBoundingClientRect();
    const inLowerHalf = (pressed.top + pressed.bottom) / 2 > bounds.top + bounds.height / 2;
    panel.classList.toggle("at-top", inLowerHalf);
    panel.hidden = false;
    changed();
  }

  // Stretches the highlight from the eojeol first pressed to the eojeol `index`.
  function extend(index) {
    if (!open()) return;
    range.first = Math.min(range.anchor, index);
    range.last = Math.max(range.anchor, index);
    paint();
  }

  function cancel() {
    if (!open()) return;
    range = undefined;
    paint();
    panel.hidden = true;
    note.value = "";
    changed();
  }

  panel.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!open()) return;
    const { groups, book, chapter, version } = page();
    const { first, last } = range;
    queue.push({
      id: crypto.randomUUID(), time: new Date().toISOString(), book, chapter, version,
      first_group: first, last_group: last,
      text: flaggedText(groups, first, last), context: contextText(groups, first, last),
      note: note.value.trim(),
    });
    saveQueue();
    cancel();
    flagged(first, last);
    void sendFlags();
  });
  cancelButton.addEventListener("click", cancel);

  return { open, start, extend, cancel };
}
