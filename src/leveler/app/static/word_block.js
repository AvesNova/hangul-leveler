// The word block between two sections: a panel over the page whose screens the server renders
// and htmx swaps in, one word at a time. This script only opens and closes the panel and
// measures when each screen was shown and tapped; which word comes next, and everything about
// it, is decided on the server.
"use strict";

import { base } from "/static/reader_mode.js";
import { localIsoNow, timeZoneName } from "/static/quiz_timeline.js";

const element = (id) => document.getElementById(id);
const SLOW_MS = 400; // the panel appears only if the first screen takes longer than this

let open = false;
let finished = null;
let shown = null; // {at: monotonic ms, iso: local time} of the screen on show

export function wordBlockOpen() {
  return open;
}

function close() {
  if (!open) return;
  open = false;
  element("word-block").hidden = true;
  element("word-block-body").replaceChildren();
  element("word-block-status").textContent = "";
  const done = finished;
  finished = null;
  done();
}

// Opens the block after the section `content` once `ready` has resolved; `onFinished()` runs
// when the block is over, when there is none, and when the server cannot be reached.
export async function openWordBlock(content, onFinished, ready) {
  open = true;
  finished = onFinished;
  await ready;
  const slow = setTimeout(() => {
    if (!open || element("word-block-body").childElementCount) return;
    element("word-block-status").textContent = "Preparing words…";
    element("word-block").hidden = false;
  }, SLOW_MS);
  const url = `${base}/books/${encodeURIComponent(content.book)}/chapters/${content.chapter}/word-block`;
  try {
    await htmx.ajax("GET", url, { target: "#word-block-body", swap: "innerHTML" });
  } catch {
    close();
  } finally {
    clearTimeout(slow);
  }
}

document.body.addEventListener("wordBlockDone", close);

document.body.addEventListener("htmx:afterSwap", (event) => {
  if (event.target.id !== "word-block-body" || !open) return;
  if (!event.target.querySelector("form")) return;
  shown = { at: performance.now(), iso: localIsoNow() };
  element("word-block-status").textContent = "";
  element("word-block").hidden = false;
});

// Every tap carries when its screen was shown and when it was tapped.
document.body.addEventListener("htmx:configRequest", (event) => {
  if (!shown || !element("word-block").contains(event.detail.elt)) return;
  if (event.detail.verb === "get") return;
  Object.assign(event.detail.parameters, {
    shown_at: shown.iso,
    answered_at: localIsoNow(),
    duration_ms: Math.round(performance.now() - shown.at),
    time_zone: timeZoneName(),
  });
});

// A failed request: with a word on show the reader taps again; with none, reading goes on.
for (const failure of ["htmx:responseError", "htmx:sendError", "htmx:timeout"]) {
  document.body.addEventListener(failure, (event) => {
    if (!open || !element("word-block").contains(event.detail.elt ?? event.target)) return;
    if (element("word-block-body").querySelector("form")) {
      element("word-block-status").textContent = "Could not save. Tap it again.";
    } else {
      close();
    }
  });
}
