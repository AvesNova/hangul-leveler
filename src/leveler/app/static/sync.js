// The home page's Sync button: send everything still waiting in this browser (reading events of
// both reader views, quiz answers), then reload with fresh copies of every page script, so the
// phone never keeps running an old version of the app.
"use strict";

import { flush } from "/static/quiz_queue.js";
import { postEvents } from "/static/reader_events.js";

const READER_QUEUES = [
  ["/reader", "reader:events"],
  ["/dev/reader", "dev:reader:events"],
];

function read(key) {
  try { return JSON.parse(localStorage.getItem(key)) ?? []; } catch { return []; }
}

async function sendReading() {
  let sent = 0;
  let left = 0;
  for (const [base, key] of READER_QUEUES) {
    const queue = read(key);
    if (!queue.length) continue;
    const done = await postEvents(base, queue);
    localStorage.setItem(key, JSON.stringify(queue.slice(done)));
    sent += done;
    left += queue.length - done;
  }
  return { sent, left };
}

async function refreshScripts() {
  const response = await fetch("/sync/assets", { cache: "no-store" });
  const assets = await response.json();
  await Promise.all(assets.map((path) => fetch(path, { cache: "reload" })));
}

const button = document.getElementById("sync");
const status = document.getElementById("sync-status");
button?.addEventListener("click", async () => {
  button.disabled = true;
  status.textContent = "Sending…";
  try {
    const reading = await sendReading();
    const quizDone = await flush();
    if (reading.left || !quizDone) {
      status.textContent = `Sent ${reading.sent} reading events; some data is still waiting (no connection?).`;
      button.disabled = false;
      return;
    }
    status.textContent = `Sent ${reading.sent} reading events. Updating the app…`;
    await refreshScripts();
    location.reload();
  } catch {
    status.textContent = "Could not reach the server; nothing was lost. Try again.";
    button.disabled = false;
  }
});
