// Sending what the reader has queued, its events and its flagged passages: shared by the
// reader and the home page's Sync button.
"use strict";

const BATCH = 60;

// Posts `queue` (oldest first) to `url` in batches, as `{[name]: [...]}`; returns how many were
// confirmed. The server sets aside anything it cannot accept, so only a network or server
// failure stops it.
async function postBatches(url, name, queue) {
  let sent = 0;
  while (sent < queue.length) {
    const batch = queue.slice(sent, sent + BATCH);
    const body = JSON.stringify({ [name]: batch });
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      keepalive: new Blob([body]).size < 60_000,
    });
    if (!response.ok) break;
    sent += batch.length;
  }
  return sent;
}

export const postEvents = (base, queue) => postBatches(`${base}/events`, "events", queue);
export const postFlags = (base, queue) => postBatches(`${base}/flags`, "flags", queue);
