// Sending the reader's queued events: shared by the reader and the home page's Sync button.
"use strict";

const BATCH = 60;

// Posts `queue` (oldest first) to `${base}/events` in batches; returns how many were confirmed.
// The server sets aside any event it cannot accept, so only a network or server failure stops it.
export async function postEvents(base, queue) {
  let sent = 0;
  while (sent < queue.length) {
    const events = queue.slice(sent, sent + BATCH);
    const body = JSON.stringify({ events });
    const response = await fetch(`${base}/events`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      keepalive: new Blob([body]).size < 60_000,
    });
    if (!response.ok) break;
    sent += events.length;
  }
  return sent;
}
