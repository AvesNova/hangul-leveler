// Sending what the reader has queued, its events and its flagged passages: shared by the
// reader, the home page's Sync button and the study page.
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

// [the reader view's address, its queue in the browser's storage, what posts it].
const READER_QUEUES = [
  ["/reader", "reader:events", postEvents],
  ["/dev/reader", "dev:reader:events", postEvents],
  ["/reader", "reader:flags", postFlags],
  ["/dev/reader", "dev:reader:flags", postFlags],
];

function read(key) {
  try { return JSON.parse(localStorage.getItem(key)) ?? []; } catch { return []; }
}

// Sends what the reader left waiting in this browser, from another page than the reader's.
// Returns how many events were sent and how many events and flags are left; throws when the
// network fails.
export async function sendReading() {
  let sent = 0;
  let left = 0;
  for (const [base, key, post] of READER_QUEUES) {
    const queue = read(key);
    if (!queue.length) continue;
    const done = await post(base, queue);
    // read again: a reader open in another tab may have added to it meanwhile
    const taken = new Set(queue.slice(0, done).map((record) => record.id));
    localStorage.setItem(key, JSON.stringify(read(key).filter((record) => !taken.has(record.id))));
    if (post === postEvents) sent += done;
    left += queue.length - done;
  }
  return { sent, left };
}
