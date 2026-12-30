// Answers, corrections, flags and stars wait in localStorage and are sent in the background until the
// server confirms them, so a dropped connection or a reload loses none. Shared by the quiz page.
"use strict";

// Records not yet confirmed: [{session_id, answer | correction | flag | learn_later}]
const PENDING_KEY = "leveler.quiz.pending.v2";
const REJECTED_KEY = "leveler.quiz.rejected.v2"; // answers the server refused for good
const RETRY_MS = 4000;

export const storage = {
  read(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
  },
  write(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* memory copy still works */ }
  },
  // For a queue with no copy in memory: a write that fails throws.
  writeOrThrow(key, value) {
    localStorage.setItem(key, JSON.stringify(value));
  },
  remove(key) {
    try { localStorage.removeItem(key); } catch { /* nothing to remove */ }
  },
};

export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
export const postJson = (url, body, options = {}) => fetch(url, {
  ...options,
  method: "POST", headers: { "Content-Type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

let pending = storage.read(PENDING_KEY, []);
let inFlight = null;
let retryTimer = null;

const savePending = () => storage.write(PENDING_KEY, pending);
const pendingFor = (sessionId) => pending.filter((entry) => entry.session_id === sessionId);

// `kind` is "answer", "correction", "flag" or "learn_later".
export function submit(sessionId, kind, record) {
  pending.push({ session_id: sessionId, [kind]: record });
  savePending();
  flush();
}

// Sends the queue one session at a time; resolves to true if everything queued was confirmed.
// A rejected batch (4xx) can never succeed, so it is moved aside rather than retried forever;
// a network error or 5xx is retried later.
export function flush() {
  inFlight ??= sendAll().finally(() => { inFlight = null; });
  return inFlight;
}

async function sendAll() {
  clearTimeout(retryTimer);
  try {
    while (pending.length) {
      const sessionId = pending[0].session_id;
      const batch = pendingFor(sessionId);
      const records = (kind) => batch.filter((entry) => kind in entry).map((entry) => entry[kind]);
      const response = await postJson(`/quiz/sessions/${sessionId}/answers`, {
        answers: records("answer"), corrections: records("correction"), flags: records("flag"),
        learn_later: records("learn_later"),
      });
      if (response.status >= 500) throw new Error(`server error ${response.status}`);
      if (!response.ok) storage.write(REJECTED_KEY, storage.read(REJECTED_KEY, []).concat(batch));
      pending = pending.filter((entry) => !batch.includes(entry));
      savePending();
    }
    return true;
  } catch {
    retryTimer = setTimeout(flush, RETRY_MS);
    return false;
  }
}

// Resolves once the server has confirmed every answer of the session.
export async function confirmed(sessionId) {
  while (pendingFor(sessionId).length) {
    if (!(await flush())) await sleep(RETRY_MS);
  }
}

window.addEventListener("online", flush);
