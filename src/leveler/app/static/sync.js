// Sync, on the home page and in the reader's menu: send everything still waiting in this browser
// (reading events and flagged passages of both reader views, quiz answers), then reload the
// page: a page names its scripts by the app's version, so the reload brings the newest ones.
"use strict";

import { flush } from "/static/quiz_queue.js";
import { sendReading } from "/static/reader_events.js";

// Makes `button` sync when tapped; `showStatus(text)` shows how it is going.
export function syncButton(button, showStatus) {
  button.addEventListener("click", async () => {
    button.disabled = true;
    showStatus("Sending…");
    try {
      const reading = await sendReading();
      const quizDone = await flush();
      if (reading.left || !quizDone) {
        showStatus(`Sent ${reading.sent} reading events; some data is still waiting (no connection?).`);
        button.disabled = false;
        return;
      }
      showStatus(`Sent ${reading.sent} reading events. Updating the app…`);
      location.reload();
    } catch {
      showStatus("Could not reach the server; nothing was lost. Try again.");
      button.disabled = false;
    }
  });
}
