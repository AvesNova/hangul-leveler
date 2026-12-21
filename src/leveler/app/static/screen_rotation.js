// Holding the screen upright in this app only. A phone turns the page when it is tilted, which
// is unwelcome when reading lying down, and the phone's own switch stops the turning for every
// app at once. A browser lets a page hold the screen only in some places (Chrome on Android:
// in the installed app, or on a page shown full screen), and the hold ends with the page, so
// every page asks again as it loads.
"use strict";

const STORAGE = "app:screen-rotation";
const FOLLOWS_PHONE = "follows-phone";
const UPRIGHT = "upright";
const REFUSED =
  "This browser does not let a page hold the screen; the installed app on a phone does.";

// The saved choice: FOLLOWS_PHONE until the reader chooses otherwise.
function rotationChoice() {
  try {
    return localStorage.getItem(STORAGE) === UPRIGHT ? UPRIGHT : FOLLOWS_PHONE;
  } catch {
    return FOLLOWS_PHONE; // no browser storage: nothing was chosen
  }
}

// Asks the browser to hold the screen as `choice` says. Resolves to true when the browser did
// and false when it refused (a page in a browser tab, a computer).
async function holdScreen(choice) {
  const orientation = globalThis.screen?.orientation;
  if (choice === FOLLOWS_PHONE) {
    try { orientation?.unlock?.(); } catch { /* nothing was held */ }
    return true;
  }
  if (!orientation?.lock) return false;
  try {
    await orientation.lock("portrait");
    return true;
  } catch {
    return false;
  }
}

let applied; // this page's request for the saved choice, made once

// Applies the saved choice to this page. Every page calls it as it loads (base.html).
export function applyRotationChoice() {
  applied ??= holdScreen(rotationChoice());
  return applied;
}

// Wires a <select> of the two choices: it shows the saved one, and a change is saved and
// applied at once. `report` gets a sentence when the browser refused and "" when it did not.
export function rotationControl(select, report) {
  const tell = (held) => report(held ? "" : REFUSED);
  select.value = rotationChoice();
  void applyRotationChoice().then(tell);
  select.addEventListener("change", async () => {
    try { localStorage.setItem(STORAGE, select.value); } catch { /* holds for this page only */ }
    tell(await holdScreen(select.value));
  });
}
