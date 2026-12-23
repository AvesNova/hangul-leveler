// The timeline of one item: when each screen was shown and answered. Timestamps are ISO 8601 with
// milliseconds and the phone's local UTC offset (2026-12-03T09:14:05.123+09:00); the duration comes
// from the monotonic clock, so a clock change cannot corrupt it. Each screen also says how much of
// that time the page was hidden (the phone locked, another app or tab in front), on the same
// clock, so that time away is not taken for time on the item. Besides, each screen lists what
// else was done on it (a dictionary section of the card opened) with its time. Sent with the
// item's answer.
"use strict";

const pad = (value, width = 2) => String(Math.abs(value)).padStart(width, "0");

// The current local time as ISO 8601 with milliseconds and offset.
export function localIsoNow() {
  const now = new Date();
  const offsetMinutes = -now.getTimezoneOffset();
  const sign = offsetMinutes < 0 ? "-" : "+";
  const date = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
  const time = `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`
    + `.${pad(now.getMilliseconds(), 3)}`;
  return `${date}T${time}${sign}${pad(Math.trunc(offsetMinutes / 60))}:${pad(offsetMinutes % 60)}`;
}

export const timeZoneName = () => Intl.DateTimeFormat().resolvedOptions().timeZone;

// The time the page has been hidden since it loaded, in milliseconds of the monotonic clock: the
// finished hidden stretches and the one going on now.
let hiddenBefore = 0;
let hiddenSince = document.hidden ? performance.now() : null;
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    if (hiddenSince === null) hiddenSince = performance.now();
  } else if (hiddenSince !== null) {
    hiddenBefore += performance.now() - hiddenSince;
    hiddenSince = null;
  }
});
const hiddenSoFar = () => (
  hiddenBefore + (hiddenSince === null ? 0 : performance.now() - hiddenSince)
);

export class Timeline {
  // `sessionStartedAt`: local ISO time the session began.
  constructor(sessionStartedAt) {
    this.sessionStartedAt = sessionStartedAt;
    this.screens = [];
    this.open = null; // the screen on show: {screen, shown_at, started, hiddenAtStart, actions}
  }

  // A screen appears.
  show(screen) {
    this.open = {
      screen, shown_at: localIsoNow(), started: performance.now(), hiddenAtStart: hiddenSoFar(),
      actions: [],
    };
  }

  // Something else was done on the screen on show: `action` is "definitions_opened" or
  // "examples_opened".
  act(action) {
    if (this.open) this.open.actions.push({ action, at: localIsoNow() });
  }

  // The screen on show was answered with `choice` (null where it asks nothing); ends it.
  answer(choice) {
    if (!this.open) return;
    const { screen, shown_at: shownAt, started, hiddenAtStart, actions } = this.open;
    const duration = Math.round(performance.now() - started);
    // rounded apart from the duration, so held to it
    const hidden = Math.min(duration, Math.max(0, Math.round(hiddenSoFar() - hiddenAtStart)));
    this.screens.push({
      screen, shown_at: shownAt, answered_at: localIsoNow(),
      duration_ms: duration, hidden_ms: hidden, choice, actions,
    });
    this.open = null;
  }

  // What is sent with the answer.
  toRecord() {
    return {
      session_started_at: this.sessionStartedAt, time_zone: timeZoneName(), screens: this.screens,
    };
  }
}
