// Is this page out of date? The page carries the version of the scripts, styles and templates
// it was built from; the server says which version it would send now. After a server update
// the two differ, and a reload brings the new page with its new scripts.
"use strict";

const builtFrom = document.querySelector('meta[name="app-version"]')?.content;
const ANSWER_WITHIN_MS = 2000; // out of reach is not out of date: reading goes on

// True when the server has a newer app than this page; false when it has the same one or
// cannot be reached.
export async function appIsOutOfDate() {
  try {
    const response = await fetch("/app-version", {
      cache: "no-store", signal: AbortSignal.timeout(ANSWER_WITHIN_MS),
    });
    if (!response.ok) return false;
    return (await response.json()).version !== builtFrom;
  } catch {
    return false;
  }
}

// Reloads the page if it is out of date. Resolves to false when it is not; when it is, the
// promise never resolves, so nothing the caller does next runs on the old page.
export async function reloadIfOutOfDate() {
  if (!(await appIsOutOfDate())) return false;
  location.reload();
  return new Promise(() => {});
}
