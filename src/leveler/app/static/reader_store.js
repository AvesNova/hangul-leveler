// Sections kept on this device (IndexedDB), so one that was fetched before is shown at once:
// after the page was reloaded, on a slow connection, or with the server out of reach. Only a
// copy of what the server sent; the server stays the source of everything in it.
"use strict";

const KEPT = 12; // sections; the oldest saved are dropped beyond this
const STORE = "sections";
// Raised when the form of a section changes: the copies kept in the old form are dropped, and
// fetched again when they are opened.
const VERSION = 2;

const database = new Promise((resolve, reject) => {
  const request = indexedDB.open("reader-sections", VERSION);
  request.onupgradeneeded = () => {
    const opened = request.result;
    if (opened.objectStoreNames.contains(STORE)) opened.deleteObjectStore(STORE);
    opened.createObjectStore(STORE).createIndex("saved", "saved");
  };
  request.onsuccess = () => {
    // a page of a later version, in another tab, may raise the version
    request.result.onversionchange = () => request.result.close();
    resolve(request.result);
  };
  request.onerror = () => reject(request.error);
  // another tab still holds the old version open: this visit goes without kept copies
  request.onblocked = () => reject(new Error("The kept sections are in use by an older page"));
});
database.catch(() => {}); // storage may be unavailable (private browsing): the network still works

const finished = (request) => new Promise((resolve, reject) => {
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});

// The content stored under `key`, or null (also for one that lacks `chapter_end`, which is to be
// fetched again: without it the end of a chapter would pass unasked).
export async function storedChapter(key) {
  try {
    const store = (await database).transaction(STORE).objectStore(STORE);
    const content = (await finished(store.get(key)))?.content;
    return content?.chapter_end === undefined ? null : content;
  } catch {
    return null;
  }
}

export async function storeChapter(key, content) {
  try {
    const store = (await database).transaction(STORE, "readwrite").objectStore(STORE);
    store.put({ saved: Date.now(), content }, key);
    let extra = (await finished(store.count())) - KEPT;
    const oldestFirst = store.index("saved").openKeyCursor();
    oldestFirst.onsuccess = () => {
      const cursor = oldestFirst.result;
      if (!cursor || extra <= 0) return;
      extra -= 1;
      store.delete(cursor.primaryKey);
      cursor.continue();
    };
  } catch {
    // Not stored: the section is fetched again when it is next opened.
  }
}
