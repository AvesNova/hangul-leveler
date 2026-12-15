// Sections kept on this device (IndexedDB), so one that was fetched before is shown at once:
// after the page was reloaded, on a slow connection, or with the server out of reach. Only a
// copy of what the server sent; the server stays the source of everything in it.
"use strict";

const KEPT = 12; // sections; the oldest saved are dropped beyond this
const STORE = "sections";

const database = new Promise((resolve, reject) => {
  const request = indexedDB.open("reader-sections", 1);
  request.onupgradeneeded = () => {
    request.result.createObjectStore(STORE).createIndex("saved", "saved");
  };
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});
database.catch(() => {}); // storage may be unavailable (private browsing): the network still works

const finished = (request) => new Promise((resolve, reject) => {
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});

// The content stored under `key`, or null.
export async function storedChapter(key) {
  try {
    const store = (await database).transaction(STORE).objectStore(STORE);
    return (await finished(store.get(key)))?.content ?? null;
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
