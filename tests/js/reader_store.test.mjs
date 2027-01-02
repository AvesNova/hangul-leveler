// The sections kept on the device (static/reader_store.js), on a stand-in for IndexedDB: copies of
// an older form are dropped when the page is updated, and one without `chapter_end` is no copy.
// Run by tests/test_read_before.py with `node --test`.
import assert from "node:assert/strict";
import { test } from "node:test";

const STORE = new URL("../../src/leveler/app/static/reader_store.js", import.meta.url).href;

const answer = (result) => {
  const request = {};
  queueMicrotask(() => request.onsuccess?.({ target: request }));
  return Object.assign(request, { result });
};

// A device's database: its version and its stores (name -> key -> value).
class Database {
  constructor(version = 0, stores = {}) { Object.assign(this, { version, stores }); }
  get objectStoreNames() { return { contains: (name) => name in this.stores }; }
  createObjectStore(name) { this.stores[name] = new Map(); return { createIndex() {} }; }
  deleteObjectStore(name) { delete this.stores[name]; }
  transaction() {
    return { objectStore: (name) => {
      const kept = this.stores[name];
      return {
        get: (key) => answer(kept.get(key)),
        put: (value, key) => kept.set(key, value),
        count: () => answer(kept.size),
        index: () => ({ openKeyCursor: () => answer(null) }),
      };
    } };
  }
  open(version, blocked) {
    const request = { result: this };
    queueMicrotask(() => {
      if (blocked) return request.onblocked();
      if (version > this.version) request.onupgradeneeded();
      this.version = version;
      return request.onsuccess();
    });
    return request;
  }
}

let loaded = 0;
async function storeOn(database, { blocked = false } = {}) {
  globalThis.indexedDB = { open: (_, version) => database.open(version, blocked) };
  loaded += 1;
  return import(`${STORE}?${loaded}`);
}

const kept = (content) => new Map([["a", { saved: 1, content }]]);

test("the copies kept in the form before chapters had an end are dropped", async () => {
  const database = new Database(1, { sections: kept({ quiz: null, chapter_end: null }) });
  const { storeChapter, storedChapter } = await storeOn(database);
  assert.equal(await storedChapter("a"), null);
  await storeChapter("a", { chapter_end: null });
  assert.deepEqual(await storedChapter("a"), { chapter_end: null });
  const again = await storeOn(database); // the next visit, at the same version
  assert.deepEqual(await again.storedChapter("a"), { chapter_end: null });
});

test("a kept copy without chapter_end is fetched again", async () => {
  const { storedChapter } = await storeOn(new Database(2, { sections: kept({ quiz: null }) }));
  assert.equal(await storedChapter("a"), null);
});

test("an older page open in another tab keeps no section waiting", async () => {
  const database = new Database(1, { sections: kept({ quiz: null }) });
  const { storedChapter } = await storeOn(database, { blocked: true });
  assert.equal(await storedChapter("a"), null);
});
