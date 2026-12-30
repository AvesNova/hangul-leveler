// The study block's exchange with the server (static/study_block_flow.js), on stand-ins for the
// browser: storage, a server whose replies the test gives, and a clock the test moves.
// Run by tests/test_study_block_page.py with `node --test`.
import assert from "node:assert/strict";
import { test } from "node:test";

import { CANNOT_STORE, READING_SENT_WITHIN_MS, TAKEN_ELSEWHERE, StudyBlockFlow } from "../../src/leveler/app/static/study_block_flow.js";

const KEYS = { outbox: "study:outbox", flags: "study:flags" };

class Storage {
  constructor() { this.values = new Map(); }
  read(key, fallback) { return this.values.has(key) ? JSON.parse(this.values.get(key)) : fallback; }
  write(key, value) { this.values.set(key, JSON.stringify(value)); }
}

// A server the test answers: every post waits until the test settles it.
class Server {
  constructor() { this.calls = []; }
  post = (action, body) => new Promise((resolve, reject) => {
    this.calls.push({ action, body, resolve, reject });
  });
  current = () => this.post("current");
  pending(action) { return this.calls.filter((call) => !call.settled && (!action || call.action === action)); }
  next(action) {
    const [call] = this.pending(action);
    assert.ok(call, `a ${action ?? "post"} is waiting`);
    call.settled = true;
    return call;
  }
  reply(action, status, data) { const call = this.next(action); call.resolve({ status, json: async () => data }); return call; }
  // the connection drops while the body of the reply arrives
  breakOff(action) { const call = this.next(action); call.resolve({ status: 200, json: async () => { throw new TypeError("network error"); } }); return call; }
  fail(action) { const call = this.next(action); call.reject(new TypeError("offline")); return call; }
}

class Clock {
  constructor() { this.ms = 1000; this.timers = []; }
  setTimeout = (work, ms) => { const timer = { at: this.ms + ms, work }; this.timers.push(timer); return timer; };
  clearTimeout = (timer) => { this.timers = this.timers.filter((other) => other !== timer); };
  now = () => this.ms;
  async advance(ms) {
    this.ms += ms;
    for (const timer of this.timers.filter((t) => t.at <= this.ms)) {
      this.clearTimeout(timer);
      timer.work();
    }
    await settle();
  }
}

const settle = async () => { for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve)); };

function makeView() {
  const view = { shown: [], waits: [], retries: [], notices: [], closings: [], troubles: [], seconds: [] };
  return Object.assign(view, {
    opening() {},
    preparing(trouble) { view.troubles.push(trouble); },
    progress(progress) { view.seconds.push(progress.block_seconds); },
    unreachable(on) { view.retries.push(on); },
    show(item, previous) { view.shown.push({ item: item.showing, previous: previous?.item.showing ?? null }); },
    waiting(on) { view.waits.push(on); },
    notice(message) { view.notices.push(message); },
    closed({ end, left, message }) { view.closings.push({ end: end?.end_reason ?? null, left, message }); },
  });
}

function setUp({ storage = new Storage(), server = new Server(), clock = new Clock(), keys = KEYS, sendReading = async () => {} } = {}) {
  const view = makeView();
  const flow = new StudyBlockFlow({ post: server.post, current: server.current, sendReading, storage, setTimeout: clock.setTimeout, clearTimeout: clock.clearTimeout, now: clock.now }, keys, view);
  return { flow, view, server, clock, storage };
}

const item = (showing) => ({ showing, word: showing, follow_up: { screens: ["answer"], meaning: null } });
const PROGRESS = { block_seconds: 5, chosen_seconds: 900, today_seconds: 5, commitment_seconds: 1800 };
const step = (on, next = null, previous = null, last = false) => ({
  done: false, preparing: false, progress: PROGRESS, item: item(on), next: next ? item(next) : null, last,
  previous: previous ? { item: item(previous), responses: { answer: "known", self_grade: null } } : null,
});
const DONE = { done: true, item: null, next: null, last: false, previous: null, end_reason: "time_up" };
const preparing = (previous, trouble = null) => ({
  done: false, preparing: true, item: null, next: null, last: false, trouble, progress: PROGRESS,
  previous: previous ? { item: item(previous), responses: { answer: "known", self_grade: null } } : null,
});
// how the page closes a block: ended by the server, left by the reader, stopped by the page
const ENDED = { end: "time_up", left: false, message: null };
const LEFT = { end: null, left: true, message: null };
const STOPPED = { end: null, left: false, message: null };
const answer = (showing) => ({ showing, answer: "known", self_grade: null, screen_times: [] });

// Opens a block whose server reply is `first`.
async function opened(setup, first) {
  const { flow, server } = setup;
  let opener;
  const opening = flow.openBlock(() => new Promise((resolve) => { opener = resolve; }));
  await settle();
  opener({ status: 200, json: async () => first });
  await opening;
  await settle();
  return setup;
}

test("the item held is shown at the tap and the answer goes out behind it", async () => {
  const { flow, view, server } = await opened(setUp(), step("a", "b"));
  assert.deepEqual(view.shown, [{ item: "a", previous: null }]);
  flow.answer(answer("a"));
  assert.deepEqual(view.shown.at(-1), { item: "b", previous: "a" });
  await settle();
  assert.equal(server.pending("answer")[0].body.showing, "a");
  server.reply("answer", 200, step("b", "c", "a"));
  await settle();
  flow.answer(answer("b"));
  assert.deepEqual(view.shown.at(-1), { item: "c", previous: "b" });
  assert.deepEqual(view.waits.filter(Boolean), []); // it never waited
});

test("an item answered before the answer before it was taken waits, with at most one ahead", async () => {
  const { flow, view, server, storage } = await opened(setUp(), step("a", "b"));
  flow.answer(answer("a"));
  await settle();
  flow.answer(answer("b")); // the reply that names what follows "b" has not come
  assert.equal(view.waits.at(-1), true);
  assert.equal(view.shown.at(-1).item, "b");
  assert.equal(storage.read(KEYS.outbox, []).length, 2); // both answers kept until taken
  server.reply("answer", 200, step("b", "c", "a"));
  await settle();
  assert.deepEqual(view.shown.at(-1), { item: "c", previous: "b" });
  assert.equal(view.waits.at(-1), false);
});

test("the end of the block is the server's: the page waits for the answer to the last item", async () => {
  const { flow, view, server } = await opened(setUp(), step("a", null, null, true));
  flow.answer(answer("a"));
  assert.deepEqual(view.waits, [true]);
  assert.equal(view.closings.length, 0); // `last` is a hint, not the end
  await settle();
  // a card fell due while the item was on screen: the server goes on with it
  server.reply("answer", 200, step("x", "y", "a"));
  await settle();
  assert.deepEqual(view.shown.at(-1), { item: "x", previous: "a" });
  flow.answer(answer("x"));
  flow.answer(answer("y"));
  await settle();
  server.reply("answer", 200, step("y", null, "x", true));
  await settle();
  server.reply("answer", 200, DONE);
  await settle();
  assert.deepEqual(view.closings, [ENDED]);
});

test("a flag that cannot be sent holds nothing back", async () => {
  const { flow, view, server, clock } = await opened(setUp(), step("a", "b"));
  flow.flag({ showing: "a", flagged: true, note: null, number: 1, time: "t" });
  flow.answer(answer("a"));
  await settle();
  server.fail("flag");
  server.reply("answer", 200, step("b", "c", "a"));
  await settle();
  flow.answer(answer("b"));
  assert.equal(view.shown.at(-1).item, "c");
  await clock.advance(1000);
  server.reply("flag", 200, { recorded: true }); // sent again after the pause
  await settle();
});

test("a refused answer is said in a notice that stays, and the block stops", async () => {
  const { flow, view, server, storage } = await opened(setUp(), step("a", "b"));
  flow.answer(answer("a"));
  await settle();
  server.reply("answer", 422, { detail: "the item answered is not the one on show" });
  await settle();
  assert.deepEqual(view.notices, ["The server did not take an answer: the item answered is not the one on show."]);
  assert.deepEqual(view.closings, [STOPPED]);
  assert.deepEqual(storage.read(KEYS.outbox, []), []);
  assert.equal(server.pending().length, 0); // nothing is read again: going on with it does that
});

test("a refused correction never takes the page back, and every answer behind it is accounted for", async () => {
  // h on show with i held; a correction of the item before; then h and i are answered
  const { flow, view, server, storage } = await opened(setUp(), step("h", "i", "g"));
  flow.correct({ showing: "g", field: "answer", new: "unknown", number: 1, time: "t" });
  flow.answer(answer("h"));
  flow.answer(answer("i")); // nothing held after i: the page waits
  assert.deepEqual(storage.read(KEYS.outbox, []).map((e) => e.kind), ["correction", "answer", "answer"]);
  await settle();
  server.reply("correction", 404, { detail: "No such item" });
  await settle();
  assert.deepEqual(view.closings, [STOPPED]);
  const shownAfter = view.shown.length;
  // the answers behind it are still sent in order; their replies change nothing on the page
  server.reply("answer", 200, step("i", "j", "h"));
  await settle();
  server.reply("answer", 422, { detail: "the item answered is not the one on show" });
  await settle();
  assert.equal(view.shown.length, shownAfter); // never back to an answered item, nor on
  assert.deepEqual(view.notices, [
    "The server did not take a change of an answer: No such item.",
    "The server did not take an answer: the item answered is not the one on show.",
  ]);
  assert.deepEqual(storage.read(KEYS.outbox, []), []);
});

test("an answer another tab sent and removed: the cards went on there, and this tab stops", async () => {
  const storage = new Storage();
  const clock = new Clock();
  const tabA = await opened(setUp({ storage, clock }), step("a", null));
  tabA.flow.answer(answer("a")); // waits for the reply to this answer
  await settle();
  tabA.server.fail("answer"); // A could not send it and pauses
  await settle();
  const tabB = setUp({ storage, clock });
  tabB.flow.retryNow(); // B sends the head of the shared queue
  await settle();
  tabB.server.reply("answer", 200, step("b", "c", "a"));
  await settle();
  assert.deepEqual(storage.read(KEYS.outbox, []), []);
  tabA.flow.checkTaken(); // as on the storage event another tab's change raises
  assert.deepEqual(tabA.view.notices, [TAKEN_ELSEWHERE]);
  assert.deepEqual(tabA.view.closings, [STOPPED]);
  assert.deepEqual(tabB.view.notices, []);
});

test("the entry whose request is under way here is settled by its own reply, not taken", async () => {
  const storage = new Storage();
  const clock = new Clock();
  const tabA = await opened(setUp({ storage, clock }), step("a", null));
  tabA.flow.answer(answer("a")); // A's post is under way
  await settle();
  const tabB = setUp({ storage, clock }); // a second tab loads and sends the same entry
  tabB.flow.retryNow();
  await settle();
  tabB.server.reply("answer", 200, step("b", "c", "a"));
  await settle();
  assert.deepEqual(storage.read(KEYS.outbox, []), []);
  tabA.flow.checkTaken(); // the storage event of B's removal
  assert.deepEqual(tabA.view.notices, []);
  tabA.server.reply("answer", 200, step("b", "c", "a")); // A's own reply arrives
  await settle();
  assert.deepEqual(tabA.view.shown.map((shown) => shown.item), ["a", "b"]);
  assert.deepEqual(tabA.view.closings, []);
});

test("an answer this browser cannot store is said so, is not shown as answered, and stops the block", async () => {
  const storage = new Storage();
  const setup = await opened(setUp({ storage }), step("a", "b"));
  const { flow, view, server } = setup;
  storage.write = () => { throw new Error("QuotaExceededError"); };
  const errors = [];
  const consoleError = console.error;
  console.error = (error) => errors.push(error);
  try {
    flow.answer(answer("a"));
    await settle();
  } finally {
    console.error = consoleError;
  }
  assert.equal(errors.length, 1);
  assert.deepEqual(view.shown.map((shown) => shown.item), ["a"]); // b was never shown
  assert.deepEqual(view.notices, [CANNOT_STORE]); // and no word of another tab
  assert.deepEqual(view.closings, [STOPPED]);
  assert.equal(server.pending().length, 0);
});

test("a tab that misses the storage event finds the taken entry at its next try", async () => {
  const storage = new Storage();
  const clock = new Clock();
  const tabA = await opened(setUp({ storage, clock }), step("a", null));
  tabA.flow.answer(answer("a"));
  await settle();
  tabA.server.fail("answer");
  await settle();
  storage.write(KEYS.outbox, []); // another tab sent it meanwhile
  await clock.advance(1000);
  assert.deepEqual(tabA.view.notices, [TAKEN_ELSEWHERE]);
  assert.equal(tabA.server.pending().length, 0);
});

test("inside a block a failed send says so, with the way out, until a send succeeds", async () => {
  const { flow, view, server, clock } = await opened(setUp(), step("a", null, null, true));
  flow.answer(answer("a")); // the last item: the page waits for the server's end
  await settle();
  assert.deepEqual(view.retries, []); // slow is not unreachable
  server.fail("answer");
  await settle();
  assert.deepEqual(view.retries, [true]);
  await clock.advance(1000);
  server.reply("answer", 200, DONE);
  await settle();
  assert.deepEqual(view.retries, [true, false]);
  assert.equal(view.closings.length, 1);
});

test("Later closes at once; what waits is sent in order behind it, also after failures", async () => {
  const { flow, view, server, clock, storage } = await opened(setUp(), step("a", "b"));
  flow.answer(answer("a"));
  await settle();
  server.fail("answer");
  await settle();
  flow.leave();
  assert.deepEqual(view.closings, [LEFT]);
  assert.deepEqual(storage.read(KEYS.outbox, []).map((entry) => entry.kind), ["answer", "later"]);
  await clock.advance(1000);
  assert.deepEqual(server.pending().map((call) => call.action), ["answer"]);
  server.reply("answer", 200, step("b", "c", "a"));
  await settle();
  // the last item on screen, not answered here
  assert.deepEqual(server.next("later").body, { showing: "b", answered: false });
});

test("pauses double up to fifteen seconds, and a flag does not wait behind them", async () => {
  const { flow, server, clock } = await opened(setUp(), step("a", "b"));
  flow.answer(answer("a"));
  const pauses = [];
  for (let failure = 0; failure < 6; failure++) {
    await settle();
    server.fail("answer");
    await settle();
    const [timer] = clock.timers;
    pauses.push(timer.at - clock.ms);
    await clock.advance(timer.at - clock.ms);
  }
  assert.deepEqual(pauses, [1000, 2000, 4000, 8000, 15000, 15000]);
  server.fail("answer");
  await settle();
  flow.flag({ showing: "a", flagged: true, note: null, number: 1, time: "t" });
  await settle();
  assert.equal(server.pending("answer").length, 0); // the ordered queue still pauses
  assert.equal(server.pending("flag").length, 1);
});

test("a correction is sent in order, and its reply says what follows the item on show", async () => {
  const { flow, view, server } = await opened(setUp(), step("b", null, "a"));
  assert.ok(flow.canChangeLastAnswer());
  flow.correct({ showing: "a", field: "answer", new: "unknown", number: 1, time: "t" });
  assert.equal(flow.previous.responses.answer, "unknown");
  await settle();
  server.reply("correction", 200, step("b", "c", "a")); // the reply names what follows "b"
  await settle();
  flow.answer(answer("b"));
  assert.deepEqual(view.shown.at(-1), { item: "c", previous: "b" });
});

test("leaving while a slow block opens opens nothing", async () => {
  const { flow, view } = setUp();
  const opening = flow.openBlock(() => new Promise(() => {})); // never answers
  await settle();
  flow.leave();
  await opening;
  assert.deepEqual(view.closings, [LEFT]);
  assert.deepEqual(view.retries, []);
});

test("after a reload what was stored is sent, and replies for the old page change nothing", async () => {
  const storage = new Storage();
  const first = await opened(setUp({ storage }), step("a", "b"));
  first.flow.answer(answer("a"));
  await settle();
  first.server.fail("answer");
  // the page reloads: a new flow on the same storage
  const second = setUp({ storage });
  second.flow.retryNow();
  await settle();
  second.server.reply("answer", 200, step("b", "c", "a"));
  await settle();
  assert.deepEqual(storage.read(KEYS.outbox, []), []);
  assert.deepEqual(second.view.shown, []); // no block is open on the new page
});

test("two tabs keep each other's entries", async () => {
  const storage = new Storage();
  const real = await opened(setUp({ storage }), step("a", "b"));
  real.flow.answer(answer("a"));
  await settle();
  assert.deepEqual(real.server.pending().map((call) => call.body.showing), ["a"]);
  // a second tab: its entry is added beside the first tab's, not over it
  const tab = setUp({ storage });
  tab.flow.flag({ showing: "a", flagged: true, note: null, number: 2, time: "t" });
  real.flow.flag({ showing: "a", flagged: false, note: null, number: 3, time: "t" });
  assert.equal(storage.read(KEYS.flags, []).length, 2);
  assert.deepEqual(storage.read(KEYS.outbox, []).map((entry) => entry.body.showing), ["a"]);
});

test("a block opens only after what waits was taken; the wait is shown and can be left", async () => {
  const storage = new Storage();
  const before = await opened(setUp({ storage }), step("a", "b"));
  before.flow.answer(answer("a"));
  await settle();
  before.server.fail("answer");
  before.flow.leave();
  const { flow, view, server, clock } = setUp({ storage, server: before.server, clock: before.clock });
  let asked = 0;
  const opening = flow.openBlock(async () => { asked += 1; return { status: 200, json: async () => step("n", "m") }; });
  await clock.advance(1000);
  server.fail("answer"); // the server is restarting
  await settle();
  assert.deepEqual(view.retries, [true]);
  assert.equal(asked, 0);
  flow.leave(); // the reader does not wait
  await opening;
  assert.deepEqual(view.closings, [LEFT]);
  assert.deepEqual(view.retries, [true, false]);
  assert.equal(asked, 0);
  assert.deepEqual(storage.read(KEYS.outbox, []).map((entry) => entry.kind), ["answer", "later"]); // still kept
});

test("an opener that fails is tried again with the pause, visibly", async () => {
  const { flow, view, clock } = setUp();
  const answers = [Promise.reject(new TypeError("offline")), Promise.resolve({ status: 503, json: async () => ({}) }), Promise.resolve({ status: 200, json: async () => step("a", "b") })];
  answers[0].catch(() => {});
  let asked = 0;
  const opening = flow.openBlock(() => answers[asked++]);
  await settle();
  await clock.advance(1000);
  await clock.advance(2000);
  await opening;
  assert.equal(asked, 3);
  assert.deepEqual(view.retries, [true, false]); // said once, until a try succeeds
  assert.equal(view.shown.at(-1).item, "a");
});

test("while the server prepares, the page asks again and goes on with the item it then names", async () => {
  const { flow, view, server, clock } = await opened(setUp(), step("a"));
  flow.answer(answer("a"));
  await settle();
  server.reply("answer", 200, preparing("a"));
  await settle();
  assert.deepEqual(view.troubles, [null]);
  assert.equal(flow.canChangeLastAnswer(), false);
  await clock.advance(1000);
  server.reply("current", 200, preparing("a"));
  await settle();
  await clock.advance(1000);
  server.fail("current"); // the server restarts meanwhile
  await settle();
  assert.deepEqual(view.retries, [true]);
  await clock.advance(1000);
  server.reply("current", 200, step("b", "c", "a"));
  await settle();
  assert.deepEqual(view.retries, [true, false]);
  assert.deepEqual(view.shown.at(-1), { item: "b", previous: "a" });
  flow.answer(answer("b"));
  assert.deepEqual(view.shown.at(-1), { item: "c", previous: "b" });
  assert.deepEqual(view.closings, []);
});

test("a decision that failed is told and asked for again after the longest pause", async () => {
  const { flow, view, server, clock } = await opened(setUp(), preparing("a", "ValueError: no text"));
  assert.deepEqual(view.troubles, ["ValueError: no text"]);
  await clock.advance(14000);
  assert.equal(server.pending("current").length, 0);
  await clock.advance(1000);
  server.reply("current", 200, DONE);
  await settle();
  assert.deepEqual(view.closings, [ENDED]);
  assert.equal(flow.open, false);
});

test("stopping while the server prepares names the last item on screen and asks no more", async () => {
  const { flow, view, server, clock } = await opened(setUp(), preparing("a"));
  flow.leave();
  await settle();
  assert.equal(server.next("later").body.showing, "a");
  assert.deepEqual(view.closings, [LEFT]);
  await clock.advance(5000);
  assert.equal(server.pending("current").length, 0);
});

test("a block the server does not open says why", async () => {
  const { flow, view } = setUp();
  await flow.openBlock(async () => ({ status: 409, json: async () => ({ detail: "read a page first" }) }));
  assert.deepEqual(view.closings, [{ end: null, left: false, message: "The block could not be opened: read a page first" }]);
  assert.equal(flow.open, false);
});

test("a reply that breaks off is a failed send: said, and sent again until it is whole", async () => {
  const { flow, view, server, clock, storage } = await opened(setUp(), step("a"));
  flow.answer(answer("a"));
  await settle();
  server.breakOff("answer");
  await settle();
  assert.deepEqual(view.retries, [true]);
  assert.equal(storage.read(KEYS.outbox, []).length, 1); // kept until its reply is whole
  await clock.advance(1000);
  server.reply("answer", 200, step("b", "c", "a"));
  await settle();
  assert.deepEqual(view.shown.at(-1), { item: "b", previous: "a" });
  assert.deepEqual(view.retries, [true, false]);
  assert.deepEqual(storage.read(KEYS.outbox, []), []);
});

test("a refusal whose reason breaks off is still said, once", async () => {
  const { flow, view, server, storage } = await opened(setUp(), step("a", "b"));
  flow.answer(answer("a"));
  await settle();
  server.next("answer").resolve({ status: 422, json: async () => { throw new TypeError("network error"); } });
  await settle();
  assert.deepEqual(view.notices, ["The server did not take an answer: error 422."]);
  assert.deepEqual(storage.read(KEYS.outbox, []), []);
});

test("a block whose first reply breaks off is asked for again", async () => {
  const { flow, view, clock } = setUp();
  const replies = [async () => { throw new TypeError("network error"); }, async () => step("a", "b")];
  let asked = 0;
  const opening = flow.openBlock(async () => ({ status: 200, json: replies[asked++] }));
  await settle();
  assert.deepEqual(view.retries, [true]);
  await clock.advance(1000);
  await opening;
  assert.equal(asked, 2);
  assert.equal(view.shown.at(-1).item, "a");
});

test("a stop says whether the last item on screen was answered here", async () => {
  const { flow, server } = await opened(setUp(), step("a"));
  flow.answer(answer("a")); // nothing is held after it: the page waits
  await settle();
  flow.leave();
  server.reply("answer", 200, step("b", "c", "a"));
  await settle();
  assert.deepEqual(server.next("later").body, { showing: "a", answered: true });
});

// ---- the pages read that still wait in the browser, sent before a block opens ----

test("pages the network failed to send are sent again before the next try to open", async (context) => {
  context.mock.method(console, "error", () => {}); // the failed sending is logged
  const order = [];
  let online = false;
  let waiting = 3; // pages
  const sendReading = async () => {
    order.push("reading");
    if (!online) throw new TypeError("offline");
    waiting = 0;
  };
  const { flow, view, clock } = setUp({ sendReading });
  const opening = flow.openBlock(async () => {
    order.push("open");
    if (!online) throw new TypeError("offline");
    assert.equal(waiting, 0); // the server has the readings when the block opens
    return { status: 200, json: async () => step("a", "b") };
  });
  await settle();
  assert.deepEqual(order, ["reading", "open"]);
  online = true;
  await clock.advance(1000);
  await opening;
  assert.deepEqual(order, ["reading", "open", "reading", "open"]);
  assert.equal(view.shown.at(-1).item, "a");
});

test("a block does not wait longer than the limit for pages that are not sent", async () => {
  const { flow, view, clock } = setUp({ sendReading: () => new Promise(() => {}) });
  let asked = 0;
  const opening = flow.openBlock(async () => { asked += 1; return { status: 200, json: async () => step("a", "b") }; });
  await settle();
  await clock.advance(READING_SENT_WITHIN_MS - 1);
  assert.equal(asked, 0);
  await clock.advance(1);
  await opening;
  assert.equal(asked, 1);
  assert.equal(view.shown.at(-1).item, "a");
});

test("leaving while the pages are sent opens nothing on the server", async () => {
  let sent;
  const { flow, view } = setUp({ sendReading: () => new Promise((resolve) => { sent = resolve; }) });
  let asked = 0;
  const opening = flow.openBlock(async () => { asked += 1; return { status: 200, json: async () => step("a", "b") }; });
  await settle();
  flow.leave();
  sent();
  await opening;
  await settle();
  assert.equal(asked, 0);
  assert.deepEqual(view.closings, [LEFT]);
});
