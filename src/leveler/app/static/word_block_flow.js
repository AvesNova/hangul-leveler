// The word block's exchange with the server, without the page: what the page sends, in what
// order, when it is sent again, and which item is on show. word_block.js gives it the browser
// (storage, the network, timers) and a view to draw on; tests give it stand-ins (node --test,
// tests/js/word_block_flow.test.mjs). It knows no model or scheduling logic: the server decides
// every item.
//
// Every reply names the item on show and the item decided after it (`next`), or none: the page
// shows the next item at the tap that answers the one on show and sends the answer behind it.
// With nothing held after the item on show, the page waits for the reply to its answer, which
// names the next item or ends the block: the server decides the end, at that answer (`last` in
// a reply is only a hint). So the page is at most one item ahead of what the server has taken;
// while it waits, two answers can be stored unsent (the one before and the one just given).
//
// What the page sends waits in storage until the server has taken it, so a dropped connection
// or a reload loses no tap; the server takes a repeated one once. Answers, corrections and
// "Later" go in one ordered outbox (the server must take them in the order they were made);
// flags, which are notes, go in a queue of their own and never hold anything back. Storage is
// the source of truth: an entry is added and removed by its id after reading storage again, so
// two tabs never write over each other's entries. An entry that cannot be sent (no network, or
// the server failed) is sent again after a pause that doubles up to the longest, without limit,
// and holds the entries behind it; once a send has failed the page says that the server cannot
// be reached and offers to go on reading, until a send succeeds.
//
// Two things cannot happen in normal use, and each takes one loud, safe path (`stop`): a message
// that stays until the reader dismisses it, and the block closes; the next block reads its state
// from the server, as after a reload. One is an answer, correction or Later the server refuses
// for good (4xx): the entry is removed (the server keeps a record of it), and those behind it are
// still sent in order, each handled the same way. The other is an entry this tab waits on that
// another tab sent and removed: the cards were continued there. A refused flag is let go.
"use strict";

export const FIRST_RETRY_MS = 1000;
export const LONGEST_RETRY_MS = 15000;

const ORDERED = ["answer", "correction", "later"];
const TAKES_REPLY = ["answer", "correction"];
export const UNREACHABLE = "The server cannot be reached. Trying again\u2026";
export const TAKEN_ELSEWHERE =
  "These cards were continued in another tab or window. Reading goes on here.";
export const CANNOT_STORE =
  "This browser could not store the answer, so it was not saved. The cards stop here.";

// `io`: {post(action, body) -> Promise<{status, json()}> (rejects when the network fails),
// storage: {read(key, fallback), write(key, value): throws when it cannot store}, setTimeout,
// clearTimeout, now() (ms)}.
// `keys`: {outbox, flags}. `view`: what the page shows (see word_block.js):
// {show(item, previous), waiting(on), unreachable(on), preparing(), closed(message, ended):
// `ended` is whether the block showed an item and came to its end (not stopped),
// notice(message): a message that stays until dismissed, fault(error)}.
export class WordBlockFlow {
  constructor(io, keys, view) {
    this.io = io;
    this.keys = keys;
    this.view = view;
    this.page = `${io.now()}-${Math.random().toString(36).slice(2)}`;
    this.entryNumber = 0;
    this.queues = {};
    for (const key of [keys.outbox, keys.flags]) {
      this.queues[key] = { running: null, wake: null, timer: null, pauseMs: FIRST_RETRY_MS };
    }
    this.closedState();
  }

  closedState() {
    this.open = false;
    this.opening = false;
    this.block = ""; // names this block among the stored entries
    this.item = null; // the item on show
    this.ahead = null; // the item decided after it, or null
    this.previous = null; // {item, responses: {answer, self_grade}}: the one answered before
    this.answered = null; // the answer to the item on show while the page waits for what follows
    this.shown = false; // whether this block put an item on screen
    this.openingLeft = null; // ends the wait of a block that is opening
    this.openingQueue = null; // the pause between its tries
    this.awaiting = new Set(); // ids of this block's answers and corrections not yet replied to
    this.sending = null; // the outbox entry whose request is under way: its own reply settles it
    this.setUnreachable(false);
  }

  // Whether a send has failed since the last one that succeeded (shown with the way out).
  setUnreachable(on) {
    if (Boolean(this.unreachable) === on) return;
    this.unreachable = on;
    this.view.unreachable(on);
  }

  // ---- storage ----------------------------------------------------------------------------

  entries(key) {
    return this.io.storage.read(key, []);
  }

  append(key, entry) {
    this.io.storage.write(key, [...this.entries(key), entry]);
  }

  remove(key, id) {
    this.io.storage.write(key, this.entries(key).filter((entry) => entry.id !== id));
  }

  // Stores what the reader did and starts sending it; false, and the block stops, when it
  // cannot be stored (storage is its only copy).
  send(kind, body) {
    this.entryNumber += 1;
    const entry = { id: `${this.page}-${this.entryNumber}`, kind, body, block: this.block };
    const key = ORDERED.includes(kind) ? this.keys.outbox : this.keys.flags;
    try {
      this.append(key, entry);
    } catch (error) {
      console.error(error);
      this.stop(CANNOT_STORE);
      return false;
    }
    if (TAKES_REPLY.includes(kind)) this.awaiting.add(entry.id);
    void this.drain(key);
    return true;
  }

  // ---- sending ----------------------------------------------------------------------------

  // Sends the queue under `key` in order until it is empty (one run at a time; the promise
  // resolves only then). A call while a run waits to send again cuts the pause short.
  drain(key = this.keys.outbox) {
    const queue = this.queues[key];
    if (queue.running) {
      queue.wake?.();
      return queue.running;
    }
    queue.running = this.sendAll(key).finally(() => { queue.running = null; });
    return queue.running;
  }

  // Sends both queues again now (the network came back).
  retryNow() {
    for (const key of Object.keys(this.queues)) {
      if (this.entries(key).length) void this.drain(key);
    }
  }

  async sendAll(key) {
    const queue = this.queues[key];
    for (;;) {
      if (key === this.keys.outbox) this.checkTaken();
      const [entry] = this.entries(key);
      if (!entry) return;
      let response = null;
      if (key === this.keys.outbox) this.sending = entry.id;
      try {
        response = await this.io.post(entry.kind, entry.body);
      } catch {
        response = null; // the network failed
      }
      if (key === this.keys.outbox) this.sending = null;
      if (!response || response.status >= 500) {
        if (key === this.keys.outbox && this.open) this.setUnreachable(true);
        await this.pause(queue);
        continue;
      }
      queue.pauseMs = FIRST_RETRY_MS;
      if (key === this.keys.outbox && this.open) this.setUnreachable(false);
      const reply = response.status < 400 ? await response.json() : null;
      this.remove(key, entry.id);
      this.awaiting.delete(entry.id);
      if (response.status < 400) {
        if (TAKES_REPLY.includes(entry.kind)) this.received(entry, reply);
      } else if (key === this.keys.outbox) {
        this.refusedEntry(entry, response.status);
      } else {
        console.error(`word block: a flag was refused (${response.status})`, entry.body);
      }
    }
  }

  // An answer or correction this tab waits on has left storage without its reply: another tab
  // sent it. Checked before each send and when another tab changes storage; the one whose
  // request is under way here is settled by its own reply.
  checkTaken() {
    const stored = new Set(this.entries(this.keys.outbox).map((entry) => entry.id));
    const taken = [...this.awaiting].some((id) => id !== this.sending && !stored.has(id));
    if (taken) this.stop(TAKEN_ELSEWHERE);
  }

  pause(queue) {
    const ms = queue.pauseMs;
    queue.pauseMs = Math.min(2 * ms, LONGEST_RETRY_MS);
    return new Promise((resolve) => {
      queue.wake = () => {
        this.io.clearTimeout(queue.timer);
        queue.wake = null;
        resolve();
      };
      queue.timer = this.io.setTimeout(() => queue.wake?.(), ms);
    });
  }

  // The server refused `entry` for good (the server keeps a record of it): it is said, whatever
  // block it was of, and the block on show closes if it was its.
  refusedEntry(entry, status) {
    const what = { answer: "an answer", correction: "a change of an answer", later: "Later" };
    const message = `The server refused ${what[entry.kind]} (${status}); it was not saved.`;
    if (this.open && entry.block === this.block) this.stop(message);
    else this.view.notice(message);
  }

  // The one path for what cannot happen in normal use: a message that stays, and the block
  // closes without its end. Reading goes on; the server keeps the block open for its section.
  stop(message) {
    this.view.notice(message);
    this.close(undefined, { stopped: true });
  }

  // ---- the block --------------------------------------------------------------------------

  // Opens a block with `request()` (a promise of the server's response) once what earlier blocks
  // left in the outbox has been taken. Both are tried again, with the pause, until they succeed
  // or the reader goes on reading (`leave`); the view shows that it is retrying.
  async openBlock(request, fromMenu) {
    this.closedState();
    this.open = this.opening = true;
    this.block = `${this.page}-block-${this.io.now()}`;
    const block = this.block;
    this.view.preparing();
    const left = new Promise((resolve) => { this.openingLeft = resolve; });
    await Promise.race([this.drain(), left]);
    const queue = { pauseMs: FIRST_RETRY_MS, wake: null, timer: null };
    this.openingQueue = queue;
    let response = null;
    while (this.block === block && this.opening) {
      try {
        response = await Promise.race([request(), left.then(() => null)]);
      } catch {
        response = null;
      }
      if (this.block !== block || !this.opening) return;
      if (response && response.status < 500) break;
      this.setUnreachable(true);
      await this.pause(queue);
    }
    if (this.block !== block || !this.opening) return;
    this.opening = false;
    this.setUnreachable(false);
    if (response.status >= 400) {
      return this.view.fault(new Error(`the block could not be opened (${response.status})`));
    }
    const step = await response.json();
    if (this.block !== block) return;
    if (step.done) return this.close(fromMenu ? "No cards due" : undefined);
    this.showStep(step);
  }

  showStep(step) {
    this.item = step.item;
    this.ahead = step.next;
    this.previous = step.previous;
    this.answered = null;
    this.shown = true;
    this.view.show(this.item, this.previous);
  }

  // The reply to `entry` (an answer or a correction).
  received(entry, step) {
    if (!this.open || this.opening || entry.block !== this.block) return;
    if (step.done) return this.close();
    if (step.item.showing === this.item.showing) {
      // The reply to the answer before the item on show, or to a correction: what follows it.
      this.ahead = step.next;
      if (this.answered && this.ahead) this.moveOn();
    } else if (this.answered && entry.kind === "answer" && entry.body.showing === this.item.showing) {
      // The reply to the answer of the item on show, which nothing was held after: its item.
      this.ahead = step.item;
      this.moveOn();
      this.ahead = step.next;
    }
    // Else the reply is older than what the page knows: a later reply follows.
  }

  // The reader finished the item on show: `body` is its answer, as the server takes it.
  answer(body) {
    if (!this.open || this.opening || this.answered || body.showing !== this.item?.showing) return;
    if (!this.send("answer", body)) return;
    this.answered = body;
    if (this.ahead) this.moveOn();
    else this.view.waiting(true);
  }

  moveOn() {
    const { answer, self_grade: selfGrade } = this.answered;
    this.previous = { item: this.item, responses: { answer, self_grade: selfGrade ?? null } };
    this.item = this.ahead;
    this.ahead = null;
    this.answered = null;
    this.view.waiting(false);
    this.view.show(this.item, this.previous);
  }

  // A change to a tap of the previous item; its reply says what follows the item on show.
  correct(body) {
    if (!this.canChangeLastAnswer()) return;
    if (this.send("correction", body)) this.previous.responses[body.field] = body.new;
  }

  flag(body) {
    this.send("flag", body);
  }

  canChangeLastAnswer() {
    return this.open && !this.opening && !this.answered && Boolean(this.previous);
  }

  // Later: reading goes on at once. The server is told the last item on screen behind what
  // waits to be sent before it; while the block is still opening, nothing is opened.
  leave() {
    if (!this.open) return;
    let message;
    if (this.opening) {
      message = this.unreachable
        ? "Cards skipped for now: the server could not be reached"
        : "Cards skipped for now";
    } else {
      this.send("later", { showing: this.item.showing });
    }
    this.openingLeft?.(); // a block that was opening stops waiting
    this.openingQueue?.wake?.();
    this.close(message);
  }

  close(message, { stopped = false } = {}) {
    if (!this.open) return;
    const ended = this.shown && !stopped;
    this.closedState();
    this.view.closed(message, ended);
  }
}
