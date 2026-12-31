// One component per screen of an item (answer, reveal), plus the edit view of the
// previous item. Each shows itself and calls `done()` when it is finished; none knows what
// comes next or anything about the model: the server lists an item's screens in order.
// Every item is the same on the quiz page and in a study block: screen 1 is the
// word with the four answers; screen 2, when the server gave the item a reveal, is the
// meaning with the two second taps.
"use strict";

const element = (id) => document.getElementById(id);
const ZONES = ["answer-row", "second-row", "next"];
// For this long after a new item's first screen appears its buttons take no tap or key: one
// meant for the item before (a second tap repeated, a press that began before the item
// appeared) must not answer an item the reader has not read. The buttons look as always
// meanwhile: the wait is no concern of the reader's. Measured on the owner's
// phone (1,808 first taps): four under 0.5 s (5, 197, 239 and 425 ms), then none until 950 ms;
// the 1st percentile was 1,212 ms. The second screen has no guard: a quick second tap after
// the first is deliberate (Known twice), and the menu can lower it afterwards.
export const NEW_ITEM_GUARD_MS = 600;

// When the last press on the page began (pointerdown's time, on the clock of performance.now):
// a click whose press began before the item appeared is not an answer to it.
let pressStartedAt = -Infinity;
document.addEventListener("pointerdown", (event) => { pressStartedAt = event.timeStamp; }, true);

// Keys 1 to 4 stand for the buttons of the row on show, left to right: the four answers on the
// first screen. On the second screen 1 is its first button (unknown) and 2, 3 and 4 its second
// (known), under the same keys as the answers they sit below. A key is a tap on its button.
const KEYS = "1234";
function buttonOfKey(key) {
  const rows = ["answer-row", "second-row"].map(element).filter((row) => !row.hidden);
  if (rows.length !== 1) return null; // no item on show, or the previous item being changed
  const [row] = rows;
  if (row.classList.contains("inactive")) return null;
  return row.children[Math.min(KEYS.indexOf(key), row.children.length - 1)];
}
document.addEventListener("keydown", (event) => {
  if (event.key.length !== 1 || !KEYS.includes(event.key)) return;
  if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.target?.closest?.("input, textarea, select, [contenteditable]")) return;
  buttonOfKey(event.key)?.click();
});

// Shows only the given action zones (the buttons at the bottom).
function showZones(...visible) {
  for (const id of ZONES) element(id).hidden = !visible.includes(id);
}

function onTap(button, handler) {
  button.onclick = handler; // replaces the previous screen's handler
}

// What the learner has done so far on the current item, filled in by the screens: `answer`
// is the first tap and `self_grade` the second, by the names the server takes them under.
export function newResponses() {
  return { shownAt: performance.now() };
}

// The front: an item of a study block has one of its own ({text, marked}), which may be a phrase
// with the characters of the asked word marked; any other item shows its word.
function showFront(item) {
  const { text: front, marked } = item.front ?? { text: item.word, marked: null };
  const field = element("word");
  field.classList.toggle("phrase", marked !== null);
  if (marked === null) return field.replaceChildren(front);
  const [from, to] = marked;
  field.replaceChildren(front.slice(0, from), text("mark", front.slice(from, to)), front.slice(to));
}

export function clearItem(item) {
  showFront(item);
  element("prompt").textContent = "";
  element("meaning").hidden = true;
  hideDictionary();
  element("next").textContent = "Next";
  for (const button of document.querySelectorAll(".selected")) button.classList.remove("selected");
  setInactive(false);
  showZones();
}

// Shows the buttons as taking no tap (`inactive`), or as taking taps again: for a page that
// waits for the server. No tap is taken while they are.
export function setInactive(inactive) {
  for (const id of ZONES) element(id).classList.toggle("inactive", inactive);
}

// Screen 1: the word and the four answers. The tap is the first answer, once the guard is
// over; `done(button)` is told which button took it.
function answer(item, responses, done) {
  showZones("answer-row");
  const shownAt = performance.now();
  for (const button of element("answer-row").children) {
    onTap(button, (event) => {
      if (performance.now() - shownAt < NEW_ITEM_GUARD_MS) return;
      // a click from the keyboard (detail 0) has no press
      if (event.detail !== 0 && pressStartedAt < shownAt) return;
      responses.answer = button.dataset.answer;
      responses.response_ms = Math.round(performance.now() - responses.shownAt);
      done(button);
    });
  }
}

// Names the two second taps by the first answer, from the server's table on their row: after
// Guess or Known they ask whether the meaning in mind was right, after Unknown or Familiar
// whether the word is recognised. The value a tap stands for stays unknown / known.
function labelSecondTaps(firstAnswer) {
  const labels = JSON.parse(element("second-row").dataset.labels)[firstAnswer];
  for (const button of element("second-row").children) {
    button.textContent = labels[button.dataset.second];
  }
}

// Screen 2: the meaning and the two second taps, in the place of the four answers; no guard.
function reveal(item, responses, done) {
  showMeaning(item);
  labelSecondTaps(responses.answer);
  showZones("second-row");
  for (const button of element("second-row").children) {
    onTap(button, () => {
      responses.self_grade = button.dataset.second;
      done(button);
    });
  }
}

// The back: each part has an element of its own, hidden when there is nothing for it. A phrase
// front has its English, a divider, and then the word: its dictionary form and meanings.
function showMeaning(item) {
  const { meaning, first_meaning: first, phrase_english: english } = item.follow_up;
  const phrase = Boolean(item.front?.marked);
  showPart("phrase-english", english);
  element("phrase-divider").hidden = !phrase;
  showPart("dictionary-form", phrase ? item.word : null);
  showPart("meaning-here", meaning);
  showPart("first-meaning", first ? `(${first})` : null); // when the front uses another sense
  element("meaning").hidden = false;
  element("dictionary").hidden = false;
}

function showPart(id, content) {
  element(id).textContent = content ?? "";
  element(id).hidden = !content;
}

// The previous item again, to fix a misclick: both of its taps can be changed, each to any
// of its buttons (the second only if the item had a reveal). `changed(field, old, new)` is
// called for each change; `done` leaves the view.
export function editPrevious(item, responses, changed, done) {
  clearItem(item);
  const hasReveal = item.follow_up.screens.includes("reveal");
  if (hasReveal) {
    showDictionary(item, null);
    showMeaning(item);
  }
  const select = (row, field, attribute) => {
    for (const button of element(row).children) {
      const value = button.dataset[attribute];
      button.classList.toggle("selected", value === responses[field]);
      onTap(button, () => {
        if (value !== responses[field]) changed(field, responses[field], value);
        responses[field] = value;
        show();
      });
    }
  };
  const show = () => {
    select("answer-row", "answer", "answer");
    if (!hasReveal) return;
    labelSecondTaps(responses.answer); // a changed first answer changes what they are called
    select("second-row", "self_grade", "second");
  };
  show();
  element("prompt").textContent = hasReveal
    ? "Change a tap? Top: your first answer. Bottom: after the meaning."
    : "Change your answer?";
  showZones("answer-row", ...(hasReveal ? ["second-row"] : []), "next");
  element("next").textContent = "Continue";
  onTap(element("next"), done);
}

// The flag of the card ("this item seems odd", with an optional note): shows `entry`, the
// item's flag as the page keeps it ({flagged, note}, or none), and calls `changed(flagged,
// note)` when the button is tapped (the note is then none) or a note is entered (the item
// is flagged by it). The page keeps what it is told; this only shows it.
export function showFlag(entry, changed) {
  const button = element("flag");
  const noteField = element("flag-note");
  const render = (current) => {
    button.classList.toggle("on", Boolean(current?.flagged));
    button.setAttribute("aria-pressed", String(Boolean(current?.flagged)));
    noteField.hidden = !current?.flagged;
    noteField.value = current?.note ?? "";
  };
  const change = (flagged, note) => {
    render({ flagged, note });
    changed(flagged, note);
    entry = { flagged, note };
  };
  render(entry);
  button.onclick = () => change(!entry?.flagged, null);
  noteField.onchange = () => {
    const note = noteField.value.trim();
    if (note) change(true, note);
  };
}

// ---- the dictionary sections of the card: KRDict's breakdown of the word -------------------

const SECTIONS = { definitions: "definitions_opened", examples: "examples_opened" };
let breakdown = null; // {word, request}: the breakdown of the item on show, fetched once

function hideDictionary() {
  element("dictionary").hidden = true;
  for (const id of Object.keys(SECTIONS)) {
    const section = element(id);
    section.open = false;
    section.ontoggle = null;
    const body = section.querySelector(".dictionary-body");
    body.replaceChildren();
    delete body.dataset.loaded;
  }
  breakdown = null;
}

function fetchBreakdown(word) {
  if (breakdown?.word !== word) {
    const request = fetch(`/dictionary?lemma=${encodeURIComponent(word)}`, { cache: "no-store" })
      .then((response) => {
        if (!response.ok) throw new Error(`dictionary: ${response.status}`);
        return response.json();
      });
    breakdown = { word, request };
    request.catch(() => { if (breakdown?.request === request) breakdown = null; });
  }
  return breakdown.request;
}

const text = (tag, content, language) => {
  const node = document.createElement(tag);
  node.textContent = content;
  if (language) node.lang = language;
  return node;
};

const heading = (entry, entries) => {
  const node = document.createElement("h4");
  node.append(text("span", entry.pos, "ko"));
  if (entries.length > 1 && entry.homonym) node.append(` \u00b7 homonym ${entry.homonym}`);
  return node;
};

const renderDefinitions = (entries) => entries.flatMap((entry) => [
  heading(entry, entries),
  ...entry.senses.map((sense) => {
    const node = document.createElement("p");
    node.append(text("b", sense.equivalent || "(no English equivalent)"));
    if (sense.definition) node.append(document.createElement("br"), sense.definition);
    return node;
  }),
]);

const renderExamples = (entries) => entries.flatMap((entry) => [
  heading(entry, entries),
  ...entry.senses.filter((sense) => sense.phrases.length).flatMap((sense) => {
    const list = document.createElement("ul");
    for (const phrase of sense.phrases) list.append(text("li", phrase, "ko"));
    return [text("h5", sense.equivalent || "(no English equivalent)"), list];
  }),
]);

// The two sections of the card ("Definitions", "Examples") for `item`, closed and, until the
// meaning is shown, hidden: they give the meaning away. The breakdown of the word is fetched
// when either is first opened and reused for the other. `opened(action)` is told each time
// one is opened ("definitions_opened" or "examples_opened"); none for the previous item
// shown again. An item with no meaning screen (a made-up word) has no sections.
export function showDictionary(item, opened) {
  hideDictionary();
  if (!item.follow_up.screens.includes("reveal")) return;
  const renderers = { definitions: renderDefinitions, examples: renderExamples };
  for (const [id, action] of Object.entries(SECTIONS)) {
    const section = element(id);
    const body = section.querySelector(".dictionary-body");
    const toggled = async () => {
      if (!section.open) return;
      if (opened) opened(action);
      if (body.dataset.loaded) return;
      body.replaceChildren(text("p", "Loading\u2026"));
      // An answer that arrives after the card moved on belongs to an item no longer on show.
      const stillShown = () => section.ontoggle === toggled;
      try {
        const { entries } = await fetchBreakdown(item.word);
        if (!stillShown()) return;
        const nodes = renderers[id](entries);
        body.replaceChildren(...(nodes.length ? nodes : [text("p", id === "examples"
          ? "No example phrases." : "KRDict has no entry for this word.")]));
        body.dataset.loaded = "true";
      } catch {
        if (!stillShown()) return;
        body.replaceChildren(
          text("p", "Could not load the dictionary. Close and open to retry."));
      }
    };
    section.ontoggle = toggled;
  }
}

// Every screen asks the learner something: the answer is sent once the last one is done.
export const SCREENS = { answer, reveal };
// What was pressed on each screen, for the item's timeline.
export const CHOICE_OF = {
  answer: (responses) => responses.answer,
  reveal: (responses) => responses.self_grade,
};
