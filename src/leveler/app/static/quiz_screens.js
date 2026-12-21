// One component per screen of an item (answer, reveal), plus the edit view of the
// previous item. Each shows itself and calls `done()` when it is finished; none knows what
// comes next or anything about the model: the server lists an item's screens in order.
// Every item is the same on the quiz page and in the reader's word block: screen 1 is the
// word with the four answers; screen 2, when the server gave the item a reveal, is the
// meaning with the two second taps.
"use strict";

const element = (id) => document.getElementById(id);
const ZONES = ["answer-row", "second-row", "next"];
// For this long after the meaning appears, taps on the second taps are ignored: they stand
// where the first tap just landed, and a bounce of that tap must not answer the second
// screen. Short enough that a deliberate second tap never meets it.
export const SECOND_TAP_GUARD_MS = 250;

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

export function clearItem(item) {
  element("word").textContent = item.word;
  element("prompt").textContent = "";
  element("meaning").hidden = true;
  element("next").textContent = "Next";
  for (const button of document.querySelectorAll(".selected")) button.classList.remove("selected");
  showZones();
}

// Screen 1: the word and the four answers. The tap is the first answer.
function answer(item, responses, done) {
  showZones("answer-row");
  for (const button of element("answer-row").children) {
    onTap(button, () => {
      responses.answer = button.dataset.answer;
      responses.response_ms = Math.round(performance.now() - responses.shownAt);
      done();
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

// Screen 2: the meaning and the two second taps, in the place of the four answers.
function reveal(item, responses, done) {
  showMeaning(item);
  labelSecondTaps(responses.answer);
  showZones("second-row");
  const revealedAt = performance.now();
  for (const button of element("second-row").children) {
    onTap(button, () => {
      if (performance.now() - revealedAt < SECOND_TAP_GUARD_MS) return;
      responses.self_grade = button.dataset.second;
      done();
    });
  }
}

function showMeaning(item) {
  element("meaning").textContent = item.follow_up.meaning;
  element("meaning").hidden = false;
}

// The previous item again, to fix a misclick: both of its taps can be changed, each to any
// of its buttons (the second only if the item had a reveal). `changed(field, old, new)` is
// called for each change; `done` leaves the view.
export function editPrevious(item, responses, changed, done) {
  clearItem(item);
  const hasReveal = item.follow_up.screens.includes("reveal");
  if (hasReveal) showMeaning(item);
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

// Every screen asks the learner something: the answer is sent once the last one is done.
export const SCREENS = { answer, reveal };
// What was pressed on each screen, for the item's timeline.
export const CHOICE_OF = {
  answer: (responses) => responses.answer,
  reveal: (responses) => responses.self_grade,
};
