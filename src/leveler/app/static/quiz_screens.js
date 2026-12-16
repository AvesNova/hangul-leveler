// One component per screen type of an item (answer, reveal, self_grade, made_up, and the word
// block's show_answer and recall_grade), plus the edit view of the previous item. Each shows
// itself and calls `done()` when it is finished; none knows what comes next or anything about
// the model: the server lists an item's screens in order.
"use strict";

const element = (id) => document.getElementById(id);
const ZONES = ["answer-row", "grade-row", "show-answer", "recall-row", "next"];

// Shows only the given action zones (the buttons at the bottom).
function showZones(...visible) {
  for (const id of ZONES) element(id).hidden = !visible.includes(id);
}

function onTap(button, handler) {
  button.onclick = handler; // replaces the previous screen's handler
}

// What the learner has done so far on the current item, filled in by the screens.
export function newResponses() {
  return { shownAt: performance.now() };
}

// `item.label`: the line above the word that says what the item is for (the word block's
// items have one; a quiz item has none and the line stays hidden).
export function clearItem(item) {
  element("item-label").textContent = item.label ?? "";
  element("item-label").hidden = !item.label;
  element("word").textContent = item.word;
  element("prompt").textContent = "";
  element("meaning").hidden = true;
  element("next").textContent = "Next";
  element("next").disabled = false;
  for (const button of document.querySelectorAll(".selected")) button.classList.remove("selected");
  showZones();
}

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

// Shows the meaning. When the item goes on (a self-grade follows), the meaning stays on screen
// and the next screen takes over.
function reveal(item, responses, done, isLast) {
  if (item.follow_up.meaning) showMeaning(item);
  showZones(...(isLast ? ["next"] : []));
  if (isLast) onTap(element("next"), done);
  else done();
}

function gradeButtons(isMatchQuestion) {
  const offered = isMatchQuestion ? ["match", "miss"] : ["recognized", "unrecognized"];
  const buttons = [...element("grade-row").children];
  for (const button of buttons) button.hidden = !offered.includes(button.dataset.grade);
  return buttons.filter((button) => !button.hidden);
}

const selfGradeQuestion = (isMatchQuestion) => (isMatchQuestion
  ? "Did the meaning you had in mind match?"
  : "Did you recognize this meaning?");

function selfGrade(item, responses, done) {
  const isMatchQuestion = responses.answer === "know";
  element("prompt").textContent = selfGradeQuestion(isMatchQuestion);
  showZones("grade-row");
  for (const button of gradeButtons(isMatchQuestion)) {
    onTap(button, () => { responses.self_grade = button.dataset.grade; done(); });
  }
}

function showMeaning(item) {
  element("meaning").textContent = item.follow_up.meaning;
  element("meaning").hidden = false;
}

// A card in recall format, first screen: the word alone. The reader tries to recall the
// meaning and asks for the answer; nothing is decided here.
function showAnswer(item, responses, done) {
  showZones("show-answer");
  onTap(element("show-answer"), done);
}

// A card in recall format, second screen: the meaning, and whether the reader knew it.
function recallGrade(item, responses, done) {
  showMeaning(item);
  showZones("recall-row");
  for (const button of element("recall-row").children) {
    onTap(button, () => { responses.recalled = button.dataset.recalled; done(); });
  }
}

function madeUp(item, responses, done) {
  element("prompt").textContent = "Not a real Korean word.";
  element("meaning").textContent = "That was a made-up word.";
  element("meaning").hidden = false;
  showZones("next");
  onTap(element("next"), done);
}

// The previous item again, to fix a misclick. `changed(field, old, new)` is called
// for each change; `done` leaves the view. A first answer changed to or from Know changes
// which question the meaning is graded by (a misclicked New on a word that was known must be
// able to become Know and Yes), so the self-grade is then asked again before going on.
// A card in recall format shows its meaning and the two recall answers, nothing else.
export function editPrevious(item, responses, changed, done) {
  clearItem(item);
  const { screens, meaning } = item.follow_up;
  const hasGrade = screens.includes("self_grade");
  const isRecall = screens.includes("recall_grade");
  if (meaning) showMeaning(item);
  const choose = (field, value) => {
    if (value !== responses[field]) changed(field, responses[field], value);
    responses[field] = value;
    show();
  };
  const select = (buttons, field, attribute) => {
    for (const button of buttons) {
      const value = button.dataset[attribute];
      button.classList.toggle("selected", value === responses[field]);
      button.onclick = () => choose(field, value);
    }
  };
  const show = () => {
    if (isRecall) select(element("recall-row").children, "recalled", "recalled");
    else select(element("answer-row").children, "answer", "answer");
    let prompt = "Change an answer?";
    let graded = true;
    if (hasGrade) {
      const isMatchQuestion = responses.answer === "know";
      const offered = gradeButtons(isMatchQuestion);
      select(offered, "self_grade", "grade");
      graded = offered.some((button) => button.dataset.grade === responses.self_grade);
      if (!graded) prompt = selfGradeQuestion(isMatchQuestion);
    }
    element("prompt").textContent = prompt;
    element("next").disabled = !graded;
  };
  show();
  showZones(isRecall ? "recall-row" : "answer-row", ...(hasGrade ? ["grade-row"] : []), "next");
  element("next").textContent = "Continue";
  onTap(element("next"), done);
}

export const SCREENS = {
  answer, reveal, self_grade: selfGrade, made_up: madeUp,
  show_answer: showAnswer, recall_grade: recallGrade,
};
// What was pressed on each screen, for the item's timeline (null: the screen asks nothing).
export const CHOICE_OF = {
  answer: (responses) => responses.answer,
  reveal: () => null,
  self_grade: (responses) => responses.self_grade,
  made_up: () => null,
  show_answer: () => null,
  recall_grade: (responses) => responses.recalled,
};
// Screens that ask the learner something: the answer is sent once the last of them is done.
export const INPUT_SCREENS = ["answer", "self_grade"];
