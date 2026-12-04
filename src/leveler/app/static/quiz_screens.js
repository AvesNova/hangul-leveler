// One component per screen type of a quiz item (answer, multiple_choice, reveal, self_grade,
// made_up), plus the edit view of the previous item. Each shows itself and calls `done()` when it is finished; none knows what comes next
// or anything about the model: the server's plan lists an item's screens in order.
"use strict";

const element = (id) => document.getElementById(id);
const ZONES = ["answer-row", "choices", "grade-row", "next"];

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

export function clearItem(item) {
  element("word").textContent = item.word;
  element("prompt").textContent = "";
  element("meaning").hidden = true;
  element("choices").replaceChildren();
  element("next").textContent = "Next";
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

function multipleChoice(item, responses, done) {
  const { options, offers_dont_know: offersDontKnow } = item.follow_up.multiple_choice;
  const container = element("choices");
  const choose = (chosen) => { responses.multiple_choice = { chosen }; done(); };
  container.replaceChildren();
  for (const option of options) container.append(choiceButton(option, () => choose(option)));
  if (offersDontKnow) container.append(choiceButton("I don't know", () => choose(null)));
  element("prompt").textContent = "What does it mean?";
  showZones("choices");
}

function choiceButton(text, handler) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "choice";
  button.textContent = text;
  button.dataset.option = text;
  button.onclick = handler;
  return button;
}

// Marks the picked option and the right one on the (already built) options, and says right or
// wrong; without a multiple choice it shows the meaning instead.
function showOutcome(item, responses) {
  const { meaning, multiple_choice: choice } = item.follow_up;
  const chosen = responses.multiple_choice?.chosen;
  if (choice) {
    for (const button of element("choices").children) {
      button.disabled = true;
      if (button.dataset.option === choice.correct_option) button.classList.add("right");
      else if (button.dataset.option === chosen) button.classList.add("wrong");
    }
    element("meaning").textContent = chosen === choice.correct_option ? "Right." : "Not quite.";
  } else if (meaning) {
    element("meaning").textContent = meaning;
  } else {
    return;
  }
  element("meaning").hidden = false;
}

// Shows the meaning. When the item goes on (a self-grade follows), the meaning stays on screen
// and the next screen takes over.
function reveal(item, responses, done, isLast) {
  const hasChoice = Boolean(item.follow_up.multiple_choice);
  showOutcome(item, responses);
  showZones(...(hasChoice ? ["choices"] : []), ...(isLast ? ["next"] : []));
  if (isLast) onTap(element("next"), done);
  else done();
}

function gradeButtons(isMatchQuestion) {
  const offered = isMatchQuestion ? ["match", "miss"] : ["recognized", "unrecognized"];
  const buttons = [...element("grade-row").children];
  for (const button of buttons) button.hidden = !offered.includes(button.dataset.grade);
  return buttons.filter((button) => !button.hidden);
}

function selfGrade(item, responses, done) {
  const isMatchQuestion = responses.answer === "know";
  element("prompt").textContent = isMatchQuestion
    ? "Did the meaning you had in mind match?"
    : "Did you recognize this meaning?";
  const visible = element("choices").children.length ? ["choices", "grade-row"] : ["grade-row"];
  showZones(...visible);
  for (const button of gradeButtons(isMatchQuestion)) {
    onTap(button, () => { responses.self_grade = button.dataset.grade; done(); });
  }
}

function madeUp(item, responses, done) {
  element("prompt").textContent = "Not a real Korean word.";
  element("meaning").textContent = "That was a made-up word.";
  element("meaning").hidden = false;
  showZones("next");
  onTap(element("next"), done);
}

// The previous item again, to fix a misclick: its first answer and its self-grade can be changed;
// a multiple choice is shown as it was answered (read-only). `changed(field, old, new)` is called
// for each change; `done` leaves the view.
export function editPrevious(item, responses, changed, done) {
  clearItem(item);
  element("prompt").textContent = "Change an answer?";
  const { screens, multiple_choice: choice } = item.follow_up;
  const hasGrade = screens.includes("self_grade");
  if (choice) {
    for (const option of choice.options) element("choices").append(choiceButton(option, null));
    if (choice.offers_dont_know) element("choices").append(choiceButton("I don't know", null));
  }
  showOutcome(item, responses);
  const select = (buttons, field, attribute) => {
    for (const button of buttons) {
      const value = button.dataset[attribute];
      button.classList.toggle("selected", value === responses[field]);
      button.onclick = () => {
        if (value !== responses[field]) changed(field, responses[field], value);
        responses[field] = value;
        select(buttons, field, attribute);
      };
    }
  };
  select(element("answer-row").children, "answer", "answer");
  if (hasGrade) {
    const wasMatchQuestion = ["match", "miss"].includes(responses.self_grade);
    select(gradeButtons(wasMatchQuestion), "self_grade", "grade");
  }
  showZones("answer-row", ...(choice ? ["choices"] : []), ...(hasGrade ? ["grade-row"] : []), "next");
  element("next").textContent = "Continue";
  onTap(element("next"), done);
}

export const SCREENS = {
  answer, multiple_choice: multipleChoice, reveal, self_grade: selfGrade, made_up: madeUp,
};
// What was pressed on each screen, for the item's timeline (null: the screen asks nothing; on the
// multiple choice null is "I don't know").
export const CHOICE_OF = {
  answer: (responses) => responses.answer,
  multiple_choice: (responses) => responses.multiple_choice.chosen,
  reveal: () => null,
  self_grade: (responses) => responses.self_grade,
  made_up: () => null,
};
// Screens that ask the learner something: the answer is sent once the last of them is done.
export const INPUT_SCREENS = ["answer", "multiple_choice", "self_grade"];
