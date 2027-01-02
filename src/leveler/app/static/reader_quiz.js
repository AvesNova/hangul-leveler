// The end of a chapter of the source book: "How was it?" (ease and enjoyment, 1 to 5), asked once,
// then the chapter's comprehension quiz, if it has one: one question at a time, five options and
// "I don't know". Each answer is posted at once; the server grades and logs it and
// returns the key, so right and wrong are shown before the next question. A misclick can be
// changed (the new answer replaces the old one in the log). Nothing is graded here.
"use strict";

import { base } from "/static/reader_mode.js";

const element = (id) => document.getElementById(id);
const LETTERS = "ABCDE";

let open = false;
let leave = null; // closes the open quiz as Later did: the reading goes on, the rest stays unasked

export function quizOpen() {
  return open;
}

// Leaves the open quiz for the reading; the reader's menu offers it while a quiz is open.
export function leaveQuiz() {
  if (open) leave();
}

function pendingQuestions(end) {
  return end.questions.map((_, number) => number).filter((n) => !(n in end.answered));
}

// Whether a section's end still has something to ask: "How was it?" or a question. `end` is the
// section's `chapter_end`, null for a section that is not the last of its chapter.
export function endPending(end) {
  return end !== null && (!end.rated || pendingQuestions(end).length > 0);
}

function setText(id, text) {
  element(id).textContent = text;
}

// Each step starts with its options at the top, not where the last step was scrolled to.
function scrollOptionsToTop() {
  element("quiz-choices").scrollTop = 0;
}

// Asks what is pending at the chapter's end that section `content` is, over the page;
// `finished()` runs when nothing is left to ask or to show.
export function openQuiz(content, finished) {
  const end = content.chapter_end;
  const panel = element("chapter-quiz");
  const choices = element("quiz-choices");
  const next = element("quiz-next");
  const misclick = element("quiz-misclick");
  const url = `${base}/books/${encodeURIComponent(content.book)}/chapters/${content.chapter}/quiz`;
  const queue = pendingQuestions(end);
  let position = 0;
  open = true;
  panel.hidden = false;

  const close = () => {
    open = false;
    panel.hidden = true;
    finished();
  };

  const showResults = () => {
    const answers = Object.values(end.answered);
    const right = answers.filter((a) => a.choice === a.key).length;
    setText("quiz-position", "Done");
    element("quiz-bar").style.width = "100%";
    setText("quiz-question", `You answered ${right} of ${end.questions.length} right.`);
    choices.replaceChildren();
    scrollOptionsToTop();
    setText("quiz-outcome", "");
    misclick.hidden = true;
    next.textContent = "Continue";
    next.hidden = false;
    next.onclick = close;
  };

  const ask = () => {
    if (position >= queue.length) {
      showResults();
      return;
    }
    const number = queue[position];
    const question = end.questions[number];
    const shownAt = performance.now();
    let previous = null; // the answer a misclick fix replaces
    setText("quiz-position", `Question ${position + 1} of ${queue.length}`);
    element("quiz-bar").style.width = `${(100 * position) / queue.length}%`;
    setText("quiz-question", question.question);
    setText("quiz-outcome", "");
    next.hidden = true;
    misclick.hidden = true;

    const buttons = [];
    const enable = (enabled) => {
      for (const button of buttons) button.disabled = !enabled;
    };
    const choose = async (choice) => {
      enable(false);
      setText("quiz-outcome", "Saving…");
      const body = {
        id: crypto.randomUUID(),
        quiz: end.quiz,
        question: number,
        choice,
        response_ms: Math.round(performance.now() - shownAt),
        time: new Date().toISOString(),
        replaces: previous,
      };
      let result;
      try {
        const response = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        if (!response.ok) throw new Error(String(response.status));
        result = await response.json();
      } catch {
        setText("quiz-outcome", "Could not save the answer. Tap it again.");
        enable(true);
        return;
      }
      end.answered[number] = { choice, key: result.key, id: result.id };
      previous = result.id;
      for (const button of buttons) {
        const letter = button.dataset.letter || null;
        button.classList.toggle("right", letter === result.key);
        button.classList.toggle("wrong", letter !== result.key && letter === choice);
      }
      setText(
        "quiz-outcome",
        result.correct ? "Right." : `Not quite: the answer is ${result.key}.`,
      );
      next.textContent = position + 1 < queue.length ? "Next question" : "See the result";
      next.hidden = false;
      misclick.hidden = false;
      next.onclick = () => { position += 1; ask(); };
      misclick.onclick = () => {
        misclick.hidden = true;
        next.hidden = true;
        setText("quiz-outcome", "Which one did you mean to tap?");
        for (const button of buttons) button.classList.remove("right", "wrong");
        enable(true);
      };
    };

    const options = question.options.map((text, index) => [LETTERS[index], `${LETTERS[index]}. ${text}`]);
    for (const [letter, label] of [...options, [null, "I don't know"]]) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "choice";
      button.textContent = label;
      if (letter) button.dataset.letter = letter;
      button.onclick = () => void choose(letter);
      buttons.push(button);
    }
    choices.replaceChildren(...buttons);
    scrollOptionsToTop();
  };

  // "How was it?", asked once, before the questions (so the score cannot colour it): how easy
  // the chapter was and how much the reader enjoyed it, each from 1 to 5, saved together.
  const HOW_IT_WAS = [
    ["ease", "How easy was this chapter?", ["Very hard", "Hard", "OK", "Easy", "Very easy"]],
    ["enjoyment", "How much did you enjoy it?",
      ["Not at all", "A little", "It was fine", "Liked it", "Loved it"]],
  ];
  const askHowItWas = (step = 0, given = {}) => {
    const [name, prompt, labels] = HOW_IT_WAS[step];
    setText("quiz-position", `How was it? ${step + 1} of ${HOW_IT_WAS.length}`);
    element("quiz-bar").style.width = "0%";
    setText("quiz-question", prompt);
    setText("quiz-outcome", "");
    next.hidden = true;
    misclick.hidden = true;
    const buttons = labels.map((label, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "choice";
      button.textContent = `${index + 1} · ${label}`;
      button.onclick = async () => {
        const answers = { ...given, [name]: index + 1 };
        if (step + 1 < HOW_IT_WAS.length) {
          askHowItWas(step + 1, answers);
          return;
        }
        for (const other of buttons) other.disabled = true;
        setText("quiz-outcome", "Saving…");
        try {
          const response = await fetch(url.replace(/quiz$/, "rating"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id: crypto.randomUUID(), ...answers, time: new Date().toISOString() }),
          });
          if (!response.ok) throw new Error(String(response.status));
        } catch {
          setText("quiz-outcome", "Could not save. Tap it again.");
          for (const other of buttons) other.disabled = false;
          return;
        }
        end.rated = true;
        if (queue.length) ask();
        else close(); // no quiz, or its questions were answered before: nothing more to show
      };
      return button;
    });
    choices.replaceChildren(...buttons);
    scrollOptionsToTop();
  };

  leave = close;
  if (end.rated) ask();
  else askHowItWas();
}
