// The comprehension quiz after a section of a rewritten book: one question at a time, five
// options and "I don't know". Each answer is posted at once; the server grades and logs it and
// returns the key, so right and wrong are shown before the next question. A misclick can be
// changed (the new answer replaces the old one in the log). Nothing is graded here.
// Before the first question the reader is asked once how the section read (easy, ok, hard).
"use strict";

import { base } from "/static/reader_mode.js";

const element = (id) => document.getElementById(id);
const LETTERS = "ABCDE";

let open = false;

export function quizOpen() {
  return open;
}

export function pendingQuestions(quiz) {
  if (!quiz) return [];
  return quiz.questions.map((_, number) => number).filter((n) => !(n in quiz.answered));
}

function setText(id, text) {
  element(id).textContent = text;
}

// Each step starts with its options at the top, not where the last step was scrolled to.
function scrollOptionsToTop() {
  element("quiz-choices").scrollTop = 0;
}

// Shows the quiz of `content` (a chapter's data) over the page; `finished()` runs on Continue.
export function openQuiz(content, finished) {
  const quiz = content.quiz;
  const panel = element("section-quiz");
  const choices = element("quiz-choices");
  const next = element("quiz-next");
  const misclick = element("quiz-misclick");
  const url = `${base}/books/${encodeURIComponent(content.book)}/chapters/${content.chapter}/quiz`;
  const queue = pendingQuestions(quiz);
  let position = 0;
  open = true;
  panel.hidden = false;

  const close = () => {
    open = false;
    panel.hidden = true;
    finished();
  };

  const showResults = () => {
    const answers = Object.values(quiz.answered);
    const right = answers.filter((a) => a.choice === a.key).length;
    setText("quiz-position", "Done");
    element("quiz-bar").style.width = "100%";
    setText("quiz-question", `You answered ${right} of ${quiz.questions.length} right.`);
    choices.replaceChildren();
    scrollOptionsToTop();
    setText("quiz-outcome", "");
    misclick.hidden = true;
    next.textContent = "Continue reading";
    next.hidden = false;
    next.onclick = close;
  };

  const ask = () => {
    if (position >= queue.length) {
      showResults();
      return;
    }
    const number = queue[position];
    const question = quiz.questions[number];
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
      quiz.answered[number] = { choice, key: result.key, id: result.id };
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

  // How the section read, asked once, before the questions (so the score cannot colour it).
  const askRating = () => {
    setText("quiz-position", "Before the questions");
    element("quiz-bar").style.width = "0%";
    setText("quiz-question", "How did this section read?");
    setText("quiz-outcome", "");
    next.hidden = true;
    misclick.hidden = true;
    const buttons = [["easy", "Easy"], ["ok", "OK"], ["hard", "Hard"]].map(([rating, label]) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "choice";
      button.textContent = label;
      button.onclick = async () => {
        for (const other of buttons) other.disabled = true;
        setText("quiz-outcome", "Saving…");
        try {
          const response = await fetch(url.replace(/quiz$/, "rating"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id: crypto.randomUUID(), rating, time: new Date().toISOString() }),
          });
          if (!response.ok) throw new Error(String(response.status));
        } catch {
          setText("quiz-outcome", "Could not save the rating. Tap it again.");
          for (const other of buttons) other.disabled = false;
          return;
        }
        quiz.rating = rating;
        ask();
      };
      return button;
    });
    choices.replaceChildren(...buttons);
    scrollOptionsToTop();
  };

  element("quiz-later").onclick = close;
  if (quiz.rating) ask();
  else askRating();
}
