// The paragraph comparison page: one tap posts the choice and loads the next pair. The page
// knows the two texts only as first and second; which method wrote which stays on the server.
"use strict";

const comparison = document.getElementById("comparison");
const status = document.getElementById("comparison-status");
const buttons = [...document.querySelectorAll("button[data-choice]")];
const shownAt = performance.now();

async function choose(choice) {
  for (const button of buttons) button.disabled = true;
  status.textContent = "저장 중…";
  const body = {
    id: crypto.randomUUID(),
    pair: comparison.dataset.pair,
    shown_first: Number(comparison.dataset.shownFirst),
    choice,
    judge: comparison.dataset.judge,
    response_ms: Math.round(performance.now() - shownAt),
    comment: document.getElementById("comment").value,
    time: new Date().toISOString(),
  };
  try {
    const response = await fetch("/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw new Error(String(response.status));
  } catch {
    status.textContent = "저장하지 못했습니다. 다시 눌러 주세요.";
    for (const button of buttons) button.disabled = false;
    return;
  }
  window.location.reload();
}

for (const button of buttons) button.onclick = () => void choose(button.dataset.choice);
