"""Session logs: one append-only JSONL file per session.

Every line is one event, a JSON object with a `type`:

  start    session id, time, number of items, seed, which positions are pseudowords
  word     a real word: word, rank, pos, answer (know / unsure / dont), rt_ms,
           and `fit`: the curve fitted to this session's word answers so far
  pseudo   a pseudoword: word, base (the real word it came from), answer, rt_ms
  meaning  a meaning check after a "know": word, options, choice, correct, rt_ms
  end      the session was finished or stopped

Nothing is ever rewritten. `load_all` merges every session into what the
scorer needs: one curve fitted to all word answers, and the words that were
answered directly (latest answer wins; a failed meaning check means unknown).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..scorer import CurveModel
from . import model

KNOW, UNSURE, DONT = "know", "unsure", "dont"
ANSWERS = (KNOW, UNSURE, DONT)


def append(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def session_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.jsonl")) if directory.exists() else []


@dataclass
class Results:
    """Everything the test has measured, merged over sessions."""

    words: list[dict] = field(default_factory=list)
    pseudos: list[dict] = field(default_factory=list)
    meanings: list[dict] = field(default_factory=list)
    sessions: int = 0

    def add(self, events: list[dict]) -> None:
        self.sessions += 1
        for e in events:
            if e["type"] == "word":
                self.words.append(e)
            elif e["type"] == "pseudo":
                self.pseudos.append(e)
            elif e["type"] == "meaning":
                self.meanings.append(e)

    def fit(self, floor: float = 0.0) -> model.Fit:
        """The curve fitted to every word answer; see `model.fit` for `floor`."""
        return model.fit([(e["rank"], e["answer"] == KNOW) for e in self.words], floor)

    @property
    def false_alarm_rate(self) -> float | None:
        if not self.pseudos:
            return None
        return sum(e["answer"] == KNOW for e in self.pseudos) / len(self.pseudos)

    @property
    def meaning_accuracy(self) -> float | None:
        if not self.meanings:
            return None
        return sum(e["correct"] for e in self.meanings) / len(self.meanings)

    def observed(self) -> dict[str, bool]:
        """word -> known, from direct answers. Events are in time order, so
        a later answer overrides an earlier one; a failed meaning check (which
        always follows its "know") turns the word to unknown."""
        out: dict[str, bool] = {}
        for e in sorted(self.words + self.meanings, key=lambda e: e["ts"]):
            if e["type"] == "word":
                out[e["word"]] = e["answer"] == KNOW
            elif not e["correct"]:
                out[e["word"]] = False
        return out


def load_all(directory: Path) -> Results:
    results = Results()
    for path in session_files(directory):
        results.add(read(path))
    return results


def known_model(directory: Path) -> tuple[CurveModel, str] | None:
    """The scorer's model from all test sessions, and a one-line description;
    None if there are no answers yet. Uses the overclaiming-adjusted curve
    when pseudowords were answered."""
    results = load_all(directory)
    if not results.words:
        return None
    fa = results.false_alarm_rate
    f = results.fit(floor=fa or 0.0)
    how = f"adjusted for {100 * fa:.0f}% false alarms" if fa else "not adjusted"
    desc = (
        f"vocabulary test: {len(results.words)} answers in {results.sessions} sessions, "
        f"50% rank {f.rank50:.0f} ({how})"
    )
    return CurveModel(f.theta, f.a, results.observed()), desc
