"""Session logs: one append-only JSONL file per session.

Every line is one event, a JSON object with a `type`:

  start    session id, time, number of items, seed, which positions are pseudowords
  word     a real word: word, rank, pos, answer (know / unsure / dont), rt_ms,
           and `fit`: the curve fitted to this session's word answers so far
  pseudo   a pseudoword: word, base (the real word it came from), answer, rt_ms
  meaning  a meaning check after a "know": word, options, choice, correct, rt_ms
  show     what the page is now showing (an item, or a meaning check with its
           options), written before it is shown, so that after a server
           restart exactly the same question is asked again
  end      the session was finished or stopped

Every event is fsynced before the server replies, so an answer the page
saw accepted is on disk. Nothing is ever rewritten. `load_all` merges
every session into what the scorer needs: one curve fitted to all word
answers, and the words that were answered directly (latest answer wins; a
failed meaning check means unknown).

Rules for turning answers into the scorer's model (`known_model`):

- A "know" followed by a failed meaning check is "not known", both in the
  curve fit and among the observed words.
- False alarms ("know" on a pseudoword) estimate overclaiming. With fewer
  than MIN_PSEUDOS pseudoword answers the rate is too noisy, so the curve
  is not adjusted. If more than MAX_FALSE_ALARM of them (counted against at
  least MIN_PSEUDOS answers) are "know", the test is invalid: it is
  reported, and `known_model` refuses it instead of fitting.
- The curve needs at least MIN_WORDS real-word answers.
- A tested word answered "know" counts as known (P = 1) only if a meaning
  check passed or the false-alarm rate is below TRUST_FALSE_ALARM. Otherwise
  P = curve / (floor + (1 - floor) * curve): the probability that the word is
  known given that the learner said so (Bayes, with the adjusted curve at
  the word's rank and floor = the false-alarm rate).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from leveler.learner.vocabtest import model
from leveler.text.scorer import CurveModel

KNOW, UNSURE, DONT = "know", "unsure", "dont"
ANSWERS = (KNOW, UNSURE, DONT)

MIN_PSEUDOS = 5
MAX_FALSE_ALARM = 0.4
TRUST_FALSE_ALARM = 0.05
MIN_WORDS = 20


class InvalidTest(ValueError):
    """The answers cannot support a vocabulary estimate."""


def append(path: Path, event: dict) -> None:
    """Append one event and fsync it, so an answer the page saw accepted
    survives a crash of the server or of the machine. If the file ends in a
    torn line (a write cut off by a crash), the event starts on a new line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
    with open(path, "a+b") as f:
        if f.seek(0, os.SEEK_END) > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                line = b"\n" + line
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def read(path: Path) -> list[dict]:
    """Every event in the file. A line that is not valid JSON can only be a
    write cut off by a crash; it is skipped (with a warning) rather than
    making the whole session unreadable."""
    events = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"warning: {path}:{n}: skipping a damaged line", file=sys.stderr)
    return events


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

    def _meaning_results(self) -> dict[tuple, bool]:
        """(session, word) -> passed, for every meaning check."""
        return {(m.get("session"), m["word"]): bool(m["correct"]) for m in self.meanings}

    def word_obs(self) -> list[tuple[int, bool]]:
        """(rank, known) per word answer; a "know" whose meaning check failed is not known."""
        checks = self._meaning_results()
        return [
            (
                e["rank"],
                e["answer"] == KNOW and checks.get((e.get("session"), e["word"])) is not False,
            )
            for e in self.words
        ]

    def fit(self, floor: float = 0.0) -> model.Fit:
        """The curve fitted to every word answer; see `model.fit` for `floor`."""
        return model.fit(self.word_obs(), floor)

    @property
    def false_alarm_rate(self) -> float | None:
        if not self.pseudos:
            return None
        return sum(e["answer"] == KNOW for e in self.pseudos) / len(self.pseudos)

    def floor(self) -> float:
        """The false-alarm rate used to adjust the curve: 0 below MIN_PSEUDOS answers."""
        if len(self.pseudos) < MIN_PSEUDOS:
            return 0.0
        return self.false_alarm_rate or 0.0

    def invalid(self) -> str | None:
        """Why the answers cannot be trusted, or None."""
        n = len(self.pseudos)
        claimed = sum(e["answer"] == KNOW for e in self.pseudos)
        if claimed > MAX_FALSE_ALARM * max(n, MIN_PSEUDOS):
            return (
                f"'know' on {claimed} of {n} made-up words (more than "
                f"{100 * MAX_FALSE_ALARM:.0f}%): the answers overclaim too much to estimate "
                "a vocabulary"
            )
        return None

    @property
    def meaning_accuracy(self) -> float | None:
        if not self.meanings:
            return None
        return sum(e["correct"] for e in self.meanings) / len(self.meanings)

    def observed(self, curve: model.Fit | None = None, floor: float = 0.0) -> dict[str, float]:
        """word -> P(known), from direct answers (see the module docstring).
        Events are in time order, so a later answer overrides an earlier one.
        Without `curve`, every unchecked "know" counts as known."""
        state: dict[str, dict] = {}
        for e in sorted(self.words + self.meanings, key=lambda e: e["ts"]):
            if e["type"] == "word":
                state[e["word"]] = {"know": e["answer"] == KNOW, "rank": e["rank"], "check": None}
            elif e["word"] in state:
                state[e["word"]]["check"] = bool(e["correct"])
        fa = self.false_alarm_rate
        trusted = curve is None or (len(self.pseudos) >= MIN_PSEUDOS and fa < TRUST_FALSE_ALARM)
        out = {}
        for word, s in state.items():
            if not s["know"] or s["check"] is False:
                out[word] = 0.0
            elif s["check"] or trusted or floor == 0:
                out[word] = 1.0
            else:
                c = curve.p(s["rank"])
                out[word] = c / (floor + (1 - floor) * c)
        return out


def load_all(directory: Path) -> Results:
    results = Results()
    for path in session_files(directory):
        results.add(read(path))
    return results


def known_model(directory: Path) -> tuple[CurveModel, str] | None:
    """The scorer's model from all test sessions, and a one-line description;
    None if there are no answers yet. Raises InvalidTest when there are too
    few word answers or too many false alarms."""
    results = load_all(directory)
    if not results.words:
        return None
    if len(results.words) < MIN_WORDS:
        raise InvalidTest(
            f"only {len(results.words)} real-word answers; at least {MIN_WORDS} are needed"
        )
    bad = results.invalid()
    if bad:
        raise InvalidTest(bad)
    floor = results.floor()
    f = results.fit(floor=floor)
    if floor:
        how = f"adjusted for {100 * floor:.0f}% false alarms"
    elif len(results.pseudos) < MIN_PSEUDOS:
        how = f"not adjusted: fewer than {MIN_PSEUDOS} pseudoword answers"
    else:
        how = "no false alarms"
    desc = (
        f"vocabulary test: {len(results.words)} answers in {results.sessions} sessions, "
        f"50% rank {f.rank50:.0f} ({how})"
    )
    return CurveModel(f.theta, f.a, results.observed(f, floor)), desc
