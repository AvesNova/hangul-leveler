"""One test session: adaptive item selection, answers, meaning checks.

Selection, item by item:
  1. The first SWEEP items are a coarse sweep: one word from each of SWEEP
     equal slices of ln rank between 50 and 30,000, in shuffled order.
  2. After that, with probability 1 - EXPLORE the target rank is drawn
     (uniformly in ln rank) from the band where the current fit puts
     P(know) between 0.8 and 0.2; otherwise from the whole range, so that
     the slope stays identifiable.
  3. The word is a random one of the few unused bank words nearest the target.
About PSEUDO_SHARE of the positions, chosen at random when the session
starts, show a pseudoword instead (one made from a word near the target
rank). A "know" on a word with a gloss is followed, with probability
MEANING_SHARE, by a four-option meaning check.

The fit that steers selection uses every session's answers (so later
sessions start informed); the fit stored with each answer uses only this
session's, so sessions can be compared with each other.

No word or pseudoword answered in any earlier session is shown again.
"""

from __future__ import annotations

import bisect
import datetime as dt
import math
import random
from pathlib import Path

from . import model, storage
from .bank import Bank, Item

SWEEP = 12
SWEEP_RANGE = (50, 30000)
EXPLORE = 0.25
BAND = (0.8, 0.2)
PSEUDO_SHARE = 0.17
MEANING_SHARE = 0.2
NEAREST = 6  # pick among this many unused words nearest the target
DEFAULT_ITEMS = 120


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="microseconds")


class Selector:
    """Chooses target ranks and unused words or pseudowords near them."""

    def __init__(self, bank: Bank, used: set[str], rng: random.Random):
        self.items = bank.items
        self.ranks = [i.rank for i in self.items]
        self.pseudos = sorted(bank.pseudos, key=lambda p: p["base_rank"])
        self.pseudo_ranks = [p["base_rank"] for p in self.pseudos]
        self.used = used
        self.rng = rng
        self.sweep_order = list(range(SWEEP))
        rng.shuffle(self.sweep_order)
        self.glossed: dict[str, list[Item]] = {}
        for item in self.items:
            if item.gloss:
                self.glossed.setdefault(item.pos, []).append(item)

    def target_rank(self, k: int, fit: model.Fit) -> float:
        """Target rank for the k-th item (0-based) of the session."""
        lo, hi = (math.log(r) for r in SWEEP_RANGE)
        if k < SWEEP:
            u = (self.sweep_order[k] + self.rng.random()) / SWEEP
        elif self.rng.random() < EXPLORE:
            u = self.rng.random()
        else:
            band = [math.log(fit.rank_at(p)) for p in BAND]
            return math.exp(self.rng.uniform(*band))
        return math.exp(lo + u * (hi - lo))

    def _near(self, keys: list[int], values: list, rank: float, word) -> object | None:
        """A random one of the NEAREST unused entries closest to `rank` in ln rank."""
        i = bisect.bisect_left(keys, rank)
        left, right, found = i - 1, i, []
        x = math.log(max(rank, 1))
        while len(found) < NEAREST and (left >= 0 or right < len(keys)):
            dl = x - math.log(keys[left]) if left >= 0 else math.inf
            dr = math.log(keys[right]) - x if right < len(keys) else math.inf
            j = left if dl <= dr else right
            if dl <= dr:
                left -= 1
            else:
                right += 1
            if word(values[j]) not in self.used:
                found.append(values[j])
        return self.rng.choice(found) if found else None

    def word_near(self, rank: float) -> Item | None:
        return self._near(self.ranks, self.items, rank, lambda i: i.word)

    def pseudo_near(self, rank: float) -> dict | None:
        return self._near(self.pseudo_ranks, self.pseudos, rank, lambda p: p["word"])

    def meaning_options(self, item: Item) -> list[str] | None:
        """The gloss and three distractors from words of similar rank and the
        same POS, shuffled; None if there are not enough distractors."""
        pool = [i for i in self.glossed.get(item.pos, []) if i.word != item.word]
        pool.sort(key=lambda i: abs(math.log(i.rank / item.rank)))
        glosses: list[str] = []
        seen = {item.gloss.lower()}
        for cand in self.rng.sample(pool[:15], min(15, len(pool))):
            if cand.gloss.lower() not in seen:
                seen.add(cand.gloss.lower())
                glosses.append(cand.gloss)
            if len(glosses) == 3:
                break
        if len(glosses) < 3:
            return None
        options = [item.gloss, *glosses]
        self.rng.shuffle(options)
        return options


class Session:
    """State of one session. Every change is appended to its JSONL file
    first, so `resume` can rebuild the state after a server restart."""

    def __init__(self, bank: Bank, path: Path | None, history: storage.Results, start: dict):
        self.bank = bank
        self.path = path
        self.id = start["session"]
        self.n_items = start["n_items"]
        self.pseudo_at = set(start["pseudo_at"])
        self.rng = random.Random(start["seed"])
        self.history_obs = [(e["rank"], e["answer"] == storage.KNOW) for e in history.words]
        used = {e["word"] for e in history.words + history.pseudos}
        self.selector = Selector(bank, used, self.rng)
        self.events: list[dict] = [start]
        self.answered = 0
        self.session_fit = model.fit([])
        self.steer_fit = model.fit(self.history_obs)
        self.pending: dict | None = None  # what the learner is looking at
        self.done = False

    # --- creating and resuming -------------------------------------------------

    @classmethod
    def new(
        cls,
        bank: Bank,
        directory: Path | None,
        n_items: int,
        history: storage.Results,
        seed: int | None = None,
    ) -> Session:
        """Start a session. With `directory` None nothing is written (simulation)."""
        sid = dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        path = None
        if directory is not None:
            path = directory / f"{sid}.jsonl"
            while path.exists():
                sid += "x"
                path = directory / f"{sid}.jsonl"
        if seed is None:
            seed = random.SystemRandom().randrange(2**32)
        rng = random.Random(seed)
        n_pseudo = round(PSEUDO_SHARE * n_items)
        # not among the first three items, so the test starts with real words
        pseudo_at = sorted(rng.sample(range(3, n_items), min(n_pseudo, max(n_items - 3, 0))))
        start = {
            "type": "start",
            "ts": now(),
            "session": sid,
            "n_items": n_items,
            "seed": seed,
            "pseudo_at": pseudo_at,
            "bank_items": len(bank.items),
        }
        if path:
            storage.append(path, start)
        session = cls(bank, path, history, start)
        session._advance()
        return session

    @classmethod
    def resume(cls, bank: Bank, path: Path, history: storage.Results) -> Session:
        events = storage.read(path)
        session = cls(bank, path, history, events[0])
        session.events = events
        words = [(e["rank"], e["answer"] == storage.KNOW) for e in events if e["type"] == "word"]
        session.answered = sum(e["type"] in ("word", "pseudo") for e in events)
        session.selector.used |= {e["word"] for e in events if "word" in e}
        session.session_fit = model.fit(words)
        session.steer_fit = model.fit(session.history_obs + words)
        session.rng.seed(events[0]["seed"] + len(events))  # fresh but reproducible
        if any(e["type"] == "end" for e in events):
            session.done = True
        else:
            session._advance()
        return session

    # --- answering -------------------------------------------------------------

    def _log(self, event: dict) -> None:
        event = {"ts": now(), "session": self.id, **event}
        if self.path:
            storage.append(self.path, event)
        self.events.append(event)

    def _word_obs(self) -> list[tuple[int, bool]]:
        return [
            (e["rank"], e["answer"] == storage.KNOW) for e in self.events if e["type"] == "word"
        ]

    def answer(self, index: int, answer: str, rt_ms: int) -> None:
        """Record an answer to item `index`. A stale or repeated submission
        (double tap, retried request) is ignored."""
        p = self.pending
        if self.done or p is None or p["kind"] != "item" or p["index"] != index:
            return
        if answer not in storage.ANSWERS:
            raise ValueError(f"answer must be one of {storage.ANSWERS}")
        self.answered += 1
        if p["pseudo"]:
            pw = p["pseudo"]
            self._log(
                {
                    "type": "pseudo",
                    "index": index,
                    "word": pw["word"],
                    "pos": pw["pos"],
                    "base": pw["base"],
                    "base_rank": pw["base_rank"],
                    "answer": answer,
                    "rt_ms": rt_ms,
                }
            )
        else:
            item: Item = p["item"]
            obs = self._word_obs() + [(item.rank, answer == storage.KNOW)]
            self.session_fit = model.fit(obs, start=self.session_fit)
            self.steer_fit = model.fit(self.history_obs + obs, start=self.steer_fit)
            self._log(
                {
                    "type": "word",
                    "index": index,
                    "word": item.word,
                    "rank": item.rank,
                    "pos": item.pos,
                    "answer": answer,
                    "rt_ms": rt_ms,
                    "fit": self.session_fit.to_json(),
                }
            )
            if answer == storage.KNOW and item.gloss and self.rng.random() < MEANING_SHARE:
                options = self.selector.meaning_options(item)
                if options:
                    self.pending = {
                        "kind": "meaning",
                        "index": index,
                        "item": item,
                        "options": options,
                    }
                    return
        self._advance()

    def meaning(self, index: int, choice: int, rt_ms: int) -> None:
        """`choice` indexes the options; -1 means "I don't actually know"."""
        p = self.pending
        if self.done or p is None or p["kind"] != "meaning" or p["index"] != index:
            return
        item: Item = p["item"]
        chosen = p["options"][choice] if 0 <= choice < len(p["options"]) else None
        self._log(
            {
                "type": "meaning",
                "index": index,
                "word": item.word,
                "rank": item.rank,
                "gloss": item.gloss,
                "options": p["options"],
                "choice": chosen,
                "correct": chosen == item.gloss,
                "rt_ms": rt_ms,
            }
        )
        self._advance()

    def stop(self) -> None:
        if not self.done:
            self._finish("stopped")

    def _finish(self, reason: str) -> None:
        self._log({"type": "end", "reason": reason, "answered": self.answered})
        self.pending, self.done = None, True

    def _advance(self) -> None:
        k = self.answered
        if k >= self.n_items:
            self._finish("finished")
            return
        target = self.selector.target_rank(k, self.steer_fit)
        pw = self.selector.pseudo_near(target) if k in self.pseudo_at else None
        item = None if pw else self.selector.word_near(target)
        if pw is None and item is None:
            self._finish("bank exhausted")
            return
        word = pw["word"] if pw else item.word
        self.selector.used.add(word)
        self.pending = {"kind": "item", "index": k, "word": word, "item": item, "pseudo": pw}

    # --- for the web page ------------------------------------------------------

    def view(self) -> dict:
        """What the page needs. Never says whether an item is a pseudoword."""
        out = {
            "session": self.id,
            "answered": self.answered,
            "n_items": self.n_items,
            "done": self.done,
            "pending": None,
        }
        p = self.pending
        if p and p["kind"] == "item":
            out["pending"] = {"kind": "item", "index": p["index"], "word": p["word"]}
        elif p:
            out["pending"] = {
                "kind": "meaning",
                "index": p["index"],
                "word": p["item"].word,
                "options": p["options"],
            }
        return out


# --- results ---------------------------------------------------------------------


def _curve(raw: model.Fit, adjusted: model.Fit | None) -> list[list[float]]:
    """[rank, raw P, adjusted P] at 61 points, log-spaced."""
    lo, hi = math.log(SWEEP_RANGE[0] / 2), math.log(model.TOP_N * 2)
    xs = [math.exp(lo + (hi - lo) * i / 60) for i in range(61)]
    return [
        [round(x), round(raw.p(x), 4), round(adjusted.p(x), 4) if adjusted else None] for x in xs
    ]


def results_view(results: storage.Results) -> dict:
    """Headline numbers, the curves and the answered words, for the results page."""
    raw = results.fit()
    fa = results.false_alarm_rate
    adjusted = results.fit(floor=fa) if fa else None
    return {
        "words": len(results.words),
        "pseudos": len(results.pseudos),
        "meanings": len(results.meanings),
        "sessions": results.sessions,
        "fit": raw.to_json(),
        "raw": model.summary(raw),
        "false_alarm_rate": fa,
        "meaning_accuracy": results.meaning_accuracy,
        "adjusted": model.summary(adjusted) if adjusted else None,
        "curve": _curve(raw, adjusted),
        "points": [[e["rank"], e["answer"], e["word"]] for e in results.words],
    }
