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
from dataclasses import asdict
from pathlib import Path

from leveler.learner.vocabtest import model, storage
from leveler.learner.vocabtest.bank import Bank, Item
from leveler.text.lexicon.glosses import content_words

SWEEP = 12
SWEEP_RANGE = (50, 30000)
EXPLORE = 0.25
BAND = (0.8, 0.2)
PSEUDO_SHARE = 0.17
MEANING_SHARE = 0.2
NEAREST = 6  # pick among this many unused words nearest the target
DISTRACTOR_POOL = 40  # meaning-check distractors come from this many words nearest in rank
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
        self.glossed: dict[tuple, list[Item]] = {}  # (POS, gloss source) -> items
        for item in self.items:
            if item.gloss:
                self.glossed.setdefault((item.pos, item.gloss_source), []).append(item)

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
        """The gloss and three distractors, shuffled; None if there are not
        enough distractors. Distractors are glosses of words of the same POS,
        of similar rank and from the same gloss source, preferring ones of the
        same style (same source POS, such as 형용사; "be ..." or not; one or two
        parts), so that the wording gives nothing away. A distractor is
        skipped if it shares a content word with any meaning of the word (눈 is
        "eye" and "snow": "snowman" must not be a wrong answer) or with another
        option, or if the word's own gloss is one of the distractor word's
        meanings."""
        pool = self.glossed.get((item.pos, item.gloss_source), [])
        pool = [i for i in pool if i.word != item.word]
        pool.sort(key=lambda i: abs(math.log(i.rank / item.rank)))
        near = pool[:DISTRACTOR_POOL]
        taken = content_words(item.gloss) | set().union(*map(content_words, item.senses))
        mine = content_words(item.gloss)
        glosses: list[str] = []
        # same-style words may come from a wider rank window than the rest
        same = [c for c in pool[: 3 * DISTRACTOR_POOL] if _style(c) == _style(item)]
        same = self.rng.sample(same, len(same))[: DISTRACTOR_POOL // 2]
        rest = [c for c in self.rng.sample(near, len(near)) if _style(c) != _style(item)]
        for cand in same + rest:
            words = content_words(cand.gloss)
            if not words or words & taken:
                continue
            if mine & set().union(*map(content_words, cand.senses)):
                continue
            taken |= words
            glosses.append(cand.gloss)
            if len(glosses) == 3:
                break
        if len(glosses) < 3:
            return None
        options = [item.gloss, *glosses]
        self.rng.shuffle(options)
        return options


class Session:
    """State of one session. Every change, including what is being shown, is
    appended to its JSONL file first, so `resume` can rebuild exactly the same
    state after a server crash or restart."""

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
            return session
        shown = _unanswered_show(events)
        if shown and shown["kind"] == "meaning" and shown["index"] == session.answered - 1:
            # the "know" is logged; ask the same meaning check again
            item = Item(**shown["item"])
            session.pending = {
                "kind": "meaning",
                "index": shown["index"],
                "item": item,
                "options": shown["options"],
            }
        elif shown and shown["kind"] == "item" and shown["index"] == session.answered:
            item = Item(**shown["item"]) if shown["item"] else None
            session.pending = {
                "kind": "item",
                "index": shown["index"],
                "word": shown["word"],
                "item": item,
                "pseudo": shown["pseudo"],
            }
        else:  # written before show events existed, or cut off between two events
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

    def _stale(self, kind: str, index: int, word: str | None) -> bool:
        p = self.pending
        if self.done or p is None or p["kind"] != kind or p["index"] != index:
            return True
        shown = p["word"] if kind == "item" else p["item"].word
        return word is not None and word != shown

    def answer(self, index: int, answer: str, rt_ms: int, word: str | None = None) -> None:
        """Record an answer to item `index`. A stale or repeated submission
        (double tap, retried request, or a page still showing another word
        than the server's: `word` is what the page showed) is ignored."""
        p = self.pending
        if self._stale("item", index, word):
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
                    self._log(
                        {
                            "type": "show",
                            "kind": "meaning",
                            "index": index,
                            "word": item.word,
                            "item": _item_json(item),
                            "options": options,
                        }
                    )
                    self.pending = {
                        "kind": "meaning",
                        "index": index,
                        "item": item,
                        "options": options,
                    }
                    return
        self._advance()

    def meaning(self, index: int, choice: int, rt_ms: int, word: str | None = None) -> None:
        """`choice` indexes the options; -1 means "I don't actually know"."""
        p = self.pending
        if self._stale("meaning", index, word):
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
        self._log(
            {
                "type": "show",
                "kind": "item",
                "index": k,
                "word": word,
                "item": _item_json(item) if item else None,
                "pseudo": pw,
            }
        )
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


def _style(item: Item) -> tuple:
    return (item.gloss_pos, item.gloss.startswith("be "), item.gloss.count(";"))


def _item_json(item: Item) -> dict:
    return {**asdict(item), "senses": list(item.senses)}  # as it reads back from JSON


def _unanswered_show(events: list[dict]) -> dict | None:
    """The last `show` event if nothing answered it, else None."""
    shown = None
    for e in events:
        if e["type"] == "show":
            shown = e
        elif e["type"] in ("word", "pseudo", "meaning") and shown:
            answered_kind = "meaning" if e["type"] == "meaning" else "item"
            if shown["kind"] == answered_kind and shown["index"] == e.get("index"):
                shown = None
    return shown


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
    invalid = results.invalid()  # too many false alarms: report, do not adjust
    floor = results.floor()  # 0 below storage.MIN_PSEUDOS pseudoword answers
    adjusted = results.fit(floor=floor) if floor and not invalid else None
    note = None
    if fa and not floor:
        note = f"not adjusted: fewer than {storage.MIN_PSEUDOS} pseudoword answers"
    return {
        "invalid": invalid,
        "adjustment_note": note,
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
