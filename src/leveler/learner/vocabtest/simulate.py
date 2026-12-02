"""Run the real adaptive procedure (`Session`) against synthetic learners.

A synthetic learner knows a word of rank r with P = sigmoid(a (theta - ln r)).
An overclaiming learner also says "know" to a fraction `c` of the words it
does not know and of the pseudowords. For each learner and each number of
items we compare the estimated number of known words among the top 30k with
the true number: bias (mean error) and spread (sd), both in % of the truth,
plus how often the 90% interval contains the truth.

The bank is synthetic (every rank 1..30,000 is a word, pseudowords spread
over the same ranks), so no data files are needed.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass

from leveler.learner.vocabtest import model, storage
from leveler.learner.vocabtest.bank import Bank, Item
from leveler.learner.vocabtest.session import Session

CHECKPOINTS = (40, 80, 120, 200)


@dataclass(frozen=True)
class Learner:
    rank50: int
    a: float
    overclaim: float = 0.0

    @property
    def theta(self) -> float:
        return math.log(self.rank50)

    def p(self, rank: float) -> float:
        return model.sigmoid(self.a * (self.theta - math.log(rank)))

    @property
    def known(self) -> float:
        return model.known_count(self.theta, self.a)


LEARNERS = [Learner(r, a, c) for r in (1500, 4000, 10000) for a in (1.0, 2.0) for c in (0.0, 0.1)]


def synthetic_bank(n: int = model.TOP_N, n_pseudo: int = 3000, seed: int = 0) -> Bank:
    rng = random.Random(seed)
    items = [Item(f"w{r}", "NOUN", r) for r in range(1, n + 1)]
    pseudos = [
        {
            "word": f"p{i}",
            "pos": "NOUN",
            "base": "",
            "base_rank": round(math.exp(rng.uniform(0, math.log(n)))),
        }
        for i in range(n_pseudo)
    ]
    return Bank(items, pseudos)


def run_one(bank: Bank, learner: Learner, n_items: int, seed: int) -> dict[int, dict]:
    """One simulated session; the estimates after each checkpoint."""
    rng = random.Random(seed)
    session = Session.new(bank, None, n_items, storage.Results(), seed=seed)
    out = {}
    while not session.done:
        p = session.pending
        if p["pseudo"]:
            says_know = rng.random() < learner.overclaim
        else:
            knows = rng.random() < learner.p(p["item"].rank)
            says_know = knows or rng.random() < learner.overclaim
        session.answer(p["index"], storage.KNOW if says_know else storage.DONT, 0)
        if session.answered in CHECKPOINTS:
            pseudos = [e for e in session.events if e["type"] == "pseudo"]
            fa = sum(e["answer"] == storage.KNOW for e in pseudos) / len(pseudos) if pseudos else 0
            obs = [
                (e["rank"], e["answer"] == storage.KNOW)
                for e in session.events
                if e["type"] == "word"
            ]
            raw = model.summary(session.session_fit, draws=200, seed=seed)
            adj = model.summary(model.fit(obs, floor=fa), draws=200, seed=seed)
            out[session.answered] = {"raw": raw, "adj": adj}
    return out


def _stats(estimates: list[dict], truth: float) -> tuple[float, float, float]:
    errs = [100 * (e["known"] - truth) / truth for e in estimates]
    cover = sum(lo <= truth <= hi for lo, hi in (e["known_90"] for e in estimates))
    return statistics.mean(errs), statistics.stdev(errs), 100 * cover / len(estimates)


def simulate(reps: int = 30, learners=LEARNERS, seed: int = 1, log=print) -> list[dict]:
    bank = synthetic_bank()
    rows = []
    for li, learner in enumerate(learners):
        runs = [run_one(bank, learner, max(CHECKPOINTS), seed + 1000 * li + r) for r in range(reps)]
        for n in CHECKPOINTS:
            raw = _stats([run[n]["raw"] for run in runs], learner.known)
            adj = _stats([run[n]["adj"] for run in runs], learner.known)
            rows.append(
                {"learner": learner, "n": n, "truth": learner.known, "raw": raw, "adj": adj}
            )
        log(f"  done: rank50 {learner.rank50}, a {learner.a}, overclaim {learner.overclaim}")
    return rows


def format_rows(rows: list[dict], reps: int) -> str:
    out = [
        f"Estimated known words among the top {model.TOP_N:,} ranks; {reps} simulated sessions "
        "per learner.",
        "bias / sd: mean and spread of the error in % of the truth; cov: % of 90% intervals "
        "containing the truth.",
        "raw = curve fitted to 'know' answers; adjusted = corrected for the pseudoword "
        "false-alarm rate.",
        "",
        f"{'rank50':>6} {'a':>4} {'over':>5} {'truth':>6} {'items':>5}   "
        f"{'raw bias':>8} {'sd':>5} {'cov':>4}   {'adj bias':>8} {'sd':>5} {'cov':>4}",
    ]
    for r in rows:
        lr = r["learner"]
        (rb, rs, rc), (ab, as_, ac) = r["raw"], r["adj"]
        out.append(
            f"{lr.rank50:>6} {lr.a:>4.1f} {lr.overclaim:>5.2f} {r['truth']:>6.0f} {r['n']:>5}   "
            f"{rb:>+8.1f} {rs:>5.1f} {rc:>4.0f}   {ab:>+8.1f} {as_:>5.1f} {ac:>4.0f}"
        )
    out += ["", "Over all learners (root mean square error, %):"]
    for n in CHECKPOINTS:
        sel = [r for r in rows if r["n"] == n]
        honest = [r for r in sel if r["learner"].overclaim == 0]
        over = [r for r in sel if r["learner"].overclaim > 0]
        out.append(
            f"  {n:>3} items: honest learners raw {_rmse(honest, 'raw'):5.1f}   "
            f"overclaiming learners raw {_rmse(over, 'raw'):5.1f}, adjusted "
            f"{_rmse(over, 'adj'):5.1f}   (all, adjusted {_rmse(sel, 'adj'):5.1f})"
        )
    return "\n".join(out)


def _rmse(rows: list[dict], key: str) -> float:
    if not rows:
        return float("nan")
    return math.sqrt(statistics.mean(r[key][0] ** 2 + r[key][1] ** 2 for r in rows))
