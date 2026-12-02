"""Does each source headword round-trip to a unit the analyser would produce?

For every Record, the bare lemma (e.g. 공부하다) is run through Kiwi and the
analyser. The headword *matches* if the analysis yields exactly one lexical
unit (ignoring endings/particles/punctuation, e.g. the 다/EF of a citation
form) whose candidate lemmas include the headword lemma:

  exact         ... with the same coarse POS (or the source has no POS)
  pos-mismatch  ... lemma found but with another POS (still found by the
                    "other-pos" lookup fallback, but worth knowing)
  fail          split into several units, or a different lemma

Checked on Kiwi's best analysis ("top1") and on any of its 3 best ("top3").
Isolated words are harder than words in context (바다 alone -> NNP), so
these rates are a lower bound on how well running text will match.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from leveler.text.analyser import Analyser, Unit
from leveler.text.lexicon.sources import Record


def _lexical(units: list[Unit]) -> list[Unit]:
    return [u for u in units if u.candidates]


def classify(rec: Record, units: list[Unit]) -> str:
    lex = _lexical(units)
    if len(lex) != 1:
        return "fail"
    cands = lex[0].lemmas
    if any(lemma == rec.lemma and (rec.pos is None or pos == rec.pos) for lemma, pos in cands):
        return "exact"
    if any(lemma == rec.lemma for lemma, _ in cands):
        return "pos-mismatch"
    return "fail"


@dataclass
class Outcome:
    record: Record
    top1: str
    top3: str
    analysis: str  # Kiwi's best analysis, for the failure examples


def check(records: list[Record], analyser: Analyser) -> list[Outcome]:
    outcomes = []
    order = {"exact": 0, "pos-mismatch": 1, "fail": 2}
    for rec in records:
        analyses = analyser.analyse_top_n(rec.lemma, 3)
        results = [classify(rec, units) for units in analyses] or ["fail"]
        best = analyses[0] if analyses else []
        outcomes.append(
            Outcome(
                record=rec,
                top1=results[0],
                top3=min(results, key=order.__getitem__),
                analysis=" ".join(u.morph_str for u in best),
            )
        )
    return outcomes


_BANDS = [("1-5k", 5000), ("5k-20k", 20000), ("20k-100k", 100000), (">100k", float("inf"))]


def summarise(outcomes: list[Outcome]) -> dict:
    n = len(outcomes)
    top1 = Counter(o.top1 for o in outcomes)
    top3 = Counter(o.top3 for o in outcomes)
    by_pos: dict[str, Counter] = {}
    for o in outcomes:
        by_pos.setdefault(o.record.pos or "-", Counter())[o.top1] += 1
    bands: dict[str, Counter] = {}
    for o in outcomes:
        r = o.record.rank
        if r is not None:
            band = next(name for name, hi in _BANDS if r <= hi)
            bands.setdefault(band, Counter())[o.top1] += 1
    return {
        "headwords": n,
        "hyphenated": sum("-" in o.record.headword for o in outcomes),
        "top1_by_rank_band": {
            b: {"n": sum(bands[b].values()), "exact": bands[b]["exact"]}
            for b, _ in _BANDS
            if b in bands
        },
        "top1": {k: top1[k] for k in ("exact", "pos-mismatch", "fail")},
        "top3": {k: top3[k] for k in ("exact", "pos-mismatch", "fail")},
        "top1_by_pos": {
            pos: {"n": sum(c.values()), "exact": c["exact"]} for pos, c in sorted(by_pos.items())
        },
    }
