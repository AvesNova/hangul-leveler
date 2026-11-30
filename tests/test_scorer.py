"""Coverage arithmetic on hand-built units and a tiny lexicon."""

import pytest

from leveler.analyser import Morph, Unit
from leveler.lexicon.table import Entry, Lexicon
from leveler.scorer import RankCutoff, fit, score


def _entry(lemma, pos, rank):
    return Entry(lemma, pos, rank, "test", {"test": rank}, {})


LEX = Lexicon(
    [
        _entry("먹다", "PRED", 50),
        _entry("밥", "NOUN", 300),
        _entry("고양이", "NOUN", 2000),
        _entry("사료", "NOUN", 9000),
        _entry("서울", "PROPER", None),
    ]
)


def _unit(lemma, pos, category):
    m = Morph(lemma, "X", 0, len(lemma))
    cands = ((lemma, pos),) if category != "grammar" else ()
    return Unit((m,), category, cands, 0)


def _text(*spec):
    return [LEX.resolve(_unit(*s)) for s in spec]


# 6 content tokens / 5 types: 먹다 x2, 밥, 고양이, 사료, 쿠키(out of lexicon)
TEXT = _text(
    ("먹다", "PRED", "content"),
    ("먹다", "PRED", "content"),
    ("밥", "NOUN", "content"),
    ("고양이", "NOUN", "content"),
    ("사료", "NOUN", "content"),
    ("쿠키", "NOUN", "content"),
    ("을", "JKO", "grammar"),
    ("었", "EP", "grammar"),
    ("서울", "PROPER", "proper"),
    (".", "SF", "other"),
)


def test_counts_and_coverage():
    s = score(TEXT, RankCutoff(1000))
    assert s.category_tokens == {"content": 6, "grammar": 2, "proper": 1, "other": 1}
    assert s.content_tokens == 6 and s.content_types == 5
    assert s.token_coverage == pytest.approx(3 / 6)  # 먹다 x2 + 밥
    assert s.type_coverage == pytest.approx(2 / 5)
    assert [u.lemma for u in s.unknown] == ["쿠키", "사료", "고양이"]  # ties: rarest first
    assert [u.lemma for u in s.out_of_lexicon] == ["쿠키"]
    assert [u.lemma for u in s.proper] == ["서울"]


def test_cutoff_is_inclusive():
    assert RankCutoff(300)(_entry("밥", "NOUN", 300)) == 1.0
    assert RankCutoff(299)(_entry("밥", "NOUN", 300)) == 0.0
    assert RankCutoff(10**6)(_entry("x", "NOUN", None)) == 0.0  # unranked = unknown
    assert RankCutoff(10**6)(None) == 0.0


def test_probabilistic_model_gives_expected_coverage():
    def half_known(entry):
        return 0.5 if entry else 0.0

    s = score(TEXT, half_known)
    assert s.token_coverage == pytest.approx(0.5 * 5 / 6)
    assert s.type_coverage == pytest.approx(0.5 * 4 / 5)


def test_fit_is_monotonic():
    points = fit(TEXT, [10, 100, 1000, 5000, 10000])
    covs = [p.token_coverage for p in points]
    assert covs == sorted(covs)
    assert covs[0] == 0.0 and covs[-1] == pytest.approx(5 / 6)


def test_empty_text():
    s = score([], RankCutoff(1000))
    assert s.content_tokens == 0 and s.token_coverage == 1.0
