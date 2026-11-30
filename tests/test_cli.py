"""End-to-end: the CLI on the sample passage, with the shipped lexicon."""

import json

from conftest import DATA
from leveler.cli import main
from leveler.lexicon.roundtrip import classify
from leveler.lexicon.sources import Record

SAMPLE = str(DATA / "sample_passage.txt")


def _json(capsys, argv):
    main(argv + ["--json"])
    return json.loads(capsys.readouterr().out)


def test_score_sample_passage(capsys, lexicon_path):
    s = _json(capsys, ["score", SAMPLE, "--known-rank", "5000", "--lexicon", str(lexicon_path)])
    cats = s["category_tokens"]
    assert cats["content"] > 150 and cats["grammar"] > 150
    assert 0.5 < s["token_coverage"] < 1.0
    assert s["known_tokens"] == round(s["token_coverage"] * s["content_tokens"], 6)
    proper = {u["lemma"] for u in s["proper"]}
    assert "민지" in proper
    unknown = {u["lemma"] for u in s["unknown"]}
    assert "먹다" not in unknown and "고양이" not in unknown
    oov = {u["lemma"] for u in s["out_of_lexicon"]}
    assert oov <= unknown


def test_fit_sample_passage(capsys, lexicon_path):
    points = _json(
        capsys, ["fit", SAMPLE, "--grid", "500,2000,5000,20000", "--lexicon", str(lexicon_path)]
    )
    assert [p["n"] for p in points] == [500, 2000, 5000, 20000]
    covs = [p["token_coverage"] for p in points]
    assert covs == sorted(covs)


def test_explain(capsys, lexicon_path):
    rows = _json(
        capsys,
        [
            "explain",
            "철수는 공부하기 싫어서 컴퓨터 게임을 해 버렸다.",
            "--lexicon",
            str(lexicon_path),
        ],
    )
    study = next(r for r in rows if r["unit"] == "공부하다")
    assert study["category"] == "content" and study["known"] == "known"
    assert study["morphemes"] == "공부/NNG + 하/XSV"
    assert next(r for r in rows if r["unit"] == "버리다")["known"] == "assumed"
    assert next(r for r in rows if r["unit"] == "철수")["known"] == "excluded"
    main(
        [
            "explain",
            "그 소식을 듣자마자 눈물이 쏟아질 수밖에 없었다.",
            "--lexicon",
            str(lexicon_path),
        ]
    )
    assert "쏟아지다" in capsys.readouterr().out


def test_roundtrip_classify(analyser):
    def rec(word, pos):
        return Record("t", word, word, pos, 1)

    assert classify(rec("공부하다", "PRED"), analyser.analyse("공부하다")) == "exact"
    assert classify(rec("좋다", None), analyser.analyse("좋다")) == "exact"
    # Kiwi splits -어지다 verbs into stem + ending + auxiliary 지다
    assert classify(rec("좋아지다", "PRED"), analyser.analyse("좋아지다")) == "fail"
