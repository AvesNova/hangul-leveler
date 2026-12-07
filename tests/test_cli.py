"""End-to-end: the CLI on the sample passage, with the shipped lexicon."""

import io
import json
from pathlib import Path

import pytest

from conftest import DATA
from leveler.cli import main
from leveler.text.lexicon.roundtrip import classify
from leveler.text.lexicon.sources import Record

SAMPLE = str(DATA / "sample_passage.txt")
NAMES = str(DATA / "sample_passage.names")


def _json(capsys, argv):
    main(argv + ["--json"])
    return json.loads(capsys.readouterr().out)


def test_score_sample_passage(capsys, lexicon_path, joint_learner_args):
    args = ["score", SAMPLE, "--lexicon", str(lexicon_path), *joint_learner_args]
    s = _json(capsys, args + ["--names", NAMES])
    cats = s["category_tokens"]
    assert cats["content"] > 150 and cats["grammar"] > 150
    assert 0.5 < s["token_coverage"] < 1.0
    assert s["known_tokens"] == pytest.approx(s["token_coverage"] * s["content_tokens"])
    proper = {u["lemma"] for u in s["proper"]}
    assert proper == {"민지"}
    unknown = {u["lemma"] for u in s["unknown"]}
    assert "먹다" not in unknown and "고양이" not in unknown
    oov = {u["lemma"] for u in s["out_of_lexicon"]}
    ranked = {u["lemma"] for u in s["ranked_unknown"]}
    assert oov | ranked == unknown and not oov & ranked
    assert s["validity"]["warnings"] == []
    # without the names list, 민지 is just an unknown word
    plain = _json(capsys, args)
    assert plain["proper"] == [] and "민지" in {u["lemma"] for u in plain["unknown"]}
    assert plain["token_coverage"] < s["token_coverage"]


def test_score_reports_lexicon_identity(capsys, lexicon_path, learner_args):
    """Item 8: --json names the lexicon; fallback mode carries a warning."""
    s = _json(capsys, ["score", SAMPLE, "--lexicon", str(lexicon_path), *learner_args])
    lex = s["lexicon"]
    assert lex["rows"] > 5000 and len(lex["fingerprint"]) == 64
    assert set(lex["sources"]) == {"topik", "kimchi"}
    assert lex["full_list"] is False and "unreliable" in lex["warning"]
    main(["score", SAMPLE, "--lexicon", str(lexicon_path), *learner_args])
    out = capsys.readouterr()
    assert "fingerprint" in out.out and "WARNING" in out.out and "unreliable" in out.err


@pytest.mark.parametrize(
    "text, coverage",
    [("", None), ("123 ... !!", None), ("Hello world", 0.0), ("學校", 0.0)],
)
def test_score_without_readable_content(
    capsys, monkeypatch, lexicon_path, learner_args, text, coverage
):
    """Items 1 and 3: no content -> null coverage; English or hanja is unknown content."""
    monkeypatch.setattr("sys.stdin", io.StringIO(text))
    s = _json(capsys, ["score", "-", "--lexicon", str(lexicon_path), *learner_args])
    assert s["token_coverage"] == coverage
    main(
        ["score", "-", "--lexicon", str(lexicon_path), *learner_args]
    )  # human report copes with None
    assert "coverage" in capsys.readouterr().out


def test_names_command_proposes_the_sample_names(capsys, lexicon_path):
    main(["names", SAMPLE, "--lexicon", str(lexicon_path)])
    out = capsys.readouterr().out
    from leveler.text.names import parse

    # 계획서 is outside the small committed lexicon, so it is proposed too
    assert {"민지"} <= parse(out.splitlines()) <= {"민지", "계획서"}


def test_propose_joins_what_kiwi_splits(analyser, lexicon):
    """Item 4: the helper proposes invented words even when Kiwi splits them."""
    from leveler.text.names import propose

    text = "그는 숨돌을 들었다. 숨돌은 빛났다. 민지는 웃었다. 민지야! 학교에 갔다. 학교."
    terms = {t for t, _, _ in propose(text, analyser, lexicon)}
    assert terms == {"숨돌", "민지"}


def test_default_lexicon_is_rebuilt_when_sources_change(tmp_path, capsys):
    """Item 8: the fingerprint of the source files is stored and checked."""
    from leveler.cli import load_lexicon

    (tmp_path / "sources").mkdir()
    topik = tmp_path / "sources/topik_words.csv"
    topik.write_text("Index|순위|단어|품사|풀이|등급\n1|2|하다01|동||A\n", encoding="utf-8")
    (tmp_path / "sources/kimchi_from_master.csv").write_text("Rank|Word\n1|있다\n")
    path = tmp_path / "lexicon.csv"
    lex = load_lexicon(path, data_dir=tmp_path)
    assert "missing" in capsys.readouterr().err and len(lex) == 2
    assert lex.meta["full_list"] is False
    load_lexicon(path, data_dir=tmp_path)
    assert "stale" not in capsys.readouterr().err  # unchanged sources: no rebuild
    topik.write_text(topik.read_text(encoding="utf-8") + "2|5|먹다|동||A\n", encoding="utf-8")
    lex = load_lexicon(path, data_dir=tmp_path)
    assert "stale" in capsys.readouterr().err and len(lex) == 3
    path.write_text(path.read_text(encoding="utf-8").split("\n", 1)[1], encoding="utf-8")
    assert len(load_lexicon(path, data_dir=tmp_path).meta["sources"]) == 2  # no record: rebuilt


def test_explain(capsys, tmp_path, lexicon_path, joint_learner_args):
    names = tmp_path / "names.txt"
    names.write_text("철수  # the boy\n", encoding="utf-8")
    sentence = "철수는 공부하기 싫어서 컴퓨터 게임을 해 버렸다."
    args = ["explain", sentence, "--lexicon", str(lexicon_path), *joint_learner_args]
    rows = _json(capsys, args + ["--names", str(names)])
    study = next(r for r in rows if r["unit"] == "공부하다")
    assert study["category"] == "content" and study["known"] == "known"
    assert study["morphemes"] == "공부/NNG + 하/XSV"
    assert next(r for r in rows if r["unit"] == "버리다")["known"] == "assumed"
    assert next(r for r in rows if r["unit"] == "철수")["known"] == "excluded (name)"
    rows = _json(capsys, args)  # not on a names list: an unknown word like any other
    assert next(r for r in rows if r["unit"] == "철수")["known"] == "UNKNOWN"
    main(
        [
            "explain",
            "그 소식을 듣자마자 눈물이 쏟아질 수밖에 없었다.",
            "--lexicon",
            str(lexicon_path),
            *joint_learner_args,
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


def test_learner_model_is_cached_and_refitted_when_the_log_changes(
    capsys, lexicon, lexicon_path, learner_args, tmp_path
):
    from leveler.learner.current import current_model
    from leveler.learner.observations import FollowUp, Observation, append_records

    log, facts, cache = (Path(learner_args[i]) for i in (1, 3, 5))
    cache = tmp_path / "cache"
    first = current_model(lexicon, log, facts, cache)
    assert "fitting" in capsys.readouterr().err and len(list(cache.glob("*.pickle"))) == 1
    again = current_model(lexicon, log, facts, cache)
    assert "fitting" not in capsys.readouterr().err
    assert again.word_recall("먹다") == first.word_recall("먹다")
    extra = Observation(
        "extra", "2026-01-02T00:00:00+00:00", "synthetic", "vocabulary_answer",
        "밥", None, True, "know", None, "general", None, FollowUp.none(), None,
    )  # fmt: skip
    append_records(log, [extra])
    current_model(lexicon, log, facts, cache)
    assert "fitting" in capsys.readouterr().err and len(list(cache.glob("*.pickle"))) == 1


def test_learner_check_writes_the_report(capsys, tmp_path, lexicon_path, learner_args):
    report = tmp_path / "check.md"
    main(
        ["learner", "check", "--lexicon", str(lexicon_path), *learner_args]
        + ["--report", str(report), "--bootstrap", "3", "--jobs", "1"]
    )
    text = report.read_text(encoding="utf-8")
    assert "Held-out words" in text and "Calibration" in text and "learning" in text
