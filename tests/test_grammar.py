"""Grammar pattern matcher: the mini-language, overlap resolution, every
shipped pattern's example sentences, Kimchi ranks from stand-in files, CLI."""

import json

import pytest

from conftest import DATA
from leveler.cli import main
from leveler.text import grammar
from leveler.text.analyser import Morph
from leveler.text.grammar import report
from leveler.text.grammar.kimchi import KimchiRanks
from leveler.text.grammar.matcher import GrammarMatcher, match_text, split_sentences
from leveler.text.grammar.patterns import (
    CONSUME,
    FORBID,
    REQUIRE,
    PatternError,
    load_patterns,
    normalise_form,
    parse_element,
    parse_patterns,
)

SAMPLE = str(DATA / "sample_passage.txt")
PATTERNS = load_patterns()
BY_ID = {p.id: p for p in PATTERNS}


@pytest.fixture(scope="module")
def matcher() -> GrammarMatcher:
    return grammar.default_matcher()


def morphs(spec: str) -> list[Morph]:
    """'가/VV ㄹ/ETM 수/NNB' -> Morphs, one character-ish span each, space-separated."""
    out, pos = [], 0
    for item in spec.split():
        form, tag = item.rsplit("/", 1)
        out.append(Morph(form, tag, pos, pos + len(form)))
        pos += len(form) + 1
    return out


def ids(matches) -> list[str]:
    return [m.pattern.id for m in matches]


def toy(*defs: tuple[str, str | list[str]], **extra) -> GrammarMatcher:
    data = {
        "pattern": [
            {"id": pid, "form": pid, "meaning": "", "level": 1, "match": match}
            for pid, match in defs
        ],
        **extra,
    }
    return GrammarMatcher(parse_patterns(data))


# --- the mini-language ---------------------------------------------------------


def test_parse_element_forms_tags_and_flags():
    e = parse_element("을|ㄹ/ETM")
    assert e.forms == {"을", "ㄹ"} and e.tags == ("ETM",) and e.mode == CONSUME
    assert e.accepts("ㄹ", "ETM") and not e.accepts("ㄹ", "JKO") and not e.accepts("는", "ETM")
    assert parse_element("*/J?").optional and parse_element("*/J?").forms is None
    assert parse_element("!겠/EP").mode == FORBID and parse_element("&*/NNG").mode == REQUIRE
    assert parse_element("+받/V").attached
    assert parse_element("수").tags is None  # tag omitted: any tag


def test_tag_prefix_ignores_irregular_marker_unless_asked():
    assert parse_element("듣/VV").accepts("듣", "VV-I")
    assert parse_element("*/V").accepts("예쁘", "VA") and not parse_element("*/V").accepts(
        "책", "NNG"
    )
    assert parse_element("듣/VV-I").accepts("듣", "VV-I")
    assert not parse_element("먹/VV-I").accepts("먹", "VV")


def test_polite_ending_shorthand_and_jongseong_normalisation():
    assert parse_element("네(요)/EF").forms == {"네", "네요"}
    assert normalise_form("ᆯ") == "ㄹ" and normalise_form("ᆫ다") == "ㄴ다"
    # the pattern side may be written with either kind of jamo
    assert parse_element("ᆯ/ETM").forms == {"ㄹ"}


@pytest.mark.parametrize(
    "bad",
    ["/ETM", "수/", "*", "a||b/X", "!*/J?", "*/J? 수/NNB", "!겠/EP", "&+수/NNB", "{NOPE} 수/NNB"],
)
def test_bad_sequences_are_rejected(bad):
    with pytest.raises(PatternError):
        toy(("x", bad))


def test_pattern_file_errors():
    base = {"id": "a", "form": "a", "meaning": "", "level": 1, "match": "수/NNB"}
    for broken in ({**base, "level": 7}, {**base, "surprise": 1}, {"id": "a"}):
        with pytest.raises(PatternError):
            parse_patterns({"pattern": [broken]})
    with pytest.raises(PatternError, match="duplicate"):
        parse_patterns({"pattern": [base, base]})


def test_macros_expand():
    m = toy(("can", "{L} 수/NNB 있/V"), macros={"L": "ㄹ|을/ETM"})
    assert ids(m.match(morphs("먹/VV 을/ETM 수/NNB 있/VA 다/EF"))) == ["can"]


# --- matching and overlap resolution (no Kiwi) ---------------------------------

TOY = [
    ("etm", "ㄹ|을/ETM"),
    ("only", "밖에/J"),
    ("past", "었/EP"),
    ("can", "ㄹ|을/ETM 수/NNB 가|는|도/J? 있/V"),
    ("cannot", "ㄹ|을/ETM 수/NNB 가|는|도|밖에/J? 없/V"),
    ("no-choice", "ㄹ|을/ETM 수/NNB 밖에/J 없/V"),
]


def test_longest_and_most_specific_match_wins():
    m = toy(*TOY)
    got = m.match(morphs("쏟아지/VV ᆯ/ETM 수/NNB 밖에/JX 없/VA 었/EP 다/EF"))
    # "cannot" also covers the same four morphemes through its gap; the pattern
    # with more fixed forms wins, and the parts are not reported separately.
    assert ids(got) == ["no-choice", "past"]
    assert got[0].indices == (1, 2, 3, 4)
    cands = {p.id for p, _, _ in m.candidates(morphs("쏟아지/VV ᆯ/ETM 수/NNB 밖에/JX 없/VA"))}
    assert cands == {"etm", "only", "cannot", "no-choice"}


def test_bounded_gap_takes_one_particle_only():
    m = toy(*TOY)
    assert ids(m.match(morphs("가/VV ᆯ/ETM 수/NNB 없/VA 다/EF"))) == ["cannot"]
    got = m.match(morphs("가/VV ᆯ/ETM 수/NNB 가/JKS 없/VA 다/EF"))
    assert ids(got) == ["cannot"] and got[0].indices == (1, 2, 3, 4)
    # two particles, or a non-particle, in the gap: no long match, parts stand alone
    assert ids(m.match(morphs("가/VV ᆯ/ETM 수/NNB 가/JKS 도/JX 없/VA"))) == ["etm"]
    assert ids(m.match(morphs("가/VV ᆯ/ETM 수/NNB 정말/MAG 없/VA"))) == ["etm"]


def test_single_morpheme_patterns_reported_outside_longer_ones():
    m = toy(*TOY)
    got = m.match(morphs("먹/VV 을/ETM 것/NNB 밖에/JX 없/VA"))
    assert ids(got) == ["etm", "only"]


def test_matches_do_not_overlap_and_come_in_text_order():
    m = toy(("ab", "a b"), ("bc", "b c"), ("c", "c"), ("d", "d"))
    got = m.match(morphs("a/X b/X c/X d/X b/X c/X"))
    assert ids(got) == ["ab", "c", "d", "bc"]
    used = [i for g in got for i in g.indices]
    assert len(used) == len(set(used))


def test_priority_breaks_ties():
    assert ids(toy(("one", "a b"), ("two", "a b")).match(morphs("a/X b/X"))) == ["one"]
    data = {
        "pattern": [
            {"id": "one", "form": "", "meaning": "", "level": 1, "match": "a b"},
            {"id": "two", "form": "", "meaning": "", "level": 1, "match": "a b", "priority": 1},
        ]
    }
    assert ids(GrammarMatcher(parse_patterns(data)).match(morphs("a/X b/X"))) == ["two"]


def test_context_elements_are_not_consumed():
    m = toy(("after-noun", "&*/NNG 뿐/NNB"), ("not-final", "나/EC !*/SF"), ("final", "나/EC &*/SF"))
    got = m.match(morphs("너/NNG 뿐/NNB"))
    assert ids(got) == ["after-noun"] and got[0].indices == (1,)
    assert ids(m.match(morphs("뿐/NNB"))) == []  # nothing before it
    assert ids(m.match(morphs("작/VA 나/EC 크/VA"))) == ["not-final"]
    assert ids(m.match(morphs("되/VV 나/EC ?/SF"))) == ["final"]
    assert ids(m.match(morphs("되/VV 나/EC"))) == ["not-final"]  # end of input: nothing follows


def test_attached_element_needs_no_space():
    m = toy(("recv", "&*/NNG +받/VV"))
    joined = [Morph("칭찬", "NNG", 0, 2), Morph("받", "VV", 2, 3)]
    spaced = [Morph("선물", "NNG", 0, 2), Morph("받", "VV", 3, 4)]
    assert ids(m.match(joined)) == ["recv"] and ids(m.match(spaced)) == []


def test_alternative_sequences():
    m = toy(("neg", ["지/EC 못하/VX", "지/EC 못/MAG 하/XSV"]))
    assert ids(m.match(morphs("가/VV 지/EC 못하/VX ᆫ다/EF"))) == ["neg"]
    assert ids(m.match(morphs("가/VV 지/EC 못/MAG 하/XSV 었/EP"))) == ["neg"]


# --- the shipped patterns ------------------------------------------------------


def test_pattern_file_is_sane():
    assert len(PATTERNS) >= 150
    assert all(1 <= p.level <= 6 and p.form and p.meaning for p in PATTERNS)
    assert {p.kind for p in PATTERNS} == {
        "particle", "ending", "auxiliary", "suffix", "expression",
    }  # fmt: skip
    multi = [p for p in PATTERNS if any(sum(e.mode == CONSUME for e in s) > 1 for s in p.sequences)]
    assert len(multi) >= 100
    without = [p.id for p in PATTERNS if not p.examples]
    assert not without, f"patterns without a positive example: {without}"


def test_no_kimchi_data_in_the_shipped_pattern_file():
    """The Kimchi list is private: its keys must not be committed with the patterns."""
    assert [p.id for p in PATTERNS if p.kimchi] == []


@pytest.mark.parametrize(
    "pid,sentence",
    [(p.id, s) for p in PATTERNS for s in p.examples],
)
def test_positive_examples(pid, sentence, analyser, matcher):
    found = ids(matcher.match(analyser.morphs(sentence)))
    assert pid in found, f"{sentence} -> {found}"


@pytest.mark.parametrize(
    "pid,sentence",
    [(p.id, s) for p in PATTERNS for s in p.counter_examples],
)
def test_negative_examples(pid, sentence, analyser, matcher):
    found = ids(matcher.match(analyser.morphs(sentence)))
    assert pid not in found, f"{sentence} -> {found}"


FOUR = [
    (
        "그 소식을 듣자마자 눈물이 쏟아질 수밖에 없었다.",
        ["p.을-를", "e.자마자", "p.이-가", "x.ㄹ-수밖에-없다", "e.았-었", "e.다.ef"],
    ),
    (
        "할머니께서 끓여 주신 된장찌개가 먹고 싶어졌다.",
        [
            "p.께서",
            "a.아-주다",
            "e.시",
            "e.ㄴ.etm",
            "p.이-가",
            "a.고-싶다",
            "a.아-지다",
            "e.았-었",
            "e.다.ef",
        ],
    ),  # fmt: skip
    (
        "철수는 공부하기 싫어서 컴퓨터 게임을 해 버렸다.",
        [
            "p.은-는",
            "s.하다",
            "x.기-싫다",
            "e.아서-어서",
            "p.을-를",
            "a.아-버리다",
            "e.았-었",
            "e.다.ef",
        ],
    ),  # fmt: skip
    (
        "비가 오는 바람에 소풍을 못 갔을 뿐만 아니라 감기까지 걸렸다.",
        [
            "p.이-가",
            "x.는-바람에",
            "p.을-를",
            "x.못",
            "e.았-었",
            "x.ㄹ-뿐만-아니라",
            "p.까지",
            "e.았-었",
            "e.다.ef",
        ],
    ),  # fmt: skip
]


@pytest.mark.parametrize("sentence,expected", FOUR)
def test_reference_sentences(sentence, expected, analyser, matcher):
    assert ids(matcher.match(analyser.morphs(sentence))) == expected


def test_spans_and_surface(analyser, matcher):
    text = "그 소식을 듣자마자 눈물이 쏟아질 수밖에 없었다."
    by_id = {m.pattern.id: m for m in matcher.match(analyser.morphs(text))}
    long = by_id["x.ㄹ-수밖에-없다"]
    assert long.surface(text) == "질 수밖에 없"
    assert [normalise_form(m.form) for m in long.morphs] == ["ㄹ", "수", "밖에", "없"]
    assert long.morph_str == "ㄹ/ETM + 수/NNB + 밖에/JX + 없/VA"
    assert by_id["e.자마자"].surface(text) == "자마자"
    assert long.pattern.level == 4 and BY_ID["x.ㄹ-수-없다"].level < long.pattern.level


def test_long_pattern_hides_its_parts(analyser, matcher):
    found = ids(matcher.match(analyser.morphs("눈물이 쏟아질 수밖에 없었다.")))
    assert not {"x.ㄹ-수-없다", "x.ㄹ-수-있다", "p.밖에", "e.ㄹ.etm"} & set(found)
    # ... while each of them is found where it stands alone
    assert "x.ㄹ-수-없다" in ids(matcher.match(analyser.morphs("지금은 갈 수가 없다.")))
    assert "p.밖에" in ids(matcher.match(analyser.morphs("돈이 천 원밖에 없어요.")))
    assert "e.ㄹ.etm" in ids(matcher.match(analyser.morphs("내일 먹을 음식을 샀다.")))


def test_find_patterns_works_on_scorer_units(analyser):
    """What the scorer would call: flatten its units' morphemes."""
    units = analyser.analyse("숙제를 다 해 버렸다.")
    found = grammar.find_patterns([m for u in units for m in u.morphs])
    assert "a.아-버리다" in ids(found)
    assert ids(grammar.above_level(found, 2)) == ["a.아-버리다"]


# --- sentences, inventory, explain ---------------------------------------------


def test_split_sentences_keeps_closing_quote_and_breaks_at_newlines(analyser):
    text = '"밥은 먹었어?" 엄마가 물었다.\n제목 없는 줄\n다음 문장이다.'
    sents = split_sentences(analyser.morphs(text), text)
    spans = [text[s[0].start : max(m.end for m in s)] for s in sents]
    assert spans == ['"밥은 먹었어?"', "엄마가 물었다.", "제목 없는 줄", "다음 문장이다."]


def test_patterns_do_not_cross_sentences(analyser, matcher):
    # 갈 수 / 없다 on two lines must not become -(으)ㄹ 수 없다
    sents = match_text("갈 수\n없다", analyser, matcher)
    assert len(sents) == 2
    assert "x.ㄹ-수-없다" not in [i for s in sents for i in ids(s.matches)]


def test_inventory_counts_and_examples(analyser, matcher):
    text = "밥을 먹고 싶어요. 집에 가고 싶다. 숙제를 다 해 버렸다."
    inv = report.inventory(match_text(text, analyser, matcher))
    rows = {r["id"]: r for r in inv["patterns"]}
    assert inv["sentences"] == 3 and rows["a.고-싶다"]["count"] == 2
    assert rows["a.고-싶다"]["example"] == "밥을 먹[고 싶]어요."
    assert rows["a.아-버리다"]["level"] == 3 and rows["a.아-버리다"]["kimchi_rank"] is None
    assert inv["matches"] == sum(r["count"] for r in inv["patterns"])
    assert sum(v["matches"] for v in inv["by_level"].values()) == inv["matches"]
    assert inv["by_level"][3]["patterns"] == 1
    assert [r["count"] for r in inv["patterns"]] == sorted(
        (r["count"] for r in inv["patterns"]), reverse=True
    )
    assert inv["unmatched_grammar_morphemes"] == 0 and not inv["kimchi_ranks"]


def test_inventory_lists_grammar_morphemes_without_a_pattern(analyser):
    only_particles = GrammarMatcher([BY_ID["p.을-를"]])
    inv = report.inventory(match_text("밥을 먹고 싶어요.", analyser, only_particles))
    assert {u["morph"] for u in inv["unmatched"]} == {"고/EC", "싶/VX", "어요/EF"}
    assert inv["grammar_morphemes"] == 4


# --- Kimchi ranks (stand-in files; the real list is private) --------------------


@pytest.fixture
def fake_kimchi(tmp_path):
    ranks = tmp_path / "ranks.csv"
    ranks.write_text("Rank|Item\n1|item_a\n2|item_b\n3|item_c\n", encoding="utf-8")
    links = tmp_path / "links.csv"
    links.write_text(
        "Pattern|Item\na.고-싶다|item_b\na.아-버리다|item_a\np.도|item_zzz\nx.gone|item_c\n",
        encoding="utf-8",
    )
    return ranks, links


def test_kimchi_ranks_and_coverage(fake_kimchi):
    ranks, links = fake_kimchi
    k = KimchiRanks.load(ranks, [links])
    assert k and k.rank(BY_ID["a.고-싶다"]) == 2 and k.rank(BY_ID["a.아-버리다"]) == 1
    assert k.rank(BY_ID["p.을-를"]) is None
    cov = k.coverage(PATTERNS)
    assert [m["item"] for m in cov["mapped"]] == ["item_a", "item_b"]
    assert cov["unmapped"] == [{"item": "item_c", "rank": 3}]
    assert cov["unknown_items"] == ["item_zzz"] and cov["unknown_patterns"] == ["x.gone"]
    assert cov["patterns_without_item"] == len(PATTERNS) - 3


def test_kimchi_files_are_optional(tmp_path):
    k = KimchiRanks.load(tmp_path / "nope.csv", [tmp_path / "nope-links.csv"])
    assert not k and k.rank(BY_ID["a.고-싶다"]) is None


def test_inline_kimchi_key_wins_over_links(fake_kimchi):
    ranks, links = fake_kimchi
    data = {
        "pattern": [
            {"id": "a.고-싶다", "form": "", "meaning": "", "level": 1, "match": "고/EC 싶/VX",
             "kimchi": "item_c"}
        ]
    }  # fmt: skip
    assert KimchiRanks.load(ranks, [links]).rank(parse_patterns(data)[0]) == 3


# --- CLI ---------------------------------------------------------------------


def _cli(capsys, argv, tmp_path, kimchi=None):
    ranks, links = kimchi or (tmp_path / "none.csv", tmp_path / "none-links.csv")
    main(["grammar", *argv, "--kimchi", str(ranks), "--kimchi-links", str(links)])
    return capsys.readouterr().out


def test_cli_inventory_json(capsys, tmp_path):
    inv = json.loads(_cli(capsys, [SAMPLE, "--json"], tmp_path))
    rows = {r["id"]: r for r in inv["patterns"]}
    assert inv["sentences"] > 20 and inv["distinct_patterns"] > 40
    assert rows["e.았-었"]["count"] > 20 and rows["x.기로-하다"]["count"] == 1
    assert "만들[기로 했]다" in rows["x.기로-하다"]["example"]
    assert inv["unmatched_grammar_morphemes"] < 0.05 * inv["grammar_morphemes"]
    assert all(r["kimchi_rank"] is None for r in inv["patterns"])


def test_cli_inventory_text_with_ranks(capsys, tmp_path, fake_kimchi):
    out = _cli(capsys, [SAMPLE, "--level", "3"], tmp_path, fake_kimchi)
    assert "kimchi" in out and "-아/어지다" in out
    assert "을/를" not in out.split("first example", 1)[1]  # level 1 filtered out
    plain = _cli(capsys, [SAMPLE, "--top", "5"], tmp_path)
    assert "kimchi" not in plain and "more (use --top 0)" in plain


def test_cli_explain(capsys, tmp_path):
    rows = json.loads(_cli(capsys, ["explain", FOUR[0][0] + " " + FOUR[2][0], "--json"], tmp_path))
    assert [r["sentence"] for r in rows] == [FOUR[0][0], FOUR[2][0]]
    assert [m["id"] for m in rows[0]["matches"]] == FOUR[0][1]
    hit = next(m for m in rows[1]["matches"] if m["id"] == "a.아-버리다")
    text = FOUR[0][0] + " " + FOUR[2][0]
    assert text[hit["span"][0] : hit["span"][1]] == hit["surface"] == "해 버렸"
    assert hit["morphs"] == "어/EC + 버리/VX" and hit["level"] == 3
    out = _cli(capsys, ["explain", FOUR[3][0]], tmp_path)
    assert "-는 바람에" in out and "-(으)ㄹ 뿐(만) 아니라" in out and "을 뿐만 아니라" in out


def test_cli_coverage(capsys, tmp_path, fake_kimchi):
    cov = json.loads(_cli(capsys, ["coverage", "--json"], tmp_path, fake_kimchi))
    assert cov["patterns"] == len(PATTERNS) and cov["unmapped"] == [{"item": "item_c", "rank": 3}]
    with pytest.raises(SystemExit, match="no Kimchi grammar list"):
        _cli(capsys, ["coverage"], tmp_path)
    with pytest.raises(SystemExit):
        _cli(capsys, ["explain"], tmp_path)
