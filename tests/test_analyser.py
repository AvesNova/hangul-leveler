"""Unit derivation and categorisation.

The first half tests the grouping rules on hand-built morphemes (no Kiwi).
The second half pins what the full pipeline does on real sentences, so a
Kiwi upgrade that changes tagging shows up here.
"""

from leveler.analyser import Morph, units_from_morphs


def _morphs(*pairs, spaces=()):
    """Build adjacent morphemes; an index in `spaces` starts a new word."""
    out, pos = [], 0
    for i, (form, tag) in enumerate(pairs):
        if i in spaces:
            pos += 1
        out.append(Morph(form, tag, pos, pos + len(form)))
        pos += len(form)
    return out


def _summary(units):
    return [(u.lemma, u.pos, u.category) for u in units]


# --- grouping rules -------------------------------------------------------------


def test_predicate_gets_da():
    units = units_from_morphs(_morphs(("먹", "VV"), ("었", "EP"), ("다", "EF")))
    assert _summary(units) == [
        ("먹다", "PRED", "content"),
        ("었", "EP", "grammar"),
        ("다", "EF", "grammar"),
    ]


def test_irregular_marker_is_ignored():
    (u, _) = units_from_morphs(_morphs(("듣", "VV-I"), ("자마자", "EC")))
    assert (u.lemma, u.pos, u.category) == ("듣다", "PRED", "content")


def test_noun_plus_hada_has_joined_then_root_candidate():
    (u, _) = units_from_morphs(_morphs(("공부", "NNG"), ("하", "XSV"), ("기", "ETN")))
    assert u.candidates == (("공부하다", "PRED"), ("공부", "NOUN"))
    assert u.category == "content"
    assert [m.form for m in u.morphs] == ["공부", "하"]


def test_root_plus_xsa():
    (u, _) = units_from_morphs(_morphs(("깨끗", "XR"), ("하", "XSA"), ("ᆫ", "ETM")))
    assert u.candidates == (("깨끗하다", "PRED"), ("깨끗", "NOUN"))


def test_adverb_plus_xsv():
    (u,) = units_from_morphs(_morphs(("잘", "MAG"), ("하", "XSV")))
    assert u.candidates == (("잘하다", "PRED"), ("잘", "ADV"))


def test_suffix_chain_and_prefix():
    (u,) = units_from_morphs(_morphs(("합리", "NNG"), ("화", "XSN"), ("하", "XSV")))
    assert [c[0] for c in u.candidates] == ["합리화하다", "합리화", "합리"]
    (u,) = units_from_morphs(_morphs(("맨", "XPN"), ("손", "NNG")))
    assert u.candidates == (("맨손", "NOUN"), ("손", "NOUN"))


def test_plural_suffix_falls_back_to_noun():
    (u,) = units_from_morphs(_morphs(("사람", "NNG"), ("들", "XSN")))
    assert u.candidates == (("사람들", "NOUN"), ("사람", "NOUN"))


def test_no_join_across_a_space():
    units = units_from_morphs(_morphs(("공부", "NNG"), ("하", "XSV"), spaces=(1,)))
    assert [u.candidates for u in units] == [(("공부", "NOUN"),), ()]
    assert units[1].category == "grammar"


def test_categories_of_single_morphemes():
    units = units_from_morphs(
        _morphs(
            ("철수", "NNP"),
            ("수", "NNB"),
            ("주", "VX"),
            ("이", "VCP"),
            ("3", "SN"),
            ("ABC", "SL"),
            ("!", "SF"),
            ("그", "MM"),
            ("아", "IC"),
        )
    )
    assert [u.category for u in units] == [
        "proper",
        "grammar",
        "grammar",
        "grammar",
        "other",
        "other",
        "other",
        "content",
        "content",
    ]
    assert units[2].lemma == "주다" and units[3].lemma == "이다"


def test_word_index():
    units = units_from_morphs(
        _morphs(("그", "NP"), ("는", "JX"), ("먹", "VV"), ("다", "EF"), spaces=(2,)),
        word_starts=[0, 3],
    )
    assert [u.word for u in units] == [0, 0, 1, 1]


# --- the four reference sentences through Kiwi ---------------------------------


def _by_cat(units, cat):
    return [u.lemma for u in units if u.category == cat]


def test_sentence_1(analyser):
    units = analyser.analyse("그는 아침 일찍 일어나서 서울역으로 걸어갔다.")
    assert _by_cat(units, "content") == ["그", "아침", "일찍", "일어나다", "걸어가다"]
    assert _by_cat(units, "proper") == ["서울역"]
    assert _by_cat(units, "grammar") == ["는", "어서", "으로", "었", "다"]
    assert _by_cat(units, "other") == ["."]


def test_sentence_2_auxiliaries_are_grammar(analyser):
    units = analyser.analyse("할머니께서 끓여 주신 된장찌개가 먹고 싶어졌다.")
    assert _by_cat(units, "content") == ["할머니", "끓이다", "된장찌개", "먹다"]
    aux = [u.lemma for u in units if u.morphs[0].tag == "VX"]
    assert aux == ["주다", "싶다", "지다"]
    assert all(u.category == "grammar" for u in units if u.morphs[0].tag == "VX")


def test_sentence_3_hada_derivation(analyser):
    units = analyser.analyse("철수는 공부하기 싫어서 컴퓨터 게임을 해 버렸다.")
    assert _by_cat(units, "content") == ["공부하다", "싫다", "컴퓨터", "게임", "하다"]
    assert _by_cat(units, "proper") == ["철수"]
    assert "버리다" in _by_cat(units, "grammar")
    (study,) = [u for u in units if u.lemma == "공부하다"]
    assert study.candidates == (("공부하다", "PRED"), ("공부", "NOUN"))


def test_sentence_4_bound_noun_and_determiner(analyser):
    units = analyser.analyse("그 소식을 듣자마자 눈물이 쏟아질 수밖에 없었다.")
    assert _by_cat(units, "content") == ["그", "소식", "듣다", "눈물", "쏟아지다", "없다"]
    assert units[0].pos == "DET"
    assert "수" in _by_cat(units, "grammar")


def test_main_verb_juda_is_content(analyser):
    units = analyser.analyse("친구에게 책을 주었다.")
    (give,) = [u for u in units if u.lemma == "주다"]
    assert give.category == "content"
