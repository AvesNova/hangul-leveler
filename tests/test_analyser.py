"""Unit derivation and categorisation.

The first half tests the grouping rules on hand-built morphemes (no Kiwi).
The second half pins what the full pipeline does on real sentences, so a
Kiwi upgrade that changes tagging shows up here.
"""

from leveler.text.analyser import Morph, units_from_morphs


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
    assert u.lemmas == (("공부하다", "PRED"), ("공부", "NOUN"))
    assert u.category == "content"
    assert [m.form for m in u.morphs] == ["공부", "하"]


def test_root_plus_xsa():
    (u, _) = units_from_morphs(_morphs(("깨끗", "XR"), ("하", "XSA"), ("ᆫ", "ETM")))
    assert u.lemmas == (("깨끗하다", "PRED"), ("깨끗", "NOUN"))


def test_adverb_plus_xsv():
    (u,) = units_from_morphs(_morphs(("잘", "MAG"), ("하", "XSV")))
    assert u.lemmas == (("잘하다", "PRED"), ("잘", "ADV"))


def test_suffix_chain_and_prefix():
    (u,) = units_from_morphs(_morphs(("합리", "NNG"), ("화", "XSN"), ("하", "XSV")))
    assert [c[0] for c in u.candidates] == ["합리화하다", "합리화", "합리"]
    assert [c.partial for c in u.candidates] == [False, False, True]  # 화 is not transparent
    (u,) = units_from_morphs(_morphs(("맨", "XPN"), ("손", "NNG")))
    assert u.lemmas == (("맨손", "NOUN"), ("손", "NOUN"))
    assert [c.partial for c in u.candidates] == [False, True]  # prefix dropped


def test_plural_suffix_falls_back_to_noun():
    (u,) = units_from_morphs(_morphs(("사람", "NNG"), ("들", "XSN")))
    assert u.lemmas == (("사람들", "NOUN"), ("사람", "NOUN"))
    assert [(c.group, c.partial) for c in u.candidates] == [(0, False), (0, False)]


def test_prefix_and_other_suffix_dropped_are_partial():
    """Item 7: 불확정성 must not fall back to 확정 as a full match."""
    (u,) = units_from_morphs(_morphs(("불", "XPN"), ("확정", "NNG"), ("성", "XSN")))
    assert u.candidates[0].lemma == "불확정성" and not u.candidates[0].partial
    assert all(c.partial for c in u.candidates[1:])
    assert ("확정", "NOUN") in u.lemmas


def test_no_join_across_a_space():
    units = units_from_morphs(_morphs(("공부", "NNG"), ("하", "XSV"), spaces=(1,)))
    assert [u.lemmas for u in units] == [(("공부", "NOUN"),), ()]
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
        "content",  # an NNP not on the names list is content
        "grammar",
        "grammar",
        "grammar",
        "other",
        "content",  # foreign script counts (as unknown)
        "other",
        "content",
        "content",
    ]
    assert units[2].lemma == "주다" and units[3].lemma == "이다"
    assert units[5].candidates == ()  # foreign script is never looked up


def test_names_list_decides_proper():
    m = _morphs(("철수", "NNP"), ("는", "JX"), ("구글", "NNP"), ("하", "XSV"), spaces=(2,))
    units = units_from_morphs(m, names={"철수", "구글"})
    assert [u.category for u in units] == ["proper", "grammar", "content"]
    assert units[2].lemmas[0] == ("구글하다", "PRED")  # NNP + 하다 is never excluded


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
    units = analyser.analyse("그는 아침 일찍 일어나서 서울역으로 걸어갔다.", names={"서울역"})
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
    units = analyser.analyse("철수는 공부하기 싫어서 컴퓨터 게임을 해 버렸다.", names={"철수"})
    assert _by_cat(units, "content") == ["공부하다", "싫다", "컴퓨터", "게임", "하다"]
    assert _by_cat(units, "proper") == ["철수"]
    assert "버리다" in _by_cat(units, "grammar")
    (study,) = [u for u in units if u.lemma == "공부하다"]
    assert study.lemmas == (("공부하다", "PRED"), ("공부", "NOUN"))


def test_sentence_4_bound_noun_and_determiner(analyser):
    units = analyser.analyse("그 소식을 듣자마자 눈물이 쏟아질 수밖에 없었다.")
    assert _by_cat(units, "content") == ["그", "소식", "듣다", "눈물", "쏟아지다", "없다"]
    assert units[0].pos == "DET"
    assert "수" in _by_cat(units, "grammar")


def test_main_verb_juda_is_content(analyser):
    units = analyser.analyse("친구에게 책을 주었다.")
    (give,) = [u for u in units if u.lemma == "주다"]
    assert give.category == "content"


# --- hardening: input clean-up, names, compounds ----------------------------------


def test_nfd_and_zero_width_are_normalised(analyser):
    """Item 2: decomposed Hangul and zero-width characters analyse like clean text."""
    import unicodedata

    clean = [(u.lemma, u.category) for u in analyser.analyse("학교에 갔다")]
    nfd = unicodedata.normalize("NFD", "학교에 갔다")
    assert [(u.lemma, u.category) for u in analyser.analyse(nfd)] == clean
    assert [(u.lemma, u.category) for u in analyser.analyse("학​교에 갔‍다")] == clean
    assert analyser.words(nfd) == ["학교에", "갔다"]


def test_foreign_hanja_and_jamo(analyser):
    """Item 3: SL/SH are unknown content; jamo runs are excluded as their own kind."""
    units = analyser.analyse("나는 epistemology를 學校에서 공부한다 ㅋㅋ")
    by_lemma = {u.lemma: u for u in units}
    assert by_lemma["epistemology"].category == "content"
    assert by_lemma["學校"].category == "content"
    assert by_lemma["ㅋㅋ"].category == "other" and by_lemma["ㅋㅋ"].kind == "jamo"


def test_kiwi_proper_noun_guesses_are_content(analyser):
    """Item 4: without a names list, nothing Kiwi calls NNP is excluded."""
    units = analyser.analyse("나는 구글에서 뷁뛇을 검색했다. 웹툰을 봤다. 구글했다.")
    assert _by_cat(units, "proper") == []
    assert {"구글", "뷁뛇", "웹툰", "구글하다"} <= set(_by_cat(units, "content"))


def test_listed_names_are_matched_whole_before_kiwi(analyser):
    """Item 4: an invented word is one excluded unit at every occurrence."""
    text = "그는 숨돌을 들었다. 숨돌은 빛났다. 잔향술을 배웠다. 숨돌처럼 잔향술이었다."
    plain = analyser.analyse(text)
    assert "숨" in _by_cat(plain, "content")  # what Kiwi does on its own: 숨 + 돌
    units = analyser.analyse(text, names={"숨돌", "잔향술"})
    assert _by_cat(units, "proper") == ["숨돌", "숨돌", "잔향술", "숨돌", "잔향술"]
    assert not {"숨", "돌", "잔", "향", "술", "잔향"} & set(_by_cat(units, "content"))


def test_listed_name_inside_a_longer_word_is_not_the_name(analyser):
    units = analyser.analyse("철수는 철수세미를 샀다.", names={"철수"})
    assert _by_cat(units, "proper") == ["철수"]
    assert "철수" not in _by_cat(units, "content")


def test_invented_terms_match_after_a_digit_but_names_do_not(analyser):
    """50박싱 counts coins of an invented currency; 5송이 counts flowers, not the name 송이."""
    units = analyser.analyse(
        "50박싱만 냈다. 장미 5송이를 샀다. 송이가 웃었다.",
        names={"박싱", "송이"},
        after_digits={"박싱"},
    )
    assert _by_cat(units, "proper") == ["박싱", "송이"]
    assert "송이" in _by_cat(units, "content")


def test_listed_name_with_hada_is_content(analyser):
    units = analyser.analyse("구글에서 찾았다. 구글했다.", names={"구글"})
    assert _by_cat(units, "proper") == ["구글"]
    assert "구글하다" in _by_cat(units, "content")


def test_only_grammatical_bound_nouns_are_assumed_known(analyser):
    """Item 6: units and rare counters are content; 수, 것, 개 stay grammar."""
    units = analyser.analyse("쌀 두 킬로그램과 한 움큼의 소금, 세 발짝. 사과 두 개를 먹을 수 있다.")
    content, grammar = _by_cat(units, "content"), _by_cat(units, "grammar")
    assert {"킬로그램", "움큼", "발짝"} <= set(content)
    assert {"개", "수"} <= set(grammar)


def test_compound_join_uses_the_lexicon(analyser):
    """Item 5: Kiwi's 구조 + 조정 is joined when 구조조정 is a lexicon noun."""
    known = {"구조조정", "폴짝"}
    units = analyser.analyse(
        "정부는 구조조정을 발표했다. 구조조정한다.", known_noun=known.__contains__
    )
    content = _by_cat(units, "content")
    assert content.count("구조조정") == 1 and "구조조정하다" in content
    assert "구조" not in content and "조정" not in content
    # not joined when the joined form is unknown, or across a space
    units = analyser.analyse("학교애 갔다. 구조 조정", known_noun=known.__contains__)
    assert {"학교", "애", "구조", "조정"} <= set(_by_cat(units, "content"))


def test_placeholder_letters_are_names_with_their_titles(analyser):
    units = analyser.analyse("A양은 웃었다. X한테 말했다. ㄱ군이 왔다. ㅋ 하하")
    by_form = {u.morphs[0].form: u.category for u in units}
    assert by_form["A"] == by_form["X"] == by_form["ㄱ"] == "proper"
    assert by_form["양"] == by_form["군"] == "grammar"  # the title is part of the name
    assert by_form["ㅋ"] == "other"  # laughter, not a name
    english = {u.morphs[0].form: u.category for u in analyser.analyse("나는 Apple 을 샀다")}
    assert english["Apple"] == "content"  # only a single capital letter is a placeholder
    assert [u.category for u in analyser.analyse("양은 많다") if u.morphs[0].form == "양"] == [
        "content"
    ]


def test_tappable_kinds_of_a_sentence(analyser):
    units = analyser.analyse("A양은 그 X한테 얻어맞고 살아있는 척했다.")
    kinds = {u.morphs[0].form: u.tappable_kind for u in units}
    assert kinds["A"] == kinds["X"] == "name"
    assert kinds["양"] == "title"
    assert kinds["은"] == kinds["한테"] == kinds["고"] == kinds["었"] == "grammar"
    assert kinds["그"] == kinds["얻어맞"] == kinds["살"] == "content"
    assert kinds["있"] == "grammar"  # an auxiliary verb
    assert [u.tappable_kind for u in analyser.analyse("그랬다.") if u.category == "other"] == [None]


def test_titles_are_titles_only_right_after_a_name(analyser):
    def kind_of(text, form):
        return next(u.tappable_kind for u in analyser.analyse(text) if u.morphs[0].form == form)

    assert kind_of("철수 씨는 갔다.", "씨") == "title"
    assert kind_of("김 선생님께 갔다.", "선생") == "title"
    assert kind_of("민수님이 왔다.", "님") == "title"  # split off the name it follows
    assert kind_of("형은 갔다.", "형") == "content"  # "older brother" is a word
    assert kind_of("우리 선생님은 갔다.", "선생") == "content"
    assert kind_of("그 사람 씨는 갔다.", "씨") == "grammar"  # a bound noun, not after a name


def test_one_analyser_per_model_serves_every_reader(analyser, tmp_path):
    """A loaded Kiwi model is several hundred megabytes: the process keeps one of each."""
    from leveler.app.reader import Reader
    from leveler.app.settings import AppSettings
    from leveler.text.analyser import READER_MODEL, shared_analyser

    assert shared_analyser() is analyser
    readers = [Reader(AppSettings(private_repo=tmp_path)) for _ in range(2)]
    assert readers[0].analyser is readers[1].analyser is shared_analyser(READER_MODEL)
    assert readers[0].analyser is not analyser
