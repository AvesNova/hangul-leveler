"""Coverage arithmetic on hand-built units and a tiny lexicon."""

import pytest

from conftest import cutoff_model, first_appearance
from leveler.learner.features import WordFeatureSource
from leveler.learner.own_words import as_read, own_word
from leveler.text.analyser import Candidate, Morph, Unit, units_from_morphs
from leveler.text.lexicon.table import Entry, Lexicon
from leveler.text.lexicon.words import spelled
from leveler.text.scorer import score, scored_words, unit_reading_probability
from leveler.text.tags import KIND_NAME
from names_in_text import resolved_name
from occasion_simulation import RankModel


def _entry(lemma, pos, rank):
    return Entry(lemma, pos, rank, "test", {"test": rank}, {})


LEX = Lexicon(
    [
        _entry("먹다", "PRED", 50),
        _entry("밥", "NOUN", 300),
        _entry("고양이", "NOUN", 2000),
        _entry("사료", "NOUN", 9000),
        _entry("서울", "PROPER", None),
        _entry("확정", "NOUN", 900),
        _entry("사람", "NOUN", 40),
        _entry("사람들", "NOUN", 700),
        _entry("학생님", "NOUN", 30000),
        _entry("학생", "NOUN", 400),
    ]
)


def _unit(lemma, pos, category, tag="X"):
    m = Morph(lemma, tag, 0, len(lemma))
    cands = (Candidate(lemma, pos),) if category == "content" or pos == "PROPER" else ()
    return Unit((m,), category, cands, 0)


def _text(*spec):
    """The units of a text, its names read as the text's own words."""
    units = [LEX.resolve(_unit(*s)) for s in spec]
    return [as_read(u, KIND_NAME, "text") if u.unit.category == "proper" else u for u in units]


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
    (".", "SF", "other", "SF"),
)


def test_repeats_are_scored_at_their_appearance_but_types_at_the_first():
    # 사료 appears 3 times: P(no tap) 0.2, then 0.6, then 0.8 (a learner who learns from repeats)
    text = _text(*[("사료", "NOUN", "content")] * 3)
    s = score(text, lambda word, unit_word, appearance: (0.2, 0.6, 0.8)[appearance])
    assert s.known_tokens == pytest.approx(1.6)
    assert s.expected_lookups == pytest.approx(1.4)
    assert s.known_types == pytest.approx(0.2)
    assert s.unknown[0].recall == pytest.approx(0.2)


def test_counts_and_coverage():
    s = score(TEXT, first_appearance(cutoff_model(LEX, 1000).word_recall))
    assert s.category_tokens == {"content": 6, "grammar": 2, "proper": 1, "other": 1}
    assert s.content_tokens == 6 and s.content_types == 5
    assert s.token_coverage == pytest.approx(3 / 6)  # 먹다 x2 + 밥
    assert s.type_coverage == pytest.approx(2 / 5)
    assert [u.lemma for u in s.unknown] == ["쿠키", "사료", "고양이"]  # ties: rarest first
    assert [u.lemma for u in s.out_of_lexicon] == ["쿠키"]
    assert [u.lemma for u in s.names] == ["서울"]
    # 고양이, 사료, 쿠키 once each, and the name, for which this model has no probability
    assert s.expected_lookups == pytest.approx(4)
    assert s.expected_first_lookups == pytest.approx(4)


def test_a_name_counts_in_the_lookups_and_in_no_count_of_words_known():
    name = ("서울", "PROPER", "proper")
    words = [("밥", "NOUN", "content"), ("고양이", "NOUN", "content")]
    asked = []

    def probability(word, unit_word, appearance):
        asked.append((word, appearance))
        return 0.5 + 0.25 * appearance if word == own_word("text", "서울") else 1.0

    s = score(_text(name, *words, name), probability)
    assert (own_word("text", "서울"), 1) in asked  # the repeat count of a name is its own
    assert s.expected_lookups == s.expected_name_lookups == pytest.approx(0.75)
    assert s.expected_first_lookups == pytest.approx(0.5)
    without = score(_text(*words), probability)
    assert (s.content_tokens, s.content_types) == (2, 2)
    assert (s.token_coverage, s.type_coverage, s.known_types, s.unknown) == (
        without.token_coverage,
        without.type_coverage,
        without.known_types,
        without.unknown,
    )


def test_a_name_that_is_not_read_as_a_texts_own_word_is_refused():
    name = LEX.resolve(_unit("서울", "PROPER", "proper"))
    with pytest.raises(ValueError, match="서울"):
        score([name], lambda word, unit_word, appearance: 1.0)


def test_ranked_and_out_of_lexicon_unknowns_are_disjoint():
    """Item 9."""
    s = score(TEXT, first_appearance(cutoff_model(LEX, 1000).word_recall))
    assert [u.lemma for u in s.ranked_unknown] == ["사료", "고양이"]
    assert [u.lemma for u in s.out_of_lexicon] == ["쿠키"]
    assert len(s.ranked_unknown) + len(s.out_of_lexicon) == len(s.unknown)


def test_cutoff_model_is_inclusive_and_unranked_is_unknown():
    assert cutoff_model(LEX, 300).word_recall("밥") > 0.5  # rank 300: known
    assert cutoff_model(LEX, 299).word_recall("밥") < 0.5
    model = cutoff_model(LEX, 300)
    assert model.word_recall("고양이") < 0.01  # rank 2000
    assert model.word_recall("서울") is None  # unranked: no probability at all


def test_probabilistic_model_gives_expected_coverage():
    half_known = RankModel(WordFeatureSource(LEX, {}).frequency_rank, 0.0, 0.0)  # P = 0.5
    s = score(TEXT, first_appearance(half_known.word_recall))
    assert s.token_coverage == pytest.approx(0.5 * 5 / 6)
    assert s.type_coverage == pytest.approx(0.5 * 4 / 5)
    # a repeated word costs a lookup every time, or only the first time
    of_names = s.expected_name_lookups
    assert s.expected_lookups - of_names == pytest.approx(s.content_tokens * (1 - s.token_coverage))
    assert s.expected_first_lookups - of_names == pytest.approx(
        s.content_types * (1 - s.type_coverage)
    )
    assert s.expected_first_lookups < s.expected_lookups


def test_no_content_tokens_has_no_coverage():
    """Item 1: an empty text is not 100% readable."""
    s = score([], first_appearance(cutoff_model(LEX, 1000).word_recall))
    assert s.content_tokens == 0
    assert s.token_coverage is None and s.type_coverage is None
    assert s.validity.content_tokens == 0
    assert s.validity.warnings == ["no content tokens: coverage is undefined"]


def test_validity_counts_excluded_tokens():
    """Item 1: names-only text has no coverage and a 100% excluded share."""
    resolved = _text(("서울", "PROPER", "proper"), ("3", "SN", "other", "SN"))
    s = score(resolved, first_appearance(cutoff_model(LEX, 1000).word_recall))
    assert s.token_coverage is None
    v = s.validity
    assert v.tokens_by_kind["proper"] == 1 and v.tokens_by_kind["number"] == 1
    assert v.excluded_share == 1.0


def _group(*pairs):
    morphs, pos = [], 0
    for form, tag in pairs:
        morphs.append(Morph(form, tag, pos, pos + len(form)))
        pos += len(form)
    (unit,) = units_from_morphs(morphs)
    return LEX.resolve(unit)


def test_partial_match_is_never_known():
    """Item 7: 불확정성 found only as 확정 is reported, not counted known."""
    r = _group(("불", "XPN"), ("확정", "NNG"), ("성", "XSN"))
    assert (r.lemma, r.match, r.rank) == ("확정", "partial", 900)
    assert r.scored_entry is None
    s = score([r], first_appearance(cutoff_model(LEX, 10**6).word_recall))
    assert s.token_coverage == 0.0
    assert [u.lemma for u in s.out_of_lexicon] == ["확정"]
    assert s.validity.partial_tokens == 1


def test_an_unmatched_hangul_word_is_scored_as_its_own_lemma_and_other_scripts_are_not():
    """A Hangul word the lexicon lacks gets the learner model's estimate for its lemma (an
    interjection such as 윽 is not a sure lookup); foreign script, hanja and a partial match
    stay unknown."""
    unmatched = _group(("뷁뷁", "NNG"))
    assert (unmatched.match, scored_words(unmatched)) == ("none", [spelled("뷁뷁")])
    assert unit_reading_probability(unmatched, lambda word, unit_word, appearance: 0.4) == 0.4
    partial = _group(("불", "XPN"), ("확정", "NNG"), ("성", "XSN"))
    for unit in (_group(("Kafka", "SL")), _group(("學", "SH")), partial):
        assert scored_words(unit) == []
        assert unit_reading_probability(unit, lambda word, unit_word, appearance: 0.4) == 0.0


def test_a_name_in_any_script_has_its_books_own_word_and_no_other():
    for form in ("민지", "Vin"):
        name = resolved_name(form)
        assert scored_words(name) == []
        assert scored_words(as_read(name, KIND_NAME, "text")) == [own_word("text", form)]


def test_compound_split_by_kiwi_gets_its_own_rank(analyser):
    """Item 5: 구조조정 (17704) is not scored as 구조 + 조정."""
    lex = Lexicon(
        [
            _entry("정부", "NOUN", 200),
            _entry("구조", "NOUN", 1500),
            _entry("조정", "NOUN", 2500),
            _entry("구조조정", "", 17704),
            _entry("발표", "NOUN", 900),
            _entry("발표하다", "PRED", 1200),
        ]
    )
    text = "정부는 구조조정을 발표했다."
    resolved = [lex.resolve(u) for u in analyser.analyse(text, known_noun=lex.has_noun)]
    s = score(resolved, first_appearance(cutoff_model(lex, 5000).word_recall))
    assert s.content_tokens == 3 and s.token_coverage == pytest.approx(2 / 3)
    assert [u.lemma for u in s.ranked_unknown] == ["구조조정"]
    unjoined = [lex.resolve(u) for u in analyser.analyse(text)]
    assert (
        score(unjoined, first_appearance(cutoff_model(lex, 5000).word_recall)).token_coverage == 1.0
    )  # the old behaviour


def test_spaced_syllables_are_flagged(analyser, lexicon):
    """Item 5: spaced-out syllables score well but the validity record flags them."""
    units = analyser.analyse("철 학 을 공 부 한 다", known_noun=lexicon.has_noun)
    s = score(
        [lexicon.resolve(u) for u in units],
        first_appearance(cutoff_model(lexicon, 5000).word_recall),
    )
    assert s.validity.one_syllable_share == 1.0
    assert any("one syllable" in w for w in s.validity.warnings)
    units = analyser.analyse(
        "그는 아침 일찍 일어나서 학교에 걸어갔다.", known_noun=lexicon.has_noun
    )
    assert (
        score(
            [lexicon.resolve(u) for u in units],
            first_appearance(cutoff_model(lexicon, 5000).word_recall),
        ).validity.warnings
        == []
    )


def test_plural_and_honorific_take_the_better_rank():
    """Item 7: 사람들 (700) vs 사람 (40) -> 사람; 학생님 (30000) vs 학생 (400) -> 학생."""
    r = _group(("사람", "NNG"), ("들", "XSN"))
    assert (r.lemma, r.rank, r.match) == ("사람", 40, "exact")
    r = _group(("학생", "NNG"), ("님", "XSN"), ("들", "XSN"))
    assert (r.lemma, r.rank) == ("학생", 400)
