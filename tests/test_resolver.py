"""Fallbacks for words the lexicon does not match, on a tiny hand-built lexicon."""

from kiwipiepy import Kiwi

from leveler.text.analyser import Analyser, Morph, units_from_morphs
from leveler.text.fallbacks import derive_adverb, split_compound
from leveler.text.lexicon.krdict import KrdictIndex
from leveler.text.lexicon.table import Entry, Lexicon
from leveler.text.resolver import Resolver
from leveler.text.scorer import COMPOUND_DISCOUNT, unit_reading_probability


def _entry(lemma, pos, rank):
    return Entry(lemma, pos, rank, "test", {"test": rank}, {})


LEXICON = Lexicon(
    [
        _entry("떨다", "PRED", 1500),
        _entry("손", "NOUN", 130),
        _entry("크다", "PRED", 60),
        _entry("어떻다", "PRED", 80),
        _entry("조용하다", "PRED", 900),
        _entry("전", "NOUN", 400),
        _entry("학생", "NOUN", 100),
        _entry("책상", "NOUN", 500),
        _entry("위", "NOUN", 90),
        _entry("엘리베이터", "NOUN", 2600),
        _entry("수", "NOUN", 9),
        _entry("개", "NOUN", 20),
        _entry("쪽", "NOUN", 273),
    ]
)


def _resolve(text, lexicon=LEXICON, names=frozenset()):
    resolver = Resolver(Analyser(), lexicon, names)
    return [r for r in resolver.resolve(text) if r.unit.category == "content"]


def _only(text, surface, **kwargs):
    """The one content unit of `text` written as `surface`."""
    (found,) = [
        r for r in _resolve(text, **kwargs) if "".join(m.form for m in r.unit.morphs) == surface
    ]
    return found


def test_derived_adverbs_use_their_base_word():
    quiet = _only("그는 조용히 웃었다.", "조용히")
    assert (quiet.lemma, quiet.match, quiet.matched_from) == ("조용하다", "derived", "조용히")
    assert quiet.entry.rank == 900
    lexicon = Lexicon([_entry("어떻다", "PRED", 80), _entry("가깝다", "PRED", 700),
                       _entry("많다", "PRED", 30)])  # fmt: skip
    for adverb, base in [("어떻게", "어떻다"), ("가까이", "가깝다"), ("많이", "많다")]:
        derived = derive_adverb(lexicon, adverb, "ADV")
        assert derived is not None and derived.lemma == base
    assert derive_adverb(lexicon, "어떻게", "NOUN") is None  # only adverbs
    assert derive_adverb(lexicon, "깨끗이", "ADV") is None  # no 깨끗하다 / 깨끗다 in the lexicon


def test_compound_is_the_product_of_its_parts():
    (unit,) = units_from_morphs([Morph("전학생", "NNG", 0, 3)])
    resolver = Resolver(Analyser(Kiwi(model_type="cong-global")), LEXICON)
    r = resolver.fall_back(LEXICON.resolve(unit))
    assert r.match == "compound"
    assert [e.lemma for e in r.parts] == ["전", "학생"]
    probabilities = {"전": 0.9, "학생": 0.5}
    assert unit_reading_probability(r, probabilities.get) == COMPOUND_DISCOUNT * 0.9 * 0.5
    assert unit_reading_probability(r, {"전": 0.9}.get) == 0.0  # an unknown part: unknown


def test_proper_nouns_are_never_split_into_compounds():
    # names split into common pieces would look known; the book glossary decides them
    (unit,) = units_from_morphs([Morph("전학생", "NNP", 0, 3)])
    resolver = Resolver(Analyser(Kiwi(model_type="cong-global")), LEXICON)
    assert resolver.fall_back(LEXICON.resolve(unit)).match == "none"


def test_compound_needs_every_part_in_the_lexicon():
    assert [e.lemma for e in split_compound(LEXICON, "책상위")] == ["책상", "위"]  # no space
    assert split_compound(LEXICON, "전쿠키") is None
    assert split_compound(LEXICON, "학") is None


def test_typo_is_corrected_to_the_one_frequent_neighbour():
    r = _only("엘레베이터를 탔다.", "엘레베이터")
    assert (r.lemma, r.match, r.matched_from) == ("엘리베이터", "corrected", "엘레베이터")
    assert r.rank == 2600


def test_typo_correction_is_conservative():
    lexicon = Lexicon([*LEXICON.entries.values(), _entry("엘리베이터", "NOUN", 2600),
                       _entry("엘레베이타", "NOUN", 2700)])  # fmt: skip
    assert (
        _only("엘레베이터를 탔다.", "엘레베이터", lexicon=lexicon).match == "none"
    )  # two neighbours: a tie
    assert (
        _only("쿠키를 먹었다.", "쿠키").match == "none"
    )  # too short to correct (and no neighbour)
    krdict = Lexicon(
        list(LEXICON.entries.values()), krdict=KrdictIndex({"엘레베이터": {"NOUN": "중급"}})
    )
    assert (
        _only("엘레베이터를 탔다.", "엘레베이터", lexicon=krdict).match == "none"
    )  # a real KRDict word


def test_kiwi_lemma_error_is_repaired_from_an_alternative_analysis():
    kiwi = Kiwi(model_type="cong-global")
    resolver = Resolver(Analyser(kiwi), LEXICON)
    found = [r for r in resolver.resolve("손을 떠느라 컵을 놓쳤다.") if r.lemma == "떨다"]
    assert [(r.match, r.matched_from) for r in found] == [("exact", "떠다")]
    assert "떠다" not in {r.lemma for r in resolver.resolve("손을 떠느라")}


def test_lemma_in_krdict_is_not_repaired():
    kiwi = Kiwi(model_type="cong-global")
    krdict = KrdictIndex({"떠다": {"PRED": "고급"}})
    lexicon = Lexicon(list(LEXICON.entries.values()), krdict=krdict)
    lemmas = {r.lemma for r in Resolver(Analyser(kiwi), lexicon).resolve("손을 떠느라")}
    assert "떠다" in lemmas


def test_word_class_fallback_prefers_krdict_level_over_another_pos_rank():
    krdict = KrdictIndex({"수": {"NOUN": "초급", "DET": "중급"}})
    lexicon = Lexicon([_entry("수", "NOUN", 9)], krdict=krdict)
    entry, how = lexicon.lookup("수", "DET")
    assert how == "krdict-pos" and entry.rank is None and entry.levels == {"krdict": "중급"}
    assert lexicon.lookup("수", "NOUN")[1] == "exact"
    plain = Lexicon([_entry("수", "NOUN", 9)])
    assert plain.lookup("수", "DET")[1] == "other-pos"  # nothing better: cross POS
