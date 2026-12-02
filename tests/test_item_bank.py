"""Made-up words and the item bank (candidate words, glosses, meaning-check options)."""

import random

from conftest import ROOT
from leveler.learner import item_bank as bank
from leveler.learner import made_up_words as pseudo
from leveler.learner.item_bank import Item, MeaningOptions
from leveler.text.lexicon import glosses


def test_jamo_round_trip():
    assert pseudo.decompose("한") == (18, 0, 4)
    assert pseudo.compose(*pseudo.decompose("힣")) == "힣"
    assert pseudo.decompose("a") is None


def test_mutate_keeps_shape():
    common = pseudo.common_syllables(["공부하다", "사랑하다", "학교", "부사", "공사"] * 20)
    rng = random.Random(0)
    for _ in range(200):
        out = pseudo.mutate("공부하다", "PRED", common, rng)
        if out:
            assert out.endswith("하다") and len(out) == 4 and out != "공부하다"
            changed = sum(x != y for x, y in zip(out, "공부하다", strict=True))
            assert changed == 1


def test_pseudoword_filter(analyser):
    kiwi = analyser.kiwi
    assert not pseudo.is_pseudoword("학교", "NOUN", {"학교"}, kiwi)  # in a list
    assert not pseudo.is_pseudoword("핵교", "NOUN", set(), kiwi)  # Kiwi's dictionary has it
    assert not pseudo.is_pseudoword("사렁하다", "PRED", {"사렁"}, kiwi)  # stem is a list word
    assert pseudo.is_pseudoword("갈벙", "NOUN", set(), kiwi)
    assert pseudo.is_pseudoword("깨꼿하다", "PRED", set(), kiwi)


def test_pseudowords_next_to_another_common_word_are_rejected():
    assert "원래" in set(pseudo.one_jamo_away("워래"))
    assert pseudo.near_common_word("워래", "오래", {"오래", "원래"})
    assert not pseudo.near_common_word("워래", "오래", {"오래"})  # only its own base
    assert not pseudo.near_common_word("갈벙", "갈비", {"오래", "원래"})


def test_testable_pos(analyser):
    pos = {w: bank.testable_pos(w, analyser) for w in
           ["공부하다", "학교", "빨리", "먹다", "서울", "사람들", "것", "깨끗"]}  # fmt: skip
    assert pos == {
        "공부하다": "PRED",
        "학교": "NOUN",
        "빨리": "ADV",
        "먹다": "PRED",
        "서울": None,  # proper noun
        "사람들": None,  # noun + suffix
        "것": None,  # bound noun
        "깨끗": None,  # bare root
    }


def test_build_bank_from_committed_data(analyser, lexicon_path):
    paths = [ROOT / "data" / f for f in bank.LIST_FILES if f.startswith("sources/")]
    master = glosses.load_master(ROOT / "data/sources/master_words.csv")
    b = bank.build(lexicon_path, paths, master, analyser, n_pseudo=60)
    words = {i.word for i in b.items}
    assert {"공부하다", "학교", "먹다"} <= words
    assert not words & {"서울", "것"}
    assert [i.rank for i in b.items] == sorted(i.rank for i in b.items)
    assert next(i for i in b.items if i.word == "학교").gloss  # from master_words.csv
    assert len(b.pseudos) >= 40
    listed = bank.list_words(paths)
    assert not {p["word"] for p in b.pseudos} & (listed | words)


def _letters(n):
    """1 -> "b", 27 -> "bb": a distinct English-looking token per number."""
    out = ""
    while True:
        n, r = divmod(n, 26)
        out = chr(97 + r) + out
        if not n:
            return out


def test_meaning_options_avoid_overlap_and_mixed_sources():
    items = [Item("눈", "NOUN", 100, "snow", "krdict", ("eye", "eyesight", "snow"), "명사")]
    items += [
        Item("눈삽", "NOUN", 101, "snow shovel", "krdict", (), "명사"),  # overlaps snow
        Item("안경", "NOUN", 102, "glasses; eyeglasses", "krdict", (), "명사"),  # overlaps eye
        Item("시력", "NOUN", 103, "vision", "krdict", ("vision", "snow"), "명사"),  # its sense
        Item("학교", "NOUN", 104, "school", "master", ("school",), ""),  # other source
    ]
    items += [
        Item(f"w{i}", "NOUN", 105 + i, f"the {_letters(i + 1000)}", "krdict", (), "명사")
        for i in range(10)
    ]
    picker = MeaningOptions(items, random.Random(0))
    for seed in range(20):
        picker.rng.seed(seed)
        options = picker.options(items[0])
        assert "snow" in options and len(set(options)) == 4
        assert not {"snow shovel", "glasses; eyeglasses", "vision", "school"} & set(options)
