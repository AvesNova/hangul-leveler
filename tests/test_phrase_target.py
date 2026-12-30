"""The headword found in a dictionary phrase: inflected, with particles, or not there at all."""

import pytest

from leveler.text.phrase_target import find_target
from leveler.text.resolver import Resolver


@pytest.fixture(scope="module")
def resolver(analyser, lexicon) -> Resolver:
    return Resolver(analyser, lexicon)


@pytest.mark.parametrize(
    "phrase, headword, marked, others",
    [
        ("물을 천천히 마시다.", "마시다", "마시다", {"물", "천천히"}),
        ("맑은 우물.", "맑다", "맑은", {"우물"}),  # contracted with its ending
        ("들은 이야기.", "듣다", "들은", {"이야기"}),  # an irregular stem
        ("추웠던 겨울.", "춥다", "추웠던", {"겨울"}),  # several endings
        ("학교에 숨다.", "학교", "학교", {"숨다"}),  # a noun without its particle
        ("깨끗하게 씻다.", "깨끗하다", "깨끗하게", {"씻다"}),  # root and suffix
        ("사람들이 많다.", "사람", "사람들", {"많다"}),
        ("이가 아프다.", "이", "이", {"아프다"}),  # not the particle of the same letters
    ],
)
def test_the_headword_is_marked_as_the_phrase_writes_it(resolver, phrase, headword, marked, others):
    found = find_target(resolver, phrase, headword)
    assert found.text == phrase and found.text[found.start : found.end] == marked
    assert {word.removeprefix("spelled:") for word in found.other_words} == others


@pytest.mark.parametrize(
    "phrase, headword",
    [
        ("물을 천천히 마시다.", "먹다"),
        ("물고기를 먹다.", "물"),  # its letters, in another word
        ("몰래 공부하다.", "공부"),
        ("책이 많다.", "이"),  # only the particle
        ("물에 물을 타다.", "물"),  # twice: which one is asked?
    ],
)
def test_a_phrase_that_does_not_hold_the_headword_once_is_not_read(resolver, phrase, headword):
    assert find_target(resolver, phrase, headword) is None
