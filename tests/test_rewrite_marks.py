"""Support marks in rewritten text, and how the reader shows English glosses."""

from leveler.app.reader import flag_glosses
from leveler.books.rewritten import english_gloss_spans
from leveler.rewrite.marks import CUE, GLOSS, GLOSS_TEXT, published, read_marks


def test_marks_are_read_and_cue_braces_removed():
    plain, supports = read_marks(
        "페니는 {잠옷}, 그러니까 잘 때 입는 옷과 가운(night gown)을 입었다"
    )
    assert plain == "페니는 잠옷, 그러니까 잘 때 입는 옷과 가운(night gown)을 입었다"
    spans = [(s.kind, plain[s.start : s.end]) for s in supports]
    assert spans == [(CUE, "잠옷"), (GLOSS, "가운"), (GLOSS_TEXT, "(night gown)")]
    assert [s.english for s in supports if s.kind == GLOSS] == ["night gown"]
    assert published("{잠옷}") == "잠옷"


def test_only_english_right_after_hangul_is_a_gloss():
    assert english_gloss_spans("3 (three) 가운(gown) 가운 (gown) 값(100)") == [(12, 18)]


def test_reader_flags_gloss_pieces():
    paragraph = "가운(night gown)을 입었다"
    glosses = english_gloss_spans(paragraph)
    first = flag_glosses([["가운", "0:0"], ["(night", None]], 0, glosses)
    assert first == [["가운", "0:0"], ["(night", None, True]]
    second = flag_glosses([["gown)", None], ["을", "0:14"]], 9, glosses)
    assert second == [["gown)", None, True], ["을", "0:14"]]
    assert flag_glosses([["말", "1:0"]], 0, []) == [["말", "1:0"]]
