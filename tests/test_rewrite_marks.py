"""Support marks in rewritten text, how glossed words are scored and refused, and how the
reader shows the English glosses of earlier rewrites."""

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


def _scorer(analysed_as_two=()):
    """Every eojeol (glosses cut off) is one content unit with tap chance 0.6, except the
    words in `analysed_as_two`, which are two units each."""
    from types import SimpleNamespace

    from leveler.rewrite.difficulty import SectionScorer
    from leveler.text import tags

    def unit(start, word):
        resolved = SimpleNamespace(
            lemma=word, unit=SimpleNamespace(morphs=(SimpleNamespace(end=start + len(word)),))
        )
        return SimpleNamespace(start=start, kind=tags.KIND_CONTENT, resolved=resolved)

    def analyse(paragraphs):
        result = []
        for paragraph in paragraphs:
            units, offset = [], 0
            for eojeol in paragraph.split(" "):
                word = eojeol.split("(")[0]
                if word in analysed_as_two:
                    half = len(word) // 2
                    units += [unit(offset, word[:half]), unit(offset + half, word[half:])]
                else:
                    units.append(unit(offset, word))
                offset += len(eojeol) + 1
            result.append(units)
        return result

    return SectionScorer(analyse, lambda before, units: [0.4] * len(units))


def test_a_glossed_word_counts_its_full_tap_chance_and_the_english_none():
    difficulty = _scorer().difficulty(["갈퀴(rake)를 들고 갈퀴를 썼다"], ())
    glossed, *others = difficulty.words
    assert glossed.support == GLOSS and glossed.tap == glossed.model_tap == 0.6
    assert [w.tap for w in others] == [0.6, 0.6, 0.6]
    assert difficulty.expected_taps == 4 * 0.6


def test_a_glossed_word_of_two_units_is_one_glossed_word():
    difficulty = _scorer(analysed_as_two=("수면양말",)).difficulty(
        ["수면양말(sleep socks)을 신었다"], ()
    )
    assert len(difficulty.supported(GLOSS)) == 1


def test_any_gloss_is_a_problem_naming_its_words_and_paragraphs():
    from leveler.rewrite.difficulty import Band, Budget, WindowCap

    loose = Band(0.0, 100.0, (WindowCap(50, 100.0), WindowCap(8, 100.0)))
    budget = Budget(target=loose, accept=loose)
    filler = " ".join(["말"] * 50)
    assert _scorer().difficulty([filler, filler], ()).problems(budget) == []
    (problem,) = _scorer().difficulty([filler, f"갈퀴(rake) {filler}"], ()).problems(budget)
    assert problem.kind == "glosses" and problem.paragraphs == (1,)
    assert "갈퀴" in problem.message and "paragraph 2" in problem.message
