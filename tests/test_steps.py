"""Reading-order steps of a book (`leveler.books.annotation.steps`), on the stress-test story."""

from pathlib import Path

from leveler.books.annotation.steps import TITLE_BLOCK, book_steps, cut_paragraph

STORY = (Path(__file__).parent / "data" / "glossary_stress" / "story.md").read_text(
    encoding="utf-8"
)


def test_steps_cut_at_paragraphs_and_long_paragraphs_at_sentence_ends():
    steps = book_steps(STORY)
    assert [s.chapter for s in steps] == [0, 1, 2]
    assert steps[0].pieces[0].block == TITLE_BLOCK and steps[0].text.startswith("1장 ")
    small = book_steps(STORY, step_characters=300)
    assert len(small) > 3 and all(s.characters <= 300 + 20 for s in small)
    assert {p.block for s in small for p in s.pieces if s.chapter == 0} == {
        p.block for p in steps[0].pieces
    }
    parts = cut_paragraph("가나다. 라마바. 사아자.", 8)
    assert [part for _, part in parts] == ["가나다. ", "라마바. ", "사아자."]
    assert cut_paragraph("가" * 25, 10)[1] == (10, "가" * 10)
    step = steps[0]
    start = step.text.index("솔미는 아침")
    assert step.locate(start, start + 2)[1:] == (0, 2)
