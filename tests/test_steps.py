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


def test_step_pieces_cut_at_block_boundaries_and_sentences_at_sentence_ends():
    from leveler.books.annotation.steps import sentence_spans, step_pieces

    step = book_steps("# 장\n\n가나다 라마바. 사아자.\n\n차카타.\n\n파하.\n")[0]
    pieces = step_pieces(step, 12)
    assert [[p.text for p in piece.pieces] for piece in pieces] == [
        ["장", "가나다 라마바. 사아자."],
        ["차카타.", "파하."],
    ]  # a block is never cut; the title stays with what follows it
    assert {(piece.number, piece.chapter) for piece in pieces} == {(step.number, step.chapter)}
    first = pieces[0]
    assert [first.text[a:b].strip() for a, b in sentence_spans(first)] == [
        "장", "가나다 라마바.", "사아자.",
    ]  # fmt: skip
