"""Epub conversion to Markdown (adding a book: test_intake.py)."""

import pytest

from epub_files import PAGE, make_epub
from leveler.books.blocks import split_blocks
from leveler.books.chapters import FoundChapter, chapters_markdown
from leveler.books.epub import EpubError, notes_markdown, read_epub
from leveler.books.slug import is_valid_slug


def to_markdown(book) -> str:
    """The stored text of a converted book whose chapters are those its headings give."""
    return chapters_markdown([FoundChapter(c.title, c.paragraphs) for c in book.chapters])


def test_converts_chapters_in_spine_order(tmp_path):
    book = read_epub(make_epub(tmp_path / "book.epub"))
    assert book.title == "시험 책"
    assert [chapter.title for chapter in book.chapters] == ["첫째 장", "둘째 장"]
    assert book.textless_documents == ["OEBPS/cover.xhtml"]  # the image-only cover
    assert to_markdown(book) == (
        "# 첫째 장\n\n철수는 學교에 갔다.\n\n그리고 집에 돌아왔다.\n\n**소제목**\n\n끝.\n\n"
        "# 둘째 장\n\n줄 하나\n줄 둘\n"
    )


def test_an_image_only_title_page_in_the_contents_starts_a_chapter(tmp_path):
    # a part's title page is often only an image; its contents entry is the part's title
    documents = {
        "OEBPS/Text/one.xhtml": PAGE.format("<h1>첫째 장</h1><p>철수는 학교에 갔다.</p>"),
        "OEBPS/Text/two.xhtml": PAGE.format('<img src="part.jpg"/>'),
    }
    book = read_epub(make_epub(tmp_path / "book.epub", documents=documents))
    assert [chapter.title for chapter in book.chapters] == ["첫째 장", "둘째 장"]
    assert book.chapters[1].paragraphs == ["![image](part.jpg)"]


def test_an_empty_paragraph_between_text_paragraphs_is_a_scene_break(tmp_path):
    documents = {
        "OEBPS/Text/one.xhtml": PAGE.format(
            "<h1>첫째 장</h1><p>제사.</p><p><br/></p><p>가.</p><p>나.</p><p>다.</p>"
            "<p><br/></p><p>&#160;</p><p>라.</p><p>마.</p><p>바.</p><p><br/></p>"
        ),
        "OEBPS/Text/two.xhtml": PAGE.format("<p>사.</p>"),
    }
    book = read_epub(make_epub(tmp_path / "book.epub", documents=documents))
    # a run of empty paragraphs is one break; one after the last paragraph is none
    assert book.chapters[0].paragraphs == [
        "제사.", "* * *", "가.", "나.", "다.", "* * *", "라.", "마.", "바."
    ]  # fmt: skip


def test_empty_paragraphs_used_as_spacing_are_no_scene_breaks(tmp_path):
    spaced = "<p><br/></p>".join(f"<p>{word}.</p>" for word in "가나다라")
    documents = {"OEBPS/Text/one.xhtml": PAGE.format(f"<h1>첫째 장</h1>{spaced}")}
    book = read_epub(make_epub(tmp_path / "book.epub", documents=documents))
    assert book.chapters[0].paragraphs == ["가.", "나.", "다.", "라."]


def test_footnotes_leave_the_text_for_the_notes(tmp_path):
    documents = {
        "OEBPS/Text/one.xhtml": PAGE.format(
            '<h1>첫째 장</h1><p>루서델<a href="#f1" id="n1">1</a>에 갔다.</p>'
            '<p>다른 <a href="#elsewhere">고리</a>.</p>'
            '<p class="note"><a href="#n1" id="f1">1</a> 루서델: 수도.</p>'
        ),
        "OEBPS/Text/two.xhtml": PAGE.format("<p>라.</p>"),
    }
    book = read_epub(make_epub(tmp_path / "book.epub", documents=documents))
    assert book.chapters[0].paragraphs == ["루서델에 갔다.", "다른 고리."]
    assert book.chapters[0].notes == ["1 루서델: 수도."]
    assert notes_markdown(book) == "# 첫째 장\n\n1 루서델: 수도.\n"


@pytest.mark.parametrize(
    "reference",
    [
        '<a epub:type="noteref" href="#f1">*</a>',  # marked, the note without a link back
        '<a role="doc-noteref" href="notes.xhtml#f1">가</a>',
        '<a href="notes.xhtml#f1">[1]</a>',  # a number that links into another document
        '<sup><a href="#f1">1</a></sup>',  # a raised number that is a link
        '<a href="#f1"><sup>1</sup></a>',
    ],
)
def test_other_forms_of_note_references_leave_the_text_too(tmp_path, reference):
    documents = {
        "OEBPS/Text/one.xhtml": PAGE.format(
            f"<h1>첫째 장</h1><p>루서델{reference}에 갔다.</p><p>코로나19였다.</p>"
            '<aside id="f1"><p>1 루서델: 수도.</p></aside>'
        ),
    }
    (chapter,) = read_epub(make_epub(tmp_path / "book.epub", documents=documents)).chapters
    in_this_document = "notes.xhtml" not in reference
    note = "1 루서델: 수도."
    left = [] if in_this_document else [note]
    assert chapter.paragraphs == ["루서델에 갔다.", "코로나19였다.", *left]
    assert (chapter.notes, chapter.note_references) == ([note] if in_this_document else [], 1)


def test_numbered_links_that_are_no_note_references_stay(tmp_path):
    documents = {
        "OEBPS/Text/one.xhtml": PAGE.format(
            '<h1>첫째 장</h1><p>차례</p><p><a href="two.xhtml#a">1</a> 시작</p>'
            '<p>쪽 <a href="two.xhtml#b">2</a>, 그림<a href="#c">3</a></p>'
        ),
    }
    (chapter,) = read_epub(make_epub(tmp_path / "book.epub", documents=documents)).chapters
    assert chapter.paragraphs == ["차례", "1 시작", "쪽 2, 그림3"]
    assert chapter.note_references == 0


def test_ruby_annotations_are_dropped_not_repeated(tmp_path):
    book = read_epub(make_epub(tmp_path / "book.epub"))
    assert "學교" in to_markdown(book) and "학교" not in to_markdown(book)


def test_font_obfuscation_is_not_drm(tmp_path):
    path = make_epub(tmp_path / "book.epub", encryption="http://www.idpf.org/2008/embedding")
    assert read_epub(path).chapters


def test_drm_is_refused(tmp_path):
    path = make_epub(
        tmp_path / "book.epub", encryption="http://www.w3.org/2001/04/xmlenc#aes128-cbc"
    )
    with pytest.raises(EpubError, match="DRM"):
        read_epub(path)


def test_image_only_book_is_refused(tmp_path):
    path = make_epub(tmp_path / "book.epub", documents={"OEBPS/cover.xhtml": PAGE.format("<img/>")})
    with pytest.raises(EpubError, match="no text"):
        read_epub(path)


def test_not_an_epub_is_refused(tmp_path):
    path = tmp_path / "book.epub"
    path.write_text("plain text")
    with pytest.raises(EpubError, match="not a readable epub"):
        read_epub(path)


def test_slug_rule():
    assert is_valid_slug("the-hand-in-the-darkness")
    assert not is_valid_slug("불편한-편의점")
    assert not is_valid_slug("Two-Words")
    assert not is_valid_slug("double--hyphen")


def test_inline_markup_never_reaches_the_markdown(tmp_path):
    documents = {
        "OEBPS/Text/one.xhtml": PAGE.format(
            '<h1>장</h1><p>그가 왔다.<image src="a" width="1" height="2"/><pagebreak/>'
            "<img src='b.png'/> 그리고 갔다.&lt;image src=&quot;c&quot; /&gt;</p>"
        ),
        "OEBPS/Text/two.xhtml": PAGE.format("<p>끝.</p>"),
    }
    markdown = to_markdown(read_epub(make_epub(tmp_path / "m.epub", documents=documents)))
    assert markdown == (
        "# 장\n\n그가 왔다.\n\n![image](a)\n\n![image](b.png)\n\n그리고 갔다.\n\n"
        "![image](c)\n\n# 둘째 장\n\n끝.\n"
    )


def test_images_stay_as_image_blocks_at_their_position_and_are_not_counted(tmp_path):
    documents = {
        "OEBPS/Text/one.xhtml": PAGE.format(
            '<h1>장</h1><p>앞.</p><div><svg><image xlink:href="../Images/d%201.jpg"/></svg></div>'
            "<p>뒤.</p>"
        ),
    }
    book = read_epub(make_epub(tmp_path / "m.epub", documents=documents))
    assert book.chapters[0].paragraphs == ["앞.", "![image](d 1.jpg)", "뒤."]
    assert book.chapters[0].characters == len("앞.") + len("뒤.")
    blocks = split_blocks("\n\n".join(book.chapters[0].paragraphs), "장")
    assert [(block.text, block.image, block.scored) for block in blocks] == [
        ("앞.", False, True),
        ("![image](d 1.jpg)", True, False),
        ("뒤.", False, True),
    ]
