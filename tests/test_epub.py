"""Epub import: conversion to Markdown and the `leveler books import` command."""

import zipfile
from pathlib import Path

import pytest

from leveler.books.blocks import split_blocks
from leveler.books.epub import EpubError, notes_markdown, read_epub, to_markdown
from leveler.books.slug import is_valid_slug
from leveler.cli import main

CONTAINER = """<?xml version="1.0"?>
<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">
  <rootfiles><rootfile full-path="OEBPS/content.opf"
    media-type="application/oebps-package+xml"/></rootfiles>
</container>"""

PACKAGE = """<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>시험 책</dc:title></metadata>
  <manifest>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>
    <item id="one" href="Text/one.xhtml" media-type="application/xhtml+xml"/>
    <item id="two" href="Text/two.xhtml" media-type="application/xhtml+xml"/>
    <item id="hidden" href="Text/hidden.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine toc="ncx">
    <itemref idref="cover"/><itemref idref="one"/><itemref idref="two"/>
    <itemref idref="hidden" linear="no"/>
  </spine>
</package>"""

NCX = """<?xml version="1.0"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>
  <navPoint><navLabel><text>둘째 장</text></navLabel><content src="Text/two.xhtml"/></navPoint>
</navMap></ncx>"""

PAGE = '<html xmlns="http://www.w3.org/1999/xhtml"><body>{}</body></html>'
DOCUMENTS = {
    "OEBPS/cover.xhtml": PAGE.format('<img src="cover.jpg"/>'),
    "OEBPS/Text/one.xhtml": PAGE.format(
        "<h1>첫째 장</h1><p>철수는 <ruby>學<rt>학</rt></ruby>교에 갔다.</p>"
        "<p>그리고  집에\n돌아왔다.</p><h3>소제목</h3><p>끝.</p>"
    ),
    "OEBPS/Text/two.xhtml": PAGE.format("<p>줄 하나<br/>줄 둘</p>"),
    "OEBPS/Text/hidden.xhtml": PAGE.format("<p>보이지 않는 글</p>"),
}


def make_epub(path: Path, encryption: str | None = None, documents=None) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml", CONTAINER)
        archive.writestr("OEBPS/content.opf", PACKAGE)
        archive.writestr("OEBPS/toc.ncx", NCX)
        for name, content in (DOCUMENTS if documents is None else documents).items():
            archive.writestr(name, content)
        if encryption:
            archive.writestr(
                "META-INF/encryption.xml",
                '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                f'<EncryptedData><EncryptionMethod Algorithm="{encryption}"/></EncryptedData>'
                "</encryption>",
            )
    return path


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


def lexicon_options(tmp_path, lexicon_path):
    return ["--lexicon", str(lexicon_path), "--data-dir", str(tmp_path)]


def test_import_uses_the_epubs_folder_as_slug_and_keeps_the_epub(tmp_path, lexicon_path, capsys):
    folder = tmp_path / "books" / "test-book"
    folder.mkdir(parents=True)
    epub = make_epub(folder / "book.epub")
    books = ["--books-dir", str(tmp_path / "books"), *lexicon_options(tmp_path, lexicon_path)]
    main(["books", "import", str(epub), *books])
    assert (folder / "book.md").read_text(encoding="utf-8").startswith("# 첫째 장")
    assert epub.exists()
    output = capsys.readouterr().out
    assert "2 chapters" in output and "intake report" in output and "result: ok" in output


def test_import_copies_an_outside_epub_under_the_given_slug(tmp_path, lexicon_path):
    epub = make_epub(tmp_path / "download.epub")
    books = tmp_path / "books"
    options = lexicon_options(tmp_path, lexicon_path)
    main(["books", "import", str(epub), "--slug", "new-book", "--books-dir", str(books), *options])
    assert (books / "new-book" / "book.md").is_file()
    assert (books / "new-book" / "book.epub").is_file()


def test_import_needs_a_slug_for_an_outside_epub(tmp_path):
    epub = make_epub(tmp_path / "download.epub")
    with pytest.raises(SystemExit, match="--slug"):
        main(["books", "import", str(epub), "--books-dir", str(tmp_path / "books")])


def test_import_refuses_to_overwrite_without_force(tmp_path, lexicon_path):
    epub = make_epub(tmp_path / "download.epub")
    arguments = ["books", "import", str(epub), "--slug", "new-book", "--books-dir"]
    arguments += [str(tmp_path / "books"), *lexicon_options(tmp_path, lexicon_path)]
    main(arguments)
    with pytest.raises(SystemExit, match="--force"):
        main(arguments)
    main([*arguments, "--force"])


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


def test_check_command_fails_on_markup_and_unplaceable_text(tmp_path, lexicon_path, capsys):
    folder = tmp_path / "books" / "dirty"
    folder.mkdir(parents=True)
    (folder / "book.md").write_text(
        '# 장\n\n그는 학교에 갔다.<image src="a" width="1" />\n\n<pagebreak />\n', encoding="utf-8"
    )
    options = lexicon_options(tmp_path, lexicon_path)
    with pytest.raises(SystemExit, match="failed"):
        main(["books", "check", "dirty", "--books-dir", str(tmp_path / "books"), *options])
    output = capsys.readouterr().out
    assert "HTML markup left in the text: <image> x1, <pagebreak> x1" in output
    (folder / "book.md").write_text("# 장\n\n그는 학교에 갔다.\n", encoding="utf-8")
    main(["books", "check", "dirty", "--books-dir", str(tmp_path / "books"), *options])
    assert "result: ok" in capsys.readouterr().out


def test_import_cleans_an_existing_book_markdown_like_an_epub(tmp_path, lexicon_path, capsys):
    source = tmp_path / "old" / "book.md"
    source.parent.mkdir()
    source.write_text(
        '<image src="cover-1" width="1" /> \n\n# 장\n\n그는 학교에 갔다.<pagebreak />\n\n'
        '<image src="pic-2" width="1" />\n\n그는 집에 갔다.\n',
        encoding="utf-8",
    )
    books = tmp_path / "books"
    arguments = ["books", "import", str(source), "--slug", "old-book", "--books-dir", str(books)]
    main([*arguments, *lexicon_options(tmp_path, lexicon_path)])
    cleaned = (books / "old-book" / "book.md").read_text(encoding="utf-8")
    assert cleaned == (
        "![image](cover-1)\n\n# 장\n\n그는 학교에 갔다.\n\n![image](pic-2)\n\n그는 집에 갔다.\n"
    )
    output = capsys.readouterr().out
    assert "1 chapters" in output and "2 image blocks" in output and "result: ok" in output
    assert not (books / "old-book" / "book.epub").exists()
    assert source.read_text(encoding="utf-8").startswith("<image")  # the source is not touched
