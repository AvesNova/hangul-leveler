"""Epub import: conversion to Markdown and the `leveler books import` command."""

import zipfile
from pathlib import Path

import pytest

from leveler.books.epub import EpubError, read_epub, to_markdown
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


def test_import_uses_the_epubs_folder_as_slug_and_keeps_the_epub(tmp_path, capsys):
    folder = tmp_path / "books" / "test-book"
    folder.mkdir(parents=True)
    epub = make_epub(folder / "book.epub")
    main(["books", "import", str(epub), "--books-dir", str(tmp_path / "books")])
    assert (folder / "book.md").read_text(encoding="utf-8").startswith("# 첫째 장")
    assert epub.exists()
    assert "2 chapters" in capsys.readouterr().out


def test_import_copies_an_outside_epub_under_the_given_slug(tmp_path):
    epub = make_epub(tmp_path / "download.epub")
    books = tmp_path / "books"
    main(["books", "import", str(epub), "--slug", "new-book", "--books-dir", str(books)])
    assert (books / "new-book" / "book.md").is_file()
    assert (books / "new-book" / "book.epub").is_file()


def test_import_needs_a_slug_for_an_outside_epub(tmp_path):
    epub = make_epub(tmp_path / "download.epub")
    with pytest.raises(SystemExit, match="--slug"):
        main(["books", "import", str(epub), "--books-dir", str(tmp_path / "books")])


def test_import_refuses_to_overwrite_without_force(tmp_path):
    epub = make_epub(tmp_path / "download.epub")
    arguments = ["books", "import", str(epub), "--slug", "new-book", "--books-dir"]
    arguments.append(str(tmp_path / "books"))
    main(arguments)
    with pytest.raises(SystemExit, match="--force"):
        main(arguments)
    main([*arguments, "--force"])
