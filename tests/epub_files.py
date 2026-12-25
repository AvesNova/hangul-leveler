"""Epub files made of invented text, for the conversion and intake tests."""

import zipfile
from pathlib import Path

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
