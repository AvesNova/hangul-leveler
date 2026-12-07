"""Book Markdown -> chapters -> blocks, with markup removed and non-prose marked.

A `book.md` holds `# title` chapter headings and blank-line-separated paragraphs. Some books
also carry leftovers of their source format: inline HTML (`<image src=".." />`, `<pagebreak />`,
`<img>`), Markdown images, a repeated chapter heading, bold section headings and a table of
contents. Markup is removed with a real HTML parser (`strip_markup`). Headings and tables of
contents stay visible but are marked `scored=False`: they are excluded from difficulty and
from reading evidence, because they are not prose the learner reads or guesses at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser

from leveler.text.names import normalise

_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HEADING_LINE = re.compile(r"^#{1,6}\s")
_BOLD_LINE = re.compile(r"^\*\*.+\*\*$")
_CONTENTS_MARKER = re.compile(r"^[\W_]*(?:목차|차례|contents?)[\W_]*$", re.IGNORECASE)
_SKIPPED_ELEMENTS = {"script", "style"}


class _TagStripper(HTMLParser):
    """Collect the text of a fragment and the names of the tags that were in it."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text: list[str] = []
        self.tag_names: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        self.tag_names.append(tag)
        if tag in _SKIPPED_ELEMENTS:
            self._skipping += 1
        elif tag == "br":
            self.text.append("\n")

    def handle_startendtag(self, tag: str, attrs) -> None:
        self.tag_names.append(tag)
        if tag == "br":
            self.text.append("\n")

    def handle_endtag(self, tag: str) -> None:
        self.tag_names.append(tag)
        if tag in _SKIPPED_ELEMENTS and self._skipping:
            self._skipping -= 1

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.text.append(data)


def _parse(text: str) -> _TagStripper:
    parser = _TagStripper()
    parser.feed(text)
    parser.close()
    return parser


def strip_markup(text: str) -> str:
    """Remove HTML tags (and decode entities) with an HTML parser, and Markdown images.

    Text that merely contains `<` (`<달러구트>`, `3 < 5`) is not a tag and is kept."""
    return _MARKDOWN_IMAGE.sub("", "".join(_parse(text).text))


def markup_tag_names(text: str) -> list[str]:
    """The HTML tag names found in `text`; empty when it is clean."""
    return _parse(text).tag_names


@dataclass(frozen=True)
class Block:
    text: str
    scored: bool  # False: heading or table of contents


def split_chapters(source: str, fallback_title: str) -> list[tuple[str, str]]:
    """(title, body) per chapter. Splits on `# ` headings, or on `## ` when the book uses
    one `# ` title and `## ` chapters."""
    headings = re.findall(r"^(#{1,2}) +(.+)$", source, flags=re.MULTILINE)
    main_headings = sum(level == "#" for level, _ in headings)
    level = "##" if main_headings <= 1 and any(h == "##" for h, _ in headings) else "#"
    sections = re.split(rf"^{level} +(.+)$", source, flags=re.MULTILINE)
    if len(sections) == 1 and source.strip():
        return [(fallback_title, source)]
    return list(zip(sections[1::2], sections[2::2], strict=True))


def _plain(paragraph: str) -> str:
    return re.sub(r"^[#*\s]+|[*\s]+$", "", paragraph)


def split_blocks(body: str, title: str) -> list[Block]:
    """The paragraphs of a chapter body, markup removed, empty ones dropped.

    Text is normalised here (NFC, zero-width removed), once, so that the rendered paragraph,
    the analysed offsets and the stored page contexts all index the same string.

    Not scored: `#` headings, bold-only lines, the chapter title repeated at the top of the
    body, and everything from a contents marker (`**[목차]**`, `목차`) to the chapter's end."""
    paragraphs = [
        p.strip()
        for p in re.split(r"\n[ \t]*\n", normalise(strip_markup(body)))
        if _collapse(p) != ""
    ]
    blocks: list[Block] = []
    in_contents = False
    at_top = True
    for paragraph in paragraphs:
        paragraph = "\n".join(line.rstrip() for line in paragraph.splitlines())
        if _CONTENTS_MARKER.match(_plain(paragraph)):
            in_contents = True
        repeats_title = at_top and _plain(paragraph) == _plain(normalise(title))
        heading = bool(_HEADING_LINE.match(paragraph) or _BOLD_LINE.match(paragraph))
        blocks.append(Block(paragraph, not (in_contents or heading or repeats_title)))
        if not repeats_title and not heading:
            at_top = False
    return blocks


def _collapse(text: str) -> str:
    return re.sub(r"\s+", "", text)
