"""Book Markdown -> chapters -> blocks, with markup removed and non-prose marked.

A `book.md` holds `# title` chapter headings and blank-line-separated paragraphs. Some books
also carry leftovers of their source format: inline HTML (`<image src=".." />`, `<pagebreak />`,
`<img>`), a repeated chapter heading, bold section headings and a table of contents. Markup is
removed with a real HTML parser (`strip_markup`); `clean_markdown` is the one cleaning that epub
import and Markdown import both apply, and it turns every image into an image block, a
paragraph of its own: `![image](file name)`. Image files are not extracted.

Headings and tables of contents stay visible but are marked `scored=False`: they are excluded
from difficulty and from reading evidence, because they are not prose the learner reads or
guesses at. Image blocks are never scored, never rendered and never counted (`image=True`).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from leveler.text.names import normalise

_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\(([^)]*)\)")
_HTML_IMAGE = re.compile(r"<(?:image|img)\b[^>]*?\bsrc\s*=\s*[\"']([^\"']*)[\"'][^>]*>", re.I)
_IMAGE_BLOCK = re.compile(r"^!\[image\]\([^)]*\)$")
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
    """Remove HTML tags (and decode entities) with an HTML parser.

    Text that merely contains `<` (`<도윤>`, `3 < 5`) is not a tag and is kept."""
    return "".join(_parse(text).text)


def image_block(file_name: str) -> str:
    """The Markdown paragraph that stands for an image in `book.md`."""
    return f"![image]({file_name})"


def is_image_block(paragraph: str) -> bool:
    """Whether a paragraph is an image block."""
    return bool(_IMAGE_BLOCK.match(paragraph))


def clean_markdown(text: str) -> str:
    """The cleaning every imported text gets: images become image blocks (paragraphs of their
    own), other markup is stripped, entities are decoded, and the text is normalised (NFC,
    zero-width characters removed) with runs of blank lines collapsed."""

    def as_block(match: re.Match) -> str:
        return f"\n\n{image_block(match.group(1).strip())}\n\n"

    text = _MARKDOWN_IMAGE.sub(as_block, _HTML_IMAGE.sub(as_block, text))
    text = normalise(strip_markup(text))
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def markup_tag_names(text: str) -> list[str]:
    """The HTML tag names found in `text`; empty when it is clean."""
    return _parse(text).tag_names


@dataclass(frozen=True)
class Block:
    text: str
    scored: bool  # False: heading, table of contents or image
    image: bool = False  # an image block: never rendered, scored or counted


def split_chapters(source: str, fallback_title: str) -> list[tuple[str, str]]:
    """(title, body) per chapter. Splits on `# ` headings, or on `## ` when the book uses
    one `# ` title and `## ` chapters."""
    return split_preface_and_chapters(source, fallback_title)[1]


def split_preface_and_chapters(
    source: str, fallback_title: str
) -> tuple[str, list[tuple[str, str]]]:
    """What stands before the first chapter heading (no reader chapter: `split_chapters` leaves
    it out), and the chapters as `split_chapters` gives them."""
    headings = re.findall(r"^(#{1,2}) +(.+)$", source, flags=re.MULTILINE)
    main_headings = sum(level == "#" for level, _ in headings)
    level = "##" if main_headings <= 1 and any(h == "##" for h, _ in headings) else "#"
    sections = re.split(rf"^{level} +(.+)$", source, flags=re.MULTILINE)
    if len(sections) == 1 and source.strip():
        return "", [(fallback_title, source)]
    return sections[0], list(zip(sections[1::2], sections[2::2], strict=True))


def _plain(paragraph: str) -> str:
    return re.sub(r"^[#*\s]+|[*\s]+$", "", paragraph)


def section_version(title: str, paragraphs: list[str]) -> str:
    """Identifies the text of a section: its title and its paragraphs as `split_blocks` gives
    them, image blocks left out.

    Everything stored about a place in a section is stored under this id: a word id is a
    paragraph number and an offset in it, a page is a range of its whitespace groups. The id
    depends on the text alone, so bookmarks, marks and popup meanings stay with their section
    when the analysis of the text changes (a new name, a corrected lemma, a lexicon update)."""
    return hashlib.sha256(json.dumps([title, paragraphs]).encode()).hexdigest()[:16]


def book_title(slug: str) -> str:
    """The title a book is shown with, from its slug; also the title of a chapter that has no
    heading."""
    return slug.replace("-", " ").title()


def reader_chapters(book_path: Path) -> list[tuple[str, str]]:
    """(title, body) of each chapter of the book at `book_path`, as the reader splits it."""
    return split_chapters(book_path.read_text(encoding="utf-8"), book_title(book_path.parent.name))


def text_version(title: str, body: str) -> str:
    """`section_version` of a chapter's title and body."""
    paragraphs = [block.text for block in split_blocks(body, title) if not block.image]
    return section_version(title, paragraphs)


def split_blocks(body: str, title: str) -> list[Block]:
    """The paragraphs of a chapter body, markup removed, empty ones dropped.

    Text is normalised here (NFC, zero-width removed), once, so that the rendered paragraph,
    the analysed offsets and the stored page contexts all index the same string.

    Image blocks (`![image](...)`) are returned with `image=True`; consumers that show or count
    text skip them. Inline Markdown images inside prose are dropped.

    Not scored: `#` headings, bold-only lines, the chapter title repeated at the top of the
    body, and everything from a contents marker (`**[목차]**`, `목차`) to the chapter's end."""
    paragraphs = [p.strip() for p in re.split(r"\n[ \t]*\n", normalise(strip_markup(body)))]
    blocks: list[Block] = []
    in_contents = False
    at_top = True
    for paragraph in paragraphs:
        if is_image_block(paragraph):
            blocks.append(Block(paragraph, scored=False, image=True))
            continue
        paragraph = _MARKDOWN_IMAGE.sub("", paragraph).strip()
        if _collapse(paragraph) == "":
            continue
        paragraph = "\n".join(line.rstrip() for line in paragraph.splitlines())
        if _CONTENTS_MARKER.match(_plain(paragraph)):
            in_contents = True
        repeats_title = at_top and _plain(paragraph) == _plain(normalise(title))
        heading = bool(_HEADING_LINE.match(paragraph) or _BOLD_LINE.match(paragraph))
        blocks.append(Block(paragraph, not (in_contents or heading or repeats_title)))
        if not repeats_title and not heading:
            at_top = False
    return blocks


PAGE_GROUP = re.compile(r"\S+")


def page_group_count(body: str, title: str) -> int:
    """How many page groups a chapter has: whitespace-separated runs of its blocks that are
    not images, numbered through the chapter as the reader pages it (a page is groups
    [start, end)). Its length in eojeol, as the reader counts it."""
    return sum(
        len(PAGE_GROUP.findall(block.text))
        for block in split_blocks(body, title)
        if not block.image
    )


def _collapse(text: str) -> str:
    return re.sub(r"\s+", "", text)
