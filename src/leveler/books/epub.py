"""Read an epub and turn its text into the Markdown the reader and scorer use.

An epub is a zip archive. `META-INF/container.xml` names the package file (OPF); the OPF's
spine lists the chapter documents (XHTML) in reading order, and the table of contents (EPUB 3
`nav` document or EPUB 2 `toc.ncx`) gives them titles.

Output: one `# title` heading per chapter, then its paragraphs separated by blank lines.
Each image stays as an image block, a paragraph `![image](file name)` at its position (the image
files are not extracted). Ruby annotations, scripts, styles and leftover inline markup are
dropped; fonts and other resources are never read. Assumes the chapters are text: image-only
(scanned) books have nothing to convert.

Scene breaks: an empty paragraph between two text paragraphs becomes `* * *` (the reader and the
section planner treat a line of separators as a scene break), unless the document puts empty
paragraphs between more than `_SPACING_SHARE` of its paragraphs (then they are layout spacing).
Footnotes: a note reference is a link to an element of the same document that links back, a link
marked as one (`epub:type="noteref"`, `role="doc-noteref"`), or a number directly after a word that
links to a place in another document or is a raised link. The reference (its number) is removed
from the text, and the block holding the note, when it is in the same document, is taken out of the
chapter into `Chapter.notes` (written beside the book as `notes.md`).
"""

from __future__ import annotations

import posixpath
import re
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urldefrag

from bs4 import BeautifulSoup, PageElement, Tag, XMLParsedAsHTMLWarning

from leveler.books.blocks import clean_markdown, image_block, is_image_block

# Encryption methods that only obfuscate embedded fonts; anything else in encryption.xml is DRM.
_FONT_OBFUSCATION = {"http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC"}
_HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_BLOCKS = [*_HEADINGS, "p", "div", "li", "blockquote", "tr"]
_NOTE_HOLDERS = [*_BLOCKS, "aside"]
_LINE_BREAK = "\ue000"  # private-use marker: only <br> breaks a line, not source formatting
_MAX_DOCUMENT_BYTES = 20 * 1024 * 1024  # guards against zip bombs; real chapters are far smaller
SCENE_BREAK = "* * *"
_NOTE_NUMBER = re.compile(r"[\[(]?[0-9]{1,3}[\])]?")
_SPACING_SHARE = 1 / 3  # empty paragraphs between more of a document's paragraphs: spacing


UNREADABLE = "unreadable"  # not an epub, or damaged
COPY_PROTECTED = "copy protected"
NO_TEXT = "no text"


class EpubError(Exception):
    """The file is not an epub we can convert; `problem` says which way (`UNREADABLE`,
    `COPY_PROTECTED` or `NO_TEXT`), the message says it in words."""

    def __init__(self, message: str, problem: str = UNREADABLE):
        super().__init__(message)
        self.problem = problem


@dataclass
class Chapter:
    title: str
    paragraphs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # footnotes taken out of the text
    note_references: int = 0  # taken out of the text, those of `notes` and of notes elsewhere

    @property
    def characters(self) -> int:
        return sum(len(p) for p in self.paragraphs if not is_image_block(p))


@dataclass
class EpubBook:
    title: str
    chapters: list[Chapter]
    textless_documents: list[str]  # spine documents with no text, e.g. a cover page


def read_epub(path: Path) -> EpubBook:
    """Convert the epub at `path`; raise EpubError if it is not an epub, is DRM-protected,
    or contains no text."""
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as error:
        raise EpubError(f"{path.name} is not a readable epub: {error}") from None
    with archive:
        _refuse_drm(archive)
        package_path = _package_path(archive)
        package = _parse(archive, package_path, "xml")
        package_dir = posixpath.dirname(package_path)
        manifest = {item["id"]: item for item in package.find_all("item") if item.has_attr("id")}
        spine_ids = [
            ref["idref"]
            for ref in package.find_all("itemref")
            if ref.has_attr("idref") and ref.get("linear") != "no"
        ]
        toc_titles = _toc_titles(archive, package, manifest, package_dir)
        title_tag = package.find("dc:title")
        title = title_tag.get_text(strip=True) if title_tag else Path(path).stem

        chapters: list[Chapter] = []
        textless: list[str] = []
        for item_id in spine_ids:
            item = manifest.get(item_id)
            if item is None or "html" not in item.get("media-type", ""):
                continue
            document = _resolve(package_dir, item["href"])
            if document not in archive.namelist():
                continue
            added = _add_document(
                chapters, _parse(archive, document, "lxml"), toc_titles.get(document), title
            )
            if not added:
                textless.append(document)
    chapters = [chapter for chapter in chapters if chapter.paragraphs]
    if not chapters:
        raise EpubError(f"{path.name} contains no text (image-only book?)", NO_TEXT)
    return EpubBook(title, chapters, textless)


def notes_markdown(book: EpubBook) -> str | None:
    """The footnotes taken out of the text, under their chapters' headings; None if none."""
    parts = []
    for chapter in book.chapters:
        if chapter.notes:
            parts.append(f"# {chapter.title}")
            parts.extend(chapter.notes)
    return "\n\n".join(parts) + "\n" if parts else None


def _parse(archive: zipfile.ZipFile, name: str, parser: str) -> BeautifulSoup:
    if archive.getinfo(name).file_size > _MAX_DOCUMENT_BYTES:
        raise EpubError(f"{name} is implausibly large for a text document")
    with warnings.catch_warnings():
        # Chapter files are XHTML; the forgiving HTML parser is deliberate, so the warning is noise.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        return BeautifulSoup(archive.read(name), parser)


def _resolve(base_dir: str, href: str) -> str:
    return posixpath.normpath(posixpath.join(base_dir, unquote(urldefrag(href).url)))


def _refuse_drm(archive: zipfile.ZipFile) -> None:
    if "META-INF/encryption.xml" not in archive.namelist():
        return
    encryption = _parse(archive, "META-INF/encryption.xml", "xml")
    methods = {tag.get("Algorithm") for tag in encryption.find_all("EncryptionMethod")}
    if methods - _FONT_OBFUSCATION:
        raise EpubError("this epub is DRM-protected; its text cannot be read", COPY_PROTECTED)


def _package_path(archive: zipfile.ZipFile) -> str:
    try:
        container = _parse(archive, "META-INF/container.xml", "xml")
    except KeyError:
        raise EpubError("no META-INF/container.xml: not an epub") from None
    rootfile = container.find("rootfile")
    if rootfile is None or not rootfile.get("full-path"):
        raise EpubError("container.xml names no package file")
    return rootfile["full-path"]


def _toc_titles(archive, package, manifest, package_dir: str) -> dict[str, str]:
    """Map each chapter document to the first table-of-contents title that points at it."""
    titles: dict[str, str] = {}

    def add(base_dir: str, href: str, title: str) -> None:
        if title and href:
            titles.setdefault(_resolve(base_dir, href), title)

    for item in manifest.values():
        path = _resolve(package_dir, item["href"])
        if path not in archive.namelist():
            continue
        base_dir = posixpath.dirname(path)
        if "nav" in item.get("properties", "").split():  # EPUB 3
            nav = _parse(archive, path, "lxml")
            toc = nav.find("nav", attrs={"epub:type": "toc"}) or nav.find("nav")
            for link in toc.find_all("a") if toc else []:
                add(base_dir, link.get("href", ""), _collapse(link.get_text(" ")))
        elif item.get("media-type") == "application/x-dtbncx+xml":  # EPUB 2
            ncx = _parse(archive, path, "xml")
            for point in ncx.find_all("navPoint"):
                label, target = point.find("navLabel"), point.find("content")
                if label and target:
                    add(base_dir, target.get("src", ""), _collapse(label.get_text(" ")))
    return titles


def _mark_images(body: Tag) -> None:
    """Replace each `<img>` (or SVG `<image>`) by the text of its image block, so it flows
    through the same cleaning as the surrounding text; an image without a file is dropped."""
    for tag in body.find_all(["svg", "img", "image"]):
        if tag.name != "svg" and tag.find_parent("svg"):
            continue  # already replaced with its SVG
        source = tag.find(["img", "image"]) if tag.name == "svg" else tag
        name = ""
        if source is not None:
            name = source.get("src") or source.get("xlink:href") or source.get("href") or ""
        name = posixpath.basename(unquote(name)).strip()
        if name:
            tag.replace_with(f" {image_block(name)} ")
        else:
            tag.decompose()


def _add_document(
    chapters: list[Chapter], document: BeautifulSoup, toc_title: str | None, book_title: str
) -> bool:
    """Append one chapter document's text to `chapters`; return False if it has no text."""
    body = document.body or document
    for tag in body.find_all(["rt", "rp", "script", "style", "pagebreak"]):
        tag.decompose()
    notes, references = _take_notes(body)
    _mark_images(body)
    for line_break in body.find_all("br"):
        line_break.replace_with(_LINE_BREAK)
    blocks = [b for b in body.find_all(_BLOCKS) if b.find(_BLOCKS) is None] or [body]
    texts = _with_scene_breaks([(block, _block_paragraphs(block) or [None]) for block in blocks])
    added = _add_texts(chapters, texts, toc_title, book_title)
    if references:
        chapter = _current(chapters, book_title)
        chapter.notes.extend(notes)
        chapter.note_references += references
    return added


def _add_texts(
    chapters: list[Chapter], texts: list[tuple[Tag, str]], toc_title: str | None, book_title: str
) -> bool:
    """Append one document's (block, paragraph) pairs to `chapters`; False if it has no text."""
    if not any(not is_image_block(text) for _, text in texts):
        if toc_title:  # a title page (a part's, say): its contents entry starts a chapter
            chapters.append(Chapter(toc_title, [text for _, text in texts]))
            return True
        if not chapters:
            return False  # a cover page
        for _, text in texts:
            chapters[-1].paragraphs.append(text)
        return bool(texts)

    # The document's own top-level headings start chapters; deeper headings become bold lines.
    levels = [_heading_level(block) for block, text in texts if _heading_level(block)]
    top_level = min(levels, default=None)
    if toc_title and (_heading_level(texts[0][0]) != top_level or top_level is None):
        chapters.append(Chapter(toc_title))
    for block, text in texts:
        level = _heading_level(block)
        if is_image_block(text):
            _current(chapters, book_title).paragraphs.append(text)
        elif level is not None and level == top_level:
            chapters.append(Chapter(_collapse(text)))
        elif level is not None:
            _current(chapters, book_title).paragraphs.append(f"**{_collapse(text)}**")
        else:
            _current(chapters, book_title).paragraphs.append(text)
    return True


def _take_notes(body: Tag) -> tuple[list[str], int]:
    """Remove the footnotes of one document: each reference link and, when it is in this document,
    the block holding its note. Returns the notes' texts, in document order, and the number of
    references."""
    by_id = {tag["id"]: tag for tag in body.find_all(id=True)}
    notes, references = [], 0
    for reference in body.find_all("a", href=True):
        if reference.decomposed:
            continue  # the link back inside a note already taken out
        target = by_id.get(reference["href"][1:]) if reference["href"].startswith("#") else None
        if target is not None and target.decomposed:
            target = None  # a second reference to a note already taken out
        back = target.get("href", "") if target is not None and target.name == "a" else ""
        links_back = bool(reference.get("id")) and back == f"#{reference['id']}"
        if not links_back and not _is_note_reference(reference):
            continue
        holder = None
        if target is not None:
            holder = target if target.name in _NOTE_HOLDERS else target.find_parent(_BLOCKS)
        if holder is not None and _is_inside(reference, holder):
            holder = None
        if links_back and holder is None:
            continue  # this is the note's own link back: its reference comes first
        if holder is not None:
            notes.append(_collapse(holder.get_text(" ")))
            holder.decompose()
        reference.decompose()
        references += 1
    return notes, references


def _is_inside(node: PageElement, holder: Tag) -> bool:
    return any(parent is holder for parent in node.parents)


def _is_note_reference(link: Tag) -> bool:
    """Whether a link is a note reference by itself, whatever it links to (module docstring)."""
    if "noteref" in link.get("epub:type", "").split() or link.get("role") == "doc-noteref":
        return True
    if not _NOTE_NUMBER.fullmatch(link.get_text(strip=True)):
        return False
    before = link.find_previous(string=True)
    block = link.find_parent(_BLOCKS)
    if before is None or block is None or not _is_inside(before, block):
        return False
    if not before[-1:].strip():
        return False  # not directly after a word: a numbered list, a contents page
    document, place = urldefrag(link["href"])
    raised = link.find_parent("sup") is not None or link.find("sup") is not None
    return raised or bool(document and place)


def _with_scene_breaks(blocks: list[tuple[Tag, list[str | None]]]) -> list[tuple[Tag, str]]:
    """(block, paragraph) pairs; an empty block (paragraphs [None]) between two text paragraphs
    becomes one scene break, others are dropped; none count when they are layout spacing."""
    flat = [(block, text) for block, texts in blocks for text in texts]

    def is_text(index: int) -> bool:
        block, text = flat[index]
        return text is not None and not is_image_block(text) and _heading_level(block) is None

    texts = [i for i in range(len(flat)) if flat[i][1] is not None]
    between = [
        (before, after)
        for before, after in zip(texts, texts[1:], strict=False)
        if after - before > 1 and is_text(before) and is_text(after)
    ]
    text_pairs = sum(is_text(a) and is_text(b) for a, b in zip(texts, texts[1:], strict=False))
    if text_pairs and len(between) > _SPACING_SHARE * text_pairs:
        between = []
    breaks = {before for before, _ in between}
    result = []
    for index in texts:
        result.append(flat[index])
        if index in breaks:
            result.append((flat[index][0], SCENE_BREAK))
    return result


def _current(chapters: list[Chapter], book_title: str) -> Chapter:
    if not chapters:
        chapters.append(Chapter(book_title))
    return chapters[-1]


def _heading_level(block: Tag) -> int | None:
    return int(block.name[1]) if block.name in _HEADINGS else None


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _block_paragraphs(block: Tag) -> list[str]:
    """Paragraphs of one block: <br> lines kept, other whitespace collapsed, markup cleaned
    (`clean_markdown`); an image inside the block is a paragraph of its own, in position."""
    separator = " " if block.name in _HEADINGS else ""
    lines = (_collapse(line) for line in block.get_text(separator).split(_LINE_BREAK))
    text = clean_markdown("\n".join(line for line in lines if line))
    # escaped markup that survived as literal text (&lt;image .../&gt;) was cleaned too
    return [p.strip() for p in re.split(r"\n[ \t]*\n", text) if p.strip()]
