"""Adding a book (`intake.add_book` and `leveler books add | status`): what is stored, the
status returned, and every refusal. Invented text only; no model is called."""

import json

import pytest

from epub_files import PAGE, make_epub
from glossary_runs import write_active_run
from leveler.books import intake
from leveler.books.chapters import (
    FOUND_BY_HEADING,
    FOUND_BY_NUMBER,
    FOUND_BY_PARAGRAPH,
    LONGEST_CHAPTER,
    SMALLEST_NUMBERED_PIECE,
)
from leveler.books.footnote_numbers import without_footnote_numbers
from leveler.books.glossary.store import sha256_text
from leveler.books.intake import (
    BOOK_RECORD_FILE,
    BookRefused,
    Languages,
    Refusal,
    add_book,
    read_book_record,
)
from leveler.books.quality_check import MAX_UNMATCHED_SHARE, check_quality
from leveler.cli import main
from leveler.preparation.books import AS_WRITTEN, RETOLD, BookChoice, read_choice
from leveler.text.analyser import READER_MODEL
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

KOREAN = Languages(book="ko", reading="ko", explaining="en")


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def refused(reason: Refusal, books, *args, **kwargs) -> BookRefused:
    """The refusal of a call of `add_book`, after checking that nothing was written."""
    before = sorted(books.glob("*")) if books.exists() else []
    with pytest.raises(BookRefused) as caught:
        add_book(*args, **kwargs)
    assert caught.value.reason == reason, str(caught.value)
    assert (sorted(books.glob("*")) if books.exists() else []) == before
    return caught.value


def test_adding_an_epub_stores_the_text_the_original_and_the_record(tmp_path, lexicon, monkeypatch):
    asked = []
    shared = intake.shared_analyser
    monkeypatch.setattr(
        intake, "shared_analyser", lambda model: asked.append(model) or shared(model)
    )
    books = tmp_path / "books"
    source = make_epub(tmp_path / "A Test Book (2).epub")
    added = add_book(source, books, KOREAN, lexicon, RETOLD)

    assert added.slug == "a-test-book-2" and added.path == books / "a-test-book-2" / "book.md"
    text = added.path.read_text(encoding="utf-8")
    assert text == (
        "# 첫째 장\n\n철수는 學교에 갔다.\n\n그리고 집에 돌아왔다.\n\n**소제목**\n\n끝.\n\n"
        "# 둘째 장\n\n줄 하나\n줄 둘\n"
    )
    assert (added.path.parent / "book.epub").read_bytes() == source.read_bytes()
    assert sorted(path.name for path in books.iterdir()) == ["a-test-book-2"]  # nothing half-made
    # the owner's choice: how it is read, given; wanted, so its preparation starts
    assert read_choice(added.path.parent) == BookChoice(RETOLD, wanted=True)
    with pytest.raises(ValueError, match="unknown reading"):
        add_book(source, tmp_path / "other", KOREAN, lexicon, "skimmed")

    record = added.record
    assert record == read_book_record(added.path.parent)
    assert record.title == "시험 책" and record.languages == KOREAN
    assert record.text_sha256 == sha256_text(normalise(text))
    assert (record.source_file, record.footnotes, record.same_text_as) == ("book.epub", 0, ())
    assert [(c.title, c.eojeol, c.found_by) for c in record.chapters] == [
        ("첫째 장", 8, FOUND_BY_HEADING),  # as the reader pages it: the bold line is counted
        ("둘째 장", 4, FOUND_BY_HEADING),
    ]
    assert record.eojeol == 12
    # the quality check: made with the reader's analyser, stored, and passed
    assert asked == [READER_MODEL]
    assert record.quality["content_tokens"] > 0 and record.quality["problems"] == []
    assert record.quality["limits"]["max_unmatched_share"] == MAX_UNMATCHED_SHARE
    stored = json.loads((added.path.parent / BOOK_RECORD_FILE).read_text(encoding="utf-8"))
    assert stored["languages"] == {"book": "ko", "reading": "ko", "explaining": "en"}
    assert stored["eojeol"] == 12 and len(stored["chapters"]) == 2


def test_footnote_numbers_on_words_of_a_text_without_markup_are_taken_out():
    text = ["코로나19 때 루서델1에 갔다. 도윤2은 웃었다.", "벨리니3를 본 고2 학생."]
    assert without_footnote_numbers(text) == (
        ["코로나19 때 루서델에 갔다. 도윤은 웃었다.", "벨리니를 본 고2 학생."],
        3,
    )
    for ordinary in (
        ["루서델1에 갔다.", "도윤2은 웃었다."],  # two may be chance
        ["제1조 가.", "제2조 나.", "제3조 다."],  # one word, counted
        ["코로나19 때 고3이었다."],
        ["루서델1에 갔다. 도윤2은 웃었다. 고3 학생이 벨리니3를 보았다."],  # which is the third?
    ):
        assert without_footnote_numbers(ordinary) == (ordinary, 0)


def test_footnote_numbers_are_counted_and_other_numbers_listed_when_a_book_is_added(
    tmp_path, lexicon
):
    source = tmp_path / "story.md"
    source.write_text(
        "# 장\n\n아이1가 학교2에 갔다. 친구3를 보았다.\n\n코로나19였다.\n", encoding="utf-8"
    )
    added = add_book(source, tmp_path / "books", KOREAN, lexicon, RETOLD)
    text = added.path.read_text(encoding="utf-8")
    assert text == "# 장\n\n아이가 학교에 갔다. 친구를 보았다.\n\n코로나19였다.\n"
    assert added.record.footnotes == 3
    assert added.record.quality["numbered_words"] == [["코로나19", 1]]


def test_footnotes_go_to_notes_and_are_counted(tmp_path, lexicon):
    documents = {
        "OEBPS/Text/one.xhtml": PAGE.format(
            '<h1>첫째 장</h1><p>루서델<a href="#f1" id="n1">1</a>에 갔다.</p>'
            '<p class="note"><a href="#n1" id="f1">1</a> 루서델: 수도.</p>'
        ),
    }
    added = add_book(
        make_epub(tmp_path / "notes.epub", documents=documents), tmp_path, KOREAN, lexicon, RETOLD
    )
    assert added.record.footnotes == 1
    assert (added.path.parent / "notes.md").read_text(encoding="utf-8").startswith("# 첫째 장\n\n")
    assert "수도" not in added.path.read_text(encoding="utf-8")


def test_a_markdown_file_is_cleaned_and_its_chapters_found(tmp_path, lexicon):
    long = " ".join(["갔다"] * SMALLEST_NUMBERED_PIECE)
    source = write(
        tmp_path / "old" / "책.md",
        '<image src="cover-1" width="1" /> \n\n# 1부\n\n1\n\n'
        f"그는 학교에 갔다.<pagebreak />\n\n{long}\n\n2\n\n{long}\n\n"
        '<image src="pic-2" width="1" />\n\n그는 집에 갔다.\n',
    )
    books = tmp_path / "books"
    added = add_book(source, books, KOREAN, lexicon, RETOLD)
    # no ASCII word in the file's name: the slug is made from the text
    assert added.slug == f"book-{added.record.text_sha256.removeprefix('sha256:')[:8]}"
    assert added.path.read_text(encoding="utf-8") == (
        f"# 1부 – 1\n\n![image](cover-1)\n\n그는 학교에 갔다.\n\n{long}\n\n"
        f"# 1부 – 2\n\n{long}\n\n![image](pic-2)\n\n그는 집에 갔다.\n"
    )
    assert [c.found_by for c in added.record.chapters] == [FOUND_BY_NUMBER, FOUND_BY_NUMBER]
    assert (added.path.parent / "source.md").read_text(encoding="utf-8").startswith("<image")
    assert added.record.source_file == "source.md" and added.record.title == "책"


def test_a_book_without_chapter_headings_is_cut_and_not_refused(tmp_path, lexicon):
    paragraphs = ["아이가 학교에 갔다. " * 20 for _ in range(LONGEST_CHAPTER // 60 + 20)]
    source = write(tmp_path / "plain.md", "머리말이다.\n\n" + "\n\n".join(paragraphs) + "\n")
    added = add_book(source, tmp_path / "books", KOREAN, lexicon, RETOLD)
    chapters = added.record.chapters
    assert len(chapters) >= 3 and chapters[0].title == "plain – 1"
    assert [c.found_by for c in chapters][:2] == [FOUND_BY_HEADING, FOUND_BY_PARAGRAPH]
    assert max(c.eojeol for c in chapters) <= LONGEST_CHAPTER
    assert sum(c.eojeol for c in chapters) == 1 + 60 * len(paragraphs)


def test_text_before_the_first_heading_is_kept_as_a_chapter(tmp_path, lexicon):
    source = write(
        tmp_path / "collection.md",
        "# 모음\n\n엮은이의 말이다.\n\n## 첫 이야기\n\n아이가 학교에 갔다.\n### 낮\n"
        "밥을 먹었다.\n\n## 둘째 이야기\n\n아침이다.\n",
    )
    added = add_book(source, tmp_path / "books", KOREAN, lexicon, RETOLD)
    assert added.record.title == "모음"
    assert [c.title for c in added.record.chapters] == ["모음", "첫 이야기", "둘째 이야기"]
    stored = added.path.read_text(encoding="utf-8")
    assert stored.startswith("# 모음\n\n엮은이의 말이다.\n\n# 첫 이야기\n")
    # a heading below the chapters' level is a bold line, on a line of its own
    assert "아이가 학교에 갔다.\n\n**낮**\n\n밥을 먹었다.\n\n# 둘째 이야기" in stored


def test_every_refusal_has_its_reason_and_writes_nothing(tmp_path, lexicon, monkeypatch):
    books = tmp_path / "books"
    good = make_epub(tmp_path / "good.epub")

    error = refused(
        Refusal.UNSUPPORTED_LANGUAGES,
        books,
        good,
        books,
        Languages("ko", "ko", "ko"),
        lexicon,
        RETOLD,
    )
    assert "supported: book ko, reading ko, explaining en" in str(error)
    refused(
        Refusal.UNSUPPORTED_LANGUAGES,
        books,
        good,
        books,
        Languages("ja", "ja", "en"),
        lexicon,
        RETOLD,
    )

    text_file = write(tmp_path / "series.txt", "민지가 학교에 갔다.\n")
    refused(Refusal.UNSUPPORTED_FILE, books, text_file, books, KOREAN, lexicon, RETOLD)
    refused(
        Refusal.UNREADABLE_FILE, books, tmp_path / "missing.epub", books, KOREAN, lexicon, RETOLD
    )
    not_an_epub = write(tmp_path / "broken.epub", "plain text")
    refused(Refusal.UNREADABLE_FILE, books, not_an_epub, books, KOREAN, lexicon, RETOLD)
    not_text = tmp_path / "bytes.md"
    not_text.write_bytes(b"\xff\xfe\x00\x01")
    refused(Refusal.UNREADABLE_FILE, books, not_text, books, KOREAN, lexicon, RETOLD)

    locked = make_epub(
        tmp_path / "locked.epub", encryption="http://www.w3.org/2001/04/xmlenc#aes128-cbc"
    )
    refused(Refusal.COPY_PROTECTED, books, locked, books, KOREAN, lexicon, RETOLD)

    pictures = make_epub(
        tmp_path / "pictures.epub", documents={"OEBPS/cover.xhtml": PAGE.format("<img/>")}
    )
    refused(Refusal.NO_TEXT, books, pictures, books, KOREAN, lexicon, RETOLD)
    headings_only = write(tmp_path / "empty.md", "# 장\n\n![image](a.png)\n\n# 둘째 장\n")
    refused(Refusal.NO_TEXT, books, headings_only, books, KOREAN, lexicon, RETOLD)
    symbols = write(tmp_path / "symbols.md", "# 장\n\n!!! ??? ...\n")
    refused(Refusal.NO_TEXT, books, symbols, books, KOREAN, lexicon, RETOLD)

    english = write(tmp_path / "english.md", "# One\n\n" + "The cat sat on the mat. " * 200)
    error = refused(Refusal.NOT_THE_BOOK_LANGUAGE, books, english, books, KOREAN, lexicon, RETOLD)
    assert "Latin-script" in str(error)

    refused(Refusal.INVALID_SLUG, books, good, books, KOREAN, lexicon, RETOLD, slug="Two Words")

    # markup the cleaning did not remove (here: the cleaning is switched off)
    dirty = write(tmp_path / "dirty.md", "# 장\n\n그는 학교에 갔다.<pagebreak />\n")
    with monkeypatch.context() as patched:
        patched.setattr(intake, "clean_markdown", lambda text: text)
        error = refused(Refusal.MARKUP_LEFT, books, dirty, books, KOREAN, lexicon, RETOLD)
    assert "<pagebreak> x1" in str(error)


def test_the_same_text_again_is_refused_and_added_as_a_separate_copy_when_asked(tmp_path, lexicon):
    books = tmp_path / "books"
    first = add_book(make_epub(tmp_path / "book.epub"), books, KOREAN, lexicon, RETOLD)
    assert first.slug == "book"
    again = make_epub(tmp_path / "another-name.epub")
    error = refused(Refusal.SAME_TEXT, books, again, books, KOREAN, lexicon, RETOLD)
    assert error.same_text_as == ("book",) and "already the text of book" in str(error)
    refused(
        Refusal.SLUG_TAKEN,
        books,
        again,
        books,
        KOREAN,
        lexicon,
        RETOLD,
        slug="book",
        separate_copy=True,
    )

    copy = add_book(again, books, KOREAN, lexicon, RETOLD, separate_copy=True)
    assert copy.slug == "another-name" and copy.record.same_text_as == ("book",)
    assert copy.record.text_sha256 == first.record.text_sha256
    # a file of the same name: a number after the slug, never the other book's folder
    third = add_book(
        make_epub(tmp_path / "book.epub"), books, KOREAN, lexicon, RETOLD, separate_copy=True
    )
    assert third.slug == "book-2" and third.record.same_text_as == ("another-name", "book")
    # a retold book is no source book: it is not compared
    retold = write(books / "book-rewrite" / "book.md", first.path.read_text(encoding="utf-8"))
    (retold.parent / "rewrite.json").write_text('{"source_book": "book"}', encoding="utf-8")
    assert intake.books_with_text(books, first.record.text_sha256) == (
        "another-name",
        "book",
        "book-2",
    )


def test_the_quality_check_judges_markup_latin_script_and_a_gross_unmatched_share(lexicon):
    from leveler.text.analyser import shared_analyser

    resolver = Resolver(shared_analyser(READER_MODEL), lexicon)
    clean = check_quality("# 장\n\n" + "아이가 학교에 갔다. " * 200, resolver)
    assert clean.problems == [] and clean.content_tokens >= 400
    # names are unmatched before a term list exists: counted, stored, and not a problem
    text = "루미나크가 학교에 갔다. 아이가 집에 갔다. 친구가 밥을 먹었다. "
    names = check_quality("# 장\n\n" + text * 100, resolver)
    assert 0 < names.unmatched_share <= MAX_UNMATCHED_SHARE and names.problems == []
    assert names.to_json()["top_unmatched"][0][0] == "루미나크"
    garbage = check_quality("# 장\n\n" + "뷁뷁이 쀍쀍을 뚫뚫했다. " * 200, resolver)
    assert [kind for kind, _ in garbage.problems] == ["unmatched"]
    marked = check_quality('# 장\n\n그는 학교에 갔다.<image src="a" />\n', resolver)
    assert [kind for kind, _ in marked.problems] == ["markup"]
    assert marked.to_json()["problems"] == ["HTML markup left in the text: <image> x1"]


def test_a_record_that_is_missing_or_malformed_raises(tmp_path):
    with pytest.raises(ValueError, match="has no book.json"):
        read_book_record(tmp_path)
    (tmp_path / BOOK_RECORD_FILE).write_text('{"title": "책"}', encoding="utf-8")
    with pytest.raises(ValueError, match="is not a book record"):
        read_book_record(tmp_path)


def test_cli_add_and_status(tmp_path, lexicon_path, capsys):
    books = tmp_path / "books"
    source = make_epub(tmp_path / "download.epub")
    common = ["--books-dir", str(books)]
    languages = ["--book-language", "ko", "--reading-language", "ko", "--explaining-language", "en"]
    lexicon_options = ["--lexicon", str(lexicon_path), "--data-dir", str(tmp_path)]
    with pytest.raises(SystemExit):  # the languages are inputs: there is no default
        main(["books", "add", str(source), *common, "--reading", "retold", *lexicon_options])
    capsys.readouterr()
    with pytest.raises(SystemExit):  # so is how the book is read
        main(["books", "add", str(source), *common, *languages, *lexicon_options])
    common = [*common, "--reading", "as_written"]
    capsys.readouterr()
    main(["books", "add", str(source), "--slug", "new-book", *common, *languages, *lexicon_options])
    out = capsys.readouterr().out
    assert f"added -> {books / 'new-book' / 'book.md'}" in out
    assert "new-book: 시험 책" in out and "2 chapters, 12 eojeol (found by: heading x2)" in out
    assert "languages: book ko, reading ko, explaining en" in out and "passed" in out

    with pytest.raises(SystemExit, match=r"not added \(same text already added\): .*new-book"):
        main(["books", "add", str(source), *common, *languages, *lexicon_options])
    with pytest.raises(SystemExit, match=r"not added \(unsupported languages\)"):
        other = ["--book-language", "en", "--reading-language", "en"]
        other += ["--explaining-language", "ko"]
        main(["books", "add", str(source), *common, *other, *lexicon_options])
    main(["books", "add", str(source), "--separate-copy", *common, *languages, *lexicon_options])
    assert "a separate copy of the text of: new-book" in capsys.readouterr().out

    common = ["--books-dir", str(books)]
    main(["books", "status", "new-book", *common])
    out = capsys.readouterr().out
    assert "new-book: 시험 책" in out and "term list: none yet" in out
    assert "read as_written; wanted: yes" in out
    main(["books", "wanted", "new-book", "no", *common])
    assert read_choice(books / "new-book") == BookChoice(AS_WRITTEN, wanted=False)
    capsys.readouterr()
    write_active_run(books / "new-book" / "book.md", ["철수"], through_chapter=0)
    main(["books", "status", "new-book", *common])
    assert "accepted through chapter 0 of chapters 0 to 1" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="does not exist"):
        main(["books", "status", "no-such-book", *common])
    (books / "old-book").mkdir()
    (books / "old-book" / "book.md").write_text("# 장\n\n끝.\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="has no book.json"):
        main(["books", "status", "old-book", *common])
