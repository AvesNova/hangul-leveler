"""Finding a book's chapters at intake: number paragraphs under a part heading, and stretches
too long to be a chapter. Invented text only."""

from leveler.books.chapters import (
    CUT_TARGET,
    FOUND_BY_HEADING,
    FOUND_BY_NUMBER,
    FOUND_BY_PARAGRAPH,
    FOUND_BY_SCENE_BREAK,
    LONGEST_CHAPTER,
    SMALLEST_NUMBERED_PIECE,
    FoundChapter,
    chapters_markdown,
    find_chapters,
    paragraph_eojeol,
)

IMAGE = "![image](part.jpg)"


def prose(eojeol: int, word: str = "갔다") -> str:
    return " ".join([word] * eojeol)


def summary(chapters: list[FoundChapter]) -> list[tuple[str, int, str]]:
    return [(chapter.title, chapter.eojeol, chapter.found_by) for chapter in chapters]


def test_eojeol_are_counted_in_text_only():
    assert paragraph_eojeol("민지가 학교에 갔다.") == 3
    assert paragraph_eojeol(IMAGE) == paragraph_eojeol("* * *") == paragraph_eojeol("☆") == 0
    assert paragraph_eojeol("**소제목**") == 1 and paragraph_eojeol("## 소제목") == 0


def test_number_paragraphs_under_a_part_heading_become_chapters():
    long = SMALLEST_NUMBERED_PIECE
    parts = [
        FoundChapter("머리말", [prose(40)]),
        FoundChapter("1부", [IMAGE, "1", prose(long), "2", prose(long + 100), "* * *", prose(9)]),
        # numbered straight through the parts: one number continues the count of the part before
        FoundChapter("2부", ["3", prose(long)]),
        FoundChapter("맺음말", [prose(30)]),
    ]
    found = find_chapters(parts)
    assert summary(found) == [
        ("머리말", 40, FOUND_BY_HEADING),
        ("1부 – 1", long, FOUND_BY_NUMBER),
        ("1부 – 2", long + 109, FOUND_BY_NUMBER),
        ("2부 – 3", long, FOUND_BY_NUMBER),
        ("맺음말", 30, FOUND_BY_HEADING),
    ]
    # the part's heading is gone and the image under it opens its first chapter
    assert found[1].paragraphs[0] == IMAGE
    assert chapters_markdown(found).startswith(
        f"# 머리말\n\n{prose(40)}\n\n# 1부 – 1\n\n{IMAGE}\n\n"
    )
    assert "\n\n1\n\n" not in chapters_markdown(found)


def test_another_number_style_counts_from_one_in_every_part():
    long = SMALLEST_NUMBERED_PIECE
    parts = [
        FoundChapter("첫째 날", ["-1-", prose(long), "-2-", prose(long)]),
        FoundChapter("둘째 날", ["-1-", prose(long), "-2-", prose(long), "-3-", prose(long)]),
    ]
    assert [chapter.title for chapter in find_chapters(parts)] == [
        "첫째 날 – 1",
        "첫째 날 – 2",
        "둘째 날 – 1",
        "둘째 날 – 2",
        "둘째 날 – 3",
    ]


def test_numbers_that_are_no_chapters_are_left_as_text():
    long = SMALLEST_NUMBERED_PIECE
    cases = {
        "small numbered pieces of one story": ["1", prose(80), "2", prose(120), "3", prose(60)],
        "text before the first number": [prose(20), "1", prose(long), "2", prose(long)],
        "a single number": ["1", prose(long)],
        "numbers that do not count upwards": ["1", prose(long), "5", prose(long)],
        "a number in a sentence": ["1 더하기 1", prose(long), "2", prose(long)],
    }
    for why, paragraphs in cases.items():
        (chapter,) = find_chapters([FoundChapter("이야기", list(paragraphs))])
        assert (chapter.title, chapter.found_by) == ("이야기", FOUND_BY_HEADING), why
        assert chapter.paragraphs == paragraphs, why
    # a number out of count inside a numbered part stays in its chapter's text
    parts = [FoundChapter("1부", ["1", prose(long), "7", prose(long), "2", prose(long)])]
    first, second = find_chapters(parts)
    assert first.paragraphs == [prose(long), "7", prose(long)] and second.title == "1부 – 2"


def test_a_stretch_too_long_for_a_chapter_is_cut_at_scene_breaks():
    """A book under one heading, 13,000 eojeol in paragraphs of 100: three pieces of about a
    third each. A scene break lies near the first cut point and none near the second."""
    paragraphs = [prose(100) for _ in range(130)]
    paragraphs.insert(45, "* * *")  # after 4,500 eojeol: within half a piece of 4,333
    paragraphs.insert(10, "☆ ☆ ☆")  # after 1,000 eojeol: too far from any cut point
    whole = FoundChapter("긴 책", paragraphs)
    assert whole.eojeol == 13_000 > LONGEST_CHAPTER and round(13_000 / CUT_TARGET) == 3
    found = find_chapters([whole])
    assert summary(found) == [
        ("긴 책 – 1", 4_500, FOUND_BY_HEADING),
        ("긴 책 – 2", 4_200, FOUND_BY_SCENE_BREAK),
        ("긴 책 – 3", 4_300, FOUND_BY_PARAGRAPH),
    ]
    assert "☆ ☆ ☆" in found[0].paragraphs  # a scene break that is no cut stays in the text
    assert all("* * *" not in chapter.paragraphs for chapter in found)  # the cut stands for it
    kept = [p for chapter in found for p in chapter.paragraphs]
    assert kept == [p for p in paragraphs if p != "* * *"]  # nothing else is lost or moved


def test_a_chapter_of_ordinary_length_and_one_paragraph_are_never_cut():
    chapter = FoundChapter("장", [prose(100) for _ in range(LONGEST_CHAPTER // 100)])
    assert find_chapters([chapter]) == [chapter]
    one_paragraph = FoundChapter("장", [prose(LONGEST_CHAPTER + 1)])
    assert find_chapters([one_paragraph]) == [one_paragraph]


def test_a_part_without_numbers_is_cut_and_a_numbered_long_chapter_too():
    long = LONGEST_CHAPTER + 2_000
    numbered = FoundChapter(
        "1부", ["1", *[prose(100) for _ in range(long // 100)], "2", prose(600)]
    )
    found = find_chapters([numbered])
    assert [chapter.title for chapter in found[:2]] == ["1부 – 1 – 1", "1부 – 1 – 2"]
    assert found[0].found_by == FOUND_BY_NUMBER and found[1].found_by == FOUND_BY_PARAGRAPH
    assert found[-1].title == "1부 – 2" and sum(chapter.eojeol for chapter in found) == long + 600
