"""Markup removal and the split of a book into chapters and scored / unscored blocks."""

import unicodedata

from leveler.books.blocks import (
    clean_markdown,
    markup_tag_names,
    split_blocks,
    split_chapters,
    strip_markup,
)


def test_inline_markup_is_removed_by_a_parser():
    text = '그가 왔다.<image src="a.png" width="10" height="20" /> 그리고 <b>갔다</b>.<pagebreak />'
    assert strip_markup(text) == "그가 왔다. 그리고 갔다."
    assert markup_tag_names(text) == ["image", "b", "b", "pagebreak"]
    assert strip_markup("<img\nsrc='x'\n>끝") == "끝"  # a tag may span lines
    assert strip_markup("첫 줄<br>둘째 줄") == "첫 줄\n둘째 줄"
    assert strip_markup("A &amp; B") == "A & B"


def test_clean_markdown_turns_every_image_into_an_image_block_and_strips_other_markup():
    text = (
        '그가 왔다.<image src="a.png" width="1" />그리고 <b>갔다</b>.<pagebreak />\n![표지](b.png)'
    )
    assert (
        clean_markdown(text) == "그가 왔다.\n\n![image](a.png)\n\n그리고 갔다.\n\n![image](b.png)"
    )
    assert clean_markdown(clean_markdown(text)) == clean_markdown(text)


def test_image_blocks_are_never_scored_and_do_not_disturb_the_neighbouring_rules():
    body = "작가의 말\n\n![image](a.png)\n\n사람은 왜 꿈을 꿀까? ![표지](x.png)\n\n![image](b.png)"
    blocks = split_blocks(body, "작가의 말")
    assert [(b.text, b.scored, b.image) for b in blocks] == [
        ("작가의 말", False, False),  # the repeated title, even with an image after it
        ("![image](a.png)", False, True),
        ("사람은 왜 꿈을 꿀까?", True, False),  # an inline image is dropped from prose
        ("![image](b.png)", False, True),
    ]


def test_angle_brackets_that_are_not_tags_are_kept():
    text = "<달러구트의 꿈 백화점>을 읽었다. 3 < 5 이고 7 > 2 이다."
    assert strip_markup(text) == text
    assert markup_tag_names(text) == []


def test_script_and_style_content_is_dropped():
    assert strip_markup("앞<script>var x = 1;</script>뒤") == "앞뒤"


def test_split_chapters_by_heading_level():
    assert split_chapters("# 하나\n\n가\n\n# 둘\n\n나", "책") == [
        ("하나", "\n\n가\n\n"),
        ("둘", "\n\n나"),
    ]
    assert split_chapters("가나다", "책") == [("책", "가나다")]
    nested = "# 책\n\n## 첫째\n\n가\n\n## 둘째\n\n나"
    assert [title for title, _ in split_chapters(nested, "x")] == ["첫째", "둘째"]


def test_headings_and_contents_are_kept_but_not_scored():
    body = (
        '<image src="a" width="1" height="2" />\n\n'
        "<pagebreak />\n\n"
        "**[목차]**\n\n프롤로그. 시작\n\n1. 첫 번째 이야기\n\n"
        "<pagebreak />\n\n"
        "시작하는 글\n\n**소제목**\n\n그는 문을 열었다."
    )
    blocks = split_blocks(body, "처음으로")
    assert [(b.text, b.scored) for b in blocks] == [
        ("**[목차]**", False),
        ("프롤로그. 시작", False),
        ("1. 첫 번째 이야기", False),
        ("시작하는 글", False),  # still inside the contents: it runs to the chapter's end
        ("**소제목**", False),
        ("그는 문을 열었다.", False),
    ]


def test_chapter_without_contents_scores_its_prose():
    body = "작가의 말\n\n사람은 왜 꿈을 꿀까?\n\n## 소제목\n\n작가의 말"
    blocks = split_blocks(body, "작가의 말")
    assert [(b.text, b.scored) for b in blocks] == [
        ("작가의 말", False),  # the title repeated at the top
        ("사람은 왜 꿈을 꿀까?", True),
        ("## 소제목", False),
        ("작가의 말", True),  # the same words later are prose
    ]


def test_blocks_are_normalised_once_so_offsets_match_the_rendered_text():
    decomposed = unicodedata.normalize("NFD", "학교")
    blocks = split_blocks(f"집​에서 {decomposed}", "장")
    assert [block.text for block in blocks] == ["집에서 학교"]
