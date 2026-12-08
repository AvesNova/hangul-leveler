import pytest

from leveler.text import tags


@pytest.mark.parametrize(
    "tag, category",
    [
        ("NNG", "content"),
        ("NR", "content"),
        ("NP", "content"),
        ("XR", "content"),
        ("VV", "content"),
        ("VV-I", "content"),
        ("VA-I", "content"),
        ("MAG", "content"),
        ("MAJ", "content"),
        ("MM", "content"),
        ("IC", "content"),
        ("NNP", "proper"),  # the analyser makes it content unless the name is listed
        ("VX", "grammar"),
        ("VCP", "grammar"),
        ("VCN", "grammar"),
        ("JKS", "grammar"),
        ("JX", "grammar"),
        ("EC", "grammar"),
        ("EP", "grammar"),
        ("ETM", "grammar"),
        ("XSV", "grammar"),
        ("XSA-I", "grammar"),
        ("XSN", "grammar"),
        ("XPN", "grammar"),
        ("SN", "other"),
        ("SL", "content"),  # foreign script: counted, always unknown
        ("SH", "content"),  # hanja: counted, always unknown
        ("UN", "content"),
        ("SF", "other"),
        ("SW", "other"),
        ("W_URL", "other"),
        ("Z_CODA", "other"),
    ],
)
def test_category(tag, category):
    assert tags.category(tag) == category


@pytest.mark.parametrize("form", ["것", "수", "줄", "때문", "개", "명", "마리", "씨"])
def test_grammatical_bound_nouns(form):
    assert tags.category("NNB", form) == "grammar"


@pytest.mark.parametrize("form", ["킬로그램", "발짝", "움큼", "무렵"])
def test_other_bound_nouns_are_content(form):
    assert tags.category("NNB", form) == "content"


def test_jamo_runs_are_other_but_jamo_endings_stay_grammar():
    assert tags.category("SW", "ㅋㅋ") == "other" and tags.kind("SW", "ㅋㅋ") == "jamo"
    assert tags.category("NNG", "ㅠㅠ") == "other"
    assert tags.category("ETM", "ᆫ") == "grammar"
    assert tags.kind("SW", "♥") == "symbol" and tags.kind("SN", "3") == "number"
    assert tags.kind("SL", "TV") == "foreign" and tags.kind("SH", "學校") == "hanja"
    assert tags.kind("NNG", "학교") is None


def test_coarse_pos_merges_verbs_and_adjectives():
    assert tags.coarse_pos("VV") == tags.coarse_pos("VA-I") == tags.coarse_pos("VX") == "PRED"
    assert tags.coarse_pos("NNG") == tags.coarse_pos("NP") == tags.coarse_pos("NNB") == "NOUN"
    assert tags.coarse_pos("NNP") == "PROPER"
    assert tags.coarse_pos("JKS") is None


def test_topik_pos_covers_every_code_in_the_list():
    assert set(tags.TOPIK_POS) == set("명동부형의관고대수감보불")


def test_tappable_kind_covers_every_category_but_other():
    assert [tags.tappable_kind(c) for c in tags.CATEGORIES] == ["content", "grammar", "name", None]
    assert tags.tappable_kind("grammar", is_title=True) == "title"
    assert tags.TAPPABLE_KINDS == ("content", "grammar", "title", "name")
    assert {
        "양",
        "군",
        "씨",
        "님",
        "선생",
        "선생님",
        "형",
        "언니",
        "오빠",
        "누나",
        "양반",
    } == tags.TITLES
