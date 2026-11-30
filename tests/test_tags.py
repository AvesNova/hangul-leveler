import pytest

from leveler import tags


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
        ("NNP", "proper"),
        ("NNB", "grammar"),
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
        ("SL", "other"),
        ("SH", "other"),
        ("SF", "other"),
        ("SW", "other"),
        ("W_URL", "other"),
        ("Z_CODA", "other"),
        ("UN", "other"),
    ],
)
def test_category(tag, category):
    assert tags.category(tag) == category


def test_coarse_pos_merges_verbs_and_adjectives():
    assert tags.coarse_pos("VV") == tags.coarse_pos("VA-I") == tags.coarse_pos("VX") == "PRED"
    assert tags.coarse_pos("NNG") == tags.coarse_pos("NP") == tags.coarse_pos("NNB") == "NOUN"
    assert tags.coarse_pos("NNP") == "PROPER"
    assert tags.coarse_pos("JKS") is None


def test_topik_pos_covers_every_code_in_the_list():
    assert set(tags.TOPIK_POS) == set("명동부형의관고대수감보불")
