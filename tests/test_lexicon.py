from leveler.text.analyser import Morph, units_from_morphs
from leveler.text.lexicon.build import build_rows, write_table
from leveler.text.lexicon.sources import (
    Record,
    default_paths,
    default_priority,
    import_rank_word,
    import_topik,
    kimchi_from_master,
    normalise_headword,
)
from leveler.text.lexicon.table import Lexicon


def test_normalise_headword():
    assert normalise_headword("하다01") == "하다"
    assert normalise_headword("있다1") == "있다"
    assert normalise_headword("호선80") == "호선"
    assert normalise_headword("스물(스무)") == "스물"
    assert normalise_headword(" 공부하다 ") == "공부하다"


def test_import_topik(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(
        "Index|순위|단어|품사|풀이|등급\n"
        "1|2|하다01|동||A\n"
        "2||미국|고|美國|A\n"
        "3|1229|그래03|불|그리하여|A\n",
        encoding="utf-8",
    )
    recs = list(import_topik(p))
    assert recs[0] == Record("topik", "하다01", "하다", "PRED", 2, "A")
    assert recs[1].rank is None and recs[1].pos == "PROPER"
    assert recs[2].pos is None  # 불 = contraction, POS unknown


def test_import_rank_word(tmp_path):
    p = tmp_path / "k.csv"
    p.write_text(
        "Rank|Word|Meaning_Num\n1|있다|1\n12.2|나|2\n|빈칸|\n900|교수-님|1\n", encoding="utf-8"
    )
    recs = list(import_rank_word(p))
    assert [(r.lemma, r.rank, r.pos) for r in recs] == [
        ("있다", 1, None),
        ("나", 12, None),
        ("교수님", 900, None),  # Kimchi's morpheme-boundary hyphens are stripped
    ]
    assert recs[-1].headword == "교수-님"


def test_kimchi_from_master(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text(
        "Word|Kimchi Rank|TOPIK POS\n있다1|1|보\n것1|2|의\n이3|9|대\n이5|7|관\n학생회관||\n",
        encoding="utf-8",
    )
    assert kimchi_from_master(p) == [(1, "있다"), (2, "것"), (7, "이")]


def _rows(records, priority):
    _, rows = build_rows(records, priority)
    return {(r["lemma"], r["pos"]): r for r in rows}


def test_homographs_collapse_to_best_rank_and_level():
    recs = {
        "topik": [
            Record("topik", "들다01", "들다", "PRED", 130, "A"),
            Record("topik", "들다04", "들다", "PRED", 50, "B"),
        ]
    }
    row = _rows(recs, ["topik"])[("들다", "PRED")]
    assert row["topik_rank"] == "50" and row["topik_level"] == "A"
    assert row["headwords"] == "topik:들다01;topik:들다04"


def test_posless_records_attach_to_every_pos_or_get_own_row():
    recs = {
        "topik": [
            Record("topik", "그01", "그", "DET", 9, "A"),
            Record("topik", "그02", "그", "NOUN", 40, "A"),
        ],
        "kimchi": [
            Record("kimchi", "그", "그", None, 5),
            Record("kimchi", "프라이팬", "프라이팬", None, 6830),
        ],
    }
    rows = _rows(recs, ["topik", "kimchi"])
    assert rows[("그", "DET")]["kimchi_rank"] == "5"
    assert rows[("그", "NOUN")]["kimchi_rank"] == "5"
    assert rows[("프라이팬", "")]["rank"] == "6830"
    assert rows[("프라이팬", "")]["rank_source"] == "kimchi"


def test_priority_picks_the_resolved_rank():
    recs = {
        "topik": [Record("topik", "주다01", "주다", "PRED", 23, "A")],
        "kimchi": [Record("kimchi", "주다", "주다", None, 56778)],
    }
    assert _rows(recs, ["topik", "kimchi"])[("주다", "PRED")]["rank"] == "23"
    assert _rows(recs, ["kimchi", "topik"])[("주다", "PRED")]["rank"] == "56778"
    # a source without a rank for the word is skipped
    recs["kimchi"] = []
    assert _rows(recs, ["kimchi", "topik"])[("주다", "PRED")]["rank_source"] == "topik"


def _lexicon(tmp_path, records, priority):
    cols, rows = build_rows(records, priority)
    write_table(cols, rows, tmp_path / "lex.csv")
    return Lexicon.load(tmp_path / "lex.csv")


def test_lookup_order(tmp_path):
    lex = _lexicon(
        tmp_path,
        {
            "topik": [
                Record("topik", "오늘", "오늘", "NOUN", 100, "A"),
                Record("topik", "공부", "공부", "NOUN", 300, "A"),
            ],
            "kimchi": [Record("kimchi", "휴대폰", "휴대폰", None, 900)],
        },
        ["topik", "kimchi"],
    )
    assert lex.lookup("오늘", "NOUN")[1] == "exact"
    assert lex.lookup("오늘", "ADV")[1] == "other-pos"  # Kiwi tags 오늘 MAG
    assert lex.lookup("휴대폰", "NOUN")[1] == "no-pos"
    assert lex.lookup("없는말", "NOUN") == (None, "none")

    (unit, _) = units_from_morphs(
        [Morph("공부", "NNG", 0, 2), Morph("하", "XSV", 2, 3), Morph("다", "EF", 3, 4)]
    )
    r = lex.resolve(unit)  # 공부하다 absent -> falls back to the root noun
    assert (r.lemma, r.pos, r.rank, r.match) == ("공부", "NOUN", 300, "exact")


def test_source_files_and_default_priority(tmp_path):
    (tmp_path / "sources").mkdir()
    (tmp_path / "external").mkdir()
    (tmp_path / "sources/topik_words.csv").write_text("x")
    (tmp_path / "sources/kimchi_from_master.csv").write_text("x")
    paths = default_paths(tmp_path)
    assert paths["kimchi"].name == "kimchi_from_master.csv"
    assert "kimchi_community" not in paths  # optional, absent
    assert default_priority(paths) == ["topik", "kimchi"]

    (tmp_path / "external/kimchi_words.csv").write_text("x")
    (tmp_path / "external/kimchi_community_words.csv").write_text("x")
    paths = default_paths(tmp_path)
    assert paths["kimchi"].name == "kimchi_words.csv"
    assert "kimchi_community" in paths
    assert default_priority(paths) == ["kimchi", "topik"]


def test_sources_outside_priority_do_not_set_rank():
    recs = {
        "topik": [],
        "kimchi_community": [Record("kimchi_community", "곱창", "곱창", None, 10)],
    }
    row = _rows(recs, ["topik"])[("곱창", "")]
    assert row["rank"] == "" and row["kimchi_community_rank"] == "10"


# --- glosses ---------------------------------------------------------------------------

# Hand-written rows in the format of the private KRDict gloss table
# (glosses/krdict_glosses.csv in the data repository); not copied from it.
_KRDICT_ROWS = """lemma,pos,homonym,sense,equivalent,definition,level,krdict_id,source
눈,명사,1,1,eye,The organ you see with.,초급,1,test
눈,명사,1,2,eyesight; vision,How well you see.,초급,1,test
눈,명사,2,1,snow,Frozen rain.,초급,2,test
연필,명사,0,1,pencil,A thing to write with.,초급,3,test
가다,동사,1,1,go; travel; head for,To move somewhere.,초급,4,test
가다,보조 동사,2,1,keep doing,An auxiliary verb.,고급,5,test
김밥,명사,0,1,gimbap; rice rolled in laver,Rice rolled in seaweed.,초급,6,test
태권도,명사,0,1,taegwondo; taekwondo,A martial art.,중급,7,test
그냥,부사,0,1,(no equivalent expression),Just as it is.,초급,8,test
-가,접사,0,1,-ga,A suffix.,중급,9,test
"""


def _glosses(tmp_path, master_text=None):
    from leveler.text.lexicon import glosses

    (tmp_path / "external/glosses").mkdir(parents=True)
    (tmp_path / glosses.KRDICT_FILE).write_text(_KRDICT_ROWS, encoding="utf-8")
    if master_text is not None:
        (tmp_path / "sources").mkdir()
        (tmp_path / glosses.MASTER_FILE).write_text(master_text, encoding="utf-8")
    return glosses.load(tmp_path)


def test_krdict_glosses(tmp_path):
    g = _glosses(tmp_path)
    assert g[("연필", "NOUN")].text == "pencil" and g[("연필", "NOUN")].source == "krdict"
    assert g[("가다", "PRED")].text == "go; travel"  # two parts at most; 초급 homograph
    assert g[("가다", "PRED")].pos == "동사"
    assert g[("김밥", "NOUN")].text == "rice rolled in laver"  # romanisation dropped
    assert ("태권도", "NOUN") not in g  # nothing but romanisations
    assert ("그냥", "ADV") not in g  # no equivalent
    assert ("눈", "NOUN") not in g  # eye / snow: equally basic homographs, no tiebreak
    assert not any(lemma.startswith("-") for lemma, _ in g)  # affixes have no test POS


def test_master_breaks_homograph_ties_and_fills_gaps(tmp_path):
    master = "Word|Kimchi Rank|English\n눈01|300|snow\n학교|200|school\n눈02|900|eye\n"
    g = _glosses(tmp_path, master)
    assert g[("눈", "NOUN")].text == "snow" and g[("눈", "NOUN")].source == "krdict"
    assert {"eye", "eyesight", "vision", "snow"} <= set(g[("눈", "NOUN")].senses)
    assert g[("학교", "NOUN")].text == "school" and g[("학교", "NOUN")].source == "master"


def test_reader_meanings_follow_the_krdict_file(tmp_path):
    """The parsed KRDict rows are shared per revision of the file: a lookup made after the
    file changed reads the new rows, one made before keeps the rows it was made with."""
    from leveler.text.lexicon import glosses

    _glosses(tmp_path)
    before = glosses.reader_meaning_lookup(tmp_path)
    assert before("연필", "NOUN") == ("pencil",)
    assert glosses.reader_meaning_lookup(tmp_path)("연필", "NOUN") == ("pencil",)
    changed = _KRDICT_ROWS.replace("연필,명사,0,1,pencil,", "연필,명사,0,1,lead pencil,")
    (tmp_path / glosses.KRDICT_FILE).write_text(changed, encoding="utf-8")
    assert glosses.reader_meaning_lookup(tmp_path)("연필", "NOUN") == ("lead pencil",)
    assert before("연필", "NOUN") == ("pencil",)


def test_gloss_helpers():
    from leveler.text.lexicon import glosses

    assert glosses.romanise("부대찌개") == "budaejjigae"
    assert glosses.is_romanisation("sausage jjigae", "부대찌개")
    assert not glosses.is_romanisation("school", "학교")
    assert glosses.content_words("to put something in") == {"put"}
    assert glosses.content_words("houses; cooked rice") == {"house", "cook", "rice"}
    assert glosses.display("나라", "country; nation; state") == "country; nation"


def test_no_gloss_files(tmp_path):
    from leveler.text.lexicon import glosses

    assert glosses.load(tmp_path) == {}
