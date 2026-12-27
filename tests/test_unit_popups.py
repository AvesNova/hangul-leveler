"""What the popup shows for each kind of unit: KRDict definitions, else generic labels."""

from dictionary_tables import write_headwords
from leveler.app.unit_popups import ending_headwords
from leveler.text.lexicon import glosses
from test_reading_log import make_reader

SENTENCE = "A양은 그 X한테 얻어맞고 살아있는 척했다."
KRDICT_HEADER = "lemma,pos,homonym,sense,equivalent,definition,level,krdict_id,source\n"
KRDICT_ROWS = [
    "한테,조사,0,1,hante,A particle for a person who receives an act.,없음,1,t",
    "한테,조사,0,2,hante,A particle for a source.,없음,1,t",
    "-고,어미,1,1,-go,An ending that connects two clauses.,없음,2,t",
    "-고,어미,2,1,-go,An ending for quoting.,없음,3,t",
    "-고,어미,2,2,-go,An ending for quoting speech.,없음,3,t",
    "-는,어미,1,1,-neun,An ending that makes an adnominal phrase.,없음,4,t",
    "양,의존 명사,1,1,(no equivalent expression),A word for a state.,고급,5,t",
    "양,의존 명사,6,1,Ms.,A form used to address a younger female listener.,중급,6,t",
]


def popups_by_surface(tmp_path, lexicon_path, with_krdict: bool):
    data_dir = tmp_path / "data"
    if with_krdict:
        krdict = data_dir / glosses.KRDICT_FILE
        krdict.parent.mkdir(parents=True)
        krdict.write_text(KRDICT_HEADER + "\n".join(KRDICT_ROWS) + "\n", encoding="utf-8")
        write_headwords(data_dir)
    reader, book = make_reader(
        tmp_path, lexicon_path, text=f"# 장\n\n{SENTENCE}", data_dir=data_dir
    )
    title, body = reader.chapters(book)[0]
    data = reader.chapter_data(book, 0, title, body)
    return {
        row["lemma"]: {**row, "meanings": list(row["meanings"])} for row in data["words"].values()
    }, data


def test_ending_headwords_write_kiwis_final_consonants_as_letters():
    assert ending_headwords("느라", "EC") == ("-느라", "-느라-")
    assert ending_headwords("ᆫ다", "EF") == ("-ㄴ다", "-ㄴ다-")
    assert ending_headwords("었", "EP") == ("-었-", "-었")


def test_every_unit_is_tappable_with_a_kind_and_generic_labels_without_krdict(
    tmp_path, lexicon_path
):
    rows, data = popups_by_surface(tmp_path, lexicon_path, with_krdict=False)
    assert {rows[w]["kind"] for w in ("A", "X")} == {"name"}
    assert rows["A"]["label"] == "name" and rows["A"]["meanings"] == ["name"]
    assert rows["양"]["kind"] == "title" and rows["양"]["label"] == "title"
    assert (rows["은"]["kind"], rows["은"]["label"]) == ("grammar", "particle")
    assert (rows["한테"]["kind"], rows["한테"]["label"]) == ("grammar", "particle")
    assert (rows["고"]["kind"], rows["고"]["label"]) == ("grammar", "ending")
    assert rows["고"]["meanings"] == ["grammar point"] and not rows["고"]["meaning_found"]
    assert rows["얻어맞다"]["kind"] == "content" and rows["얻어맞다"]["label"] == "word"
    # Only content words have a baseline; every unit has an entry for the layout and events.
    assert data["layout"]["words"].keys() == data["words"].keys()
    assert all(row["baseline"] is None for row in data["words"].values())
    assert data["difficulty"]["content_tokens"] == sum(
        row["kind"] == "content" for row in data["words"].values()
    )


def test_particles_endings_and_titles_show_their_krdict_definitions(tmp_path, lexicon_path):
    rows, _ = popups_by_surface(tmp_path, lexicon_path, with_krdict=True)
    assert rows["한테"]["meanings"] == [
        "A particle for a person who receives an act.",
        "A particle for a source.",
    ]
    assert rows["한테"]["meaning_found"] is True
    # The homograph with the most senses is the common one.
    assert rows["고"]["meanings"] == ["An ending for quoting.", "An ending for quoting speech."]
    assert rows["는"]["meanings"] == ["An ending that makes an adnominal phrase."]
    # A title is the bound noun that is used to address someone, not the other homograph.
    assert rows["양"]["meanings"] == ["A form used to address a younger female listener."]
    assert rows["은"]["meaning_found"] is False  # not in this dictionary: generic label


def test_grammar_definition_lookup_without_the_dictionary_finds_nothing(tmp_path):
    assert glosses.grammar_definition_lookup(tmp_path)(("한테",), "조사") == ()
