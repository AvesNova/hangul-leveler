"""The card's dictionary sections: KRDict's tables read, the route that serves them and the
timeline that records their opening. Made-up words and phrases only."""

import csv
from dataclasses import asdict
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from leveler.app.dictionary import MAX_PHRASES_PER_SENSE, Dictionary, DictionaryError
from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from leveler.learner.quiz_session import QuizBank
from leveler.learner.screen_times import ScreenAction, ScreenTime, ScreenTimes
from private_repo import current_format_repo

GLOSS_HEADER = "lemma,pos,homonym,sense,equivalent,definition,level,krdict_id,source".split(",")
PHRASE_HEADER = "krdict_id,lemma,homonym,pos,level,origin,sense,equivalent,phrase".split(",")


def gloss(lemma, pos, homonym, sense, equivalent, definition, krdict_id):
    return [lemma, pos, homonym, sense, equivalent, definition, "초급", krdict_id, "made up"]


def phrase(krdict_id, lemma, homonym, pos, sense, equivalent, text):
    return [krdict_id, lemma, homonym, pos, "초급", "", sense, equivalent, text]


def write_table(path: Path, header, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def write_dictionary(private: Path) -> None:
    """바나다: two entries (a noun and a verb, the second homonym first in the table) with two
    senses and one sense; 가라: one entry with no phrases except for a sense the gloss table
    lacks; 마루: many phrases."""
    write_table(
        private / "glosses" / "krdict_glosses.csv",
        GLOSS_HEADER,
        [
            gloss("바나다", "동사", "2", "1", "wade", "To walk through water.", "2"),
            gloss(
                "바나다",
                "명사",
                "1",
                "1",
                "ford; shallow",
                "A place where a river is shallow.",
                "1",
            ),
            gloss("바나다", "명사", "1", "2", "crossing", "A way over water.", "1"),
            gloss("가라", "명사", "0", "1", "plinth", "A block under a statue.", "3"),
            gloss("마루", "명사", "0", "1", "ridge", "The top of a hill.", "4"),
        ],
    )
    rows = [
        phrase("1", "바나다", "1", "명사", "1", "ford; shallow", "얕은 바나다."),
        phrase("1", "바나다", "1", "명사", "2", "crossing", "바나다를 건너다."),
        phrase("2", "바나다", "2", "동사", "1", "wade", "강을 바나다."),
        phrase("3", "가라", "0", "명사", "2", "", "높은 가라."),
    ]
    rows += [phrase("4", "마루", "0", "명사", "1", "ridge", f"마루 {n}.") for n in range(20)]
    write_table(private / "glosses" / "krdict_phrases.csv", PHRASE_HEADER, rows)


@pytest.fixture
def private(tmp_path) -> Path:
    private = current_format_repo(tmp_path / "external")
    write_dictionary(private)
    return private


def test_entries_senses_and_phrases_are_grouped_by_spelling(private):
    entries = Dictionary(private).lookup("바나다")
    assert [(e["krdict_id"], e["pos"], e["homonym"]) for e in entries] == [
        ("1", "명사", 1),
        ("2", "동사", 2),
    ]
    noun, verb = entries
    assert [(s["sense"], s["equivalent"], s["definition"]) for s in noun["senses"]] == [
        (1, "ford; shallow", "A place where a river is shallow."),
        (2, "crossing", "A way over water."),
    ]
    assert [s["phrases"] for s in noun["senses"]] == [["얕은 바나다."], ["바나다를 건너다."]]
    assert verb["senses"][0]["phrases"] == ["강을 바나다."]


def test_a_single_entry_has_no_homonym_number(private):
    (entry,) = Dictionary(private).lookup("마루")
    assert entry["homonym"] is None


def test_phrases_per_sense_are_capped_in_table_order(private):
    (entry,) = Dictionary(private).lookup("마루")
    (sense,) = entry["senses"]
    assert sense["phrases"] == [f"마루 {n}." for n in range(MAX_PHRASES_PER_SENSE)]


def test_every_phrase_of_an_entry_is_at_hand(private):
    entries = Dictionary(private).entries("마루")
    assert entries["4"].senses[1].phrases == [f"마루 {n}." for n in range(20)]


def test_a_phrase_of_a_sense_without_a_gloss_row_gets_a_sense_of_its_own(private):
    (entry,) = Dictionary(private).lookup("가라")
    assert [
        (s["sense"], s["equivalent"], s["definition"], s["phrases"]) for s in entry["senses"]
    ] == [
        (1, "plinth", "A block under a statue.", []),
        (2, "", "", ["높은 가라."]),
    ]


def test_a_lemma_without_rows_is_an_empty_answer(private):
    assert Dictionary(private).lookup("없는말") == []


def test_the_tables_are_read_once_on_the_first_lookup(private):
    dictionary = Dictionary(private)
    assert dictionary._entries is None  # nothing is read before it is asked
    dictionary.lookup("마루")
    (private / "glosses" / "krdict_glosses.csv").unlink()
    assert dictionary.lookup("마루")  # kept in memory


def test_a_missing_table_is_an_error_that_names_it(tmp_path):
    private = current_format_repo(tmp_path / "external")
    with pytest.raises(DictionaryError, match="krdict_glosses.csv"):
        Dictionary(private).lookup("마루")
    write_dictionary(private)
    (private / "glosses" / "krdict_phrases.csv").unlink()
    with pytest.raises(DictionaryError, match="krdict_phrases.csv"):
        Dictionary(private).lookup("마루")


def test_a_row_that_cannot_be_read_is_an_error_that_says_where(private):
    path = private / "glosses" / "krdict_glosses.csv"
    write_table(path, GLOSS_HEADER, [gloss("마루", "명사", "0", "첫째", "ridge", "d", "4")])
    with pytest.raises(DictionaryError, match=r"line 2: sense '첫째' is not a number"):
        Dictionary(private).lookup("마루")
    write_table(path, [c for c in GLOSS_HEADER if c != "krdict_id"], [])
    with pytest.raises(DictionaryError, match="no column krdict_id"):
        Dictionary(private).lookup("마루")


def test_an_empty_phrase_is_an_error_that_says_where(private):
    rows = [phrase("4", "마루", "0", "명사", "1", "ridge", " ")]
    write_table(private / "glosses" / "krdict_phrases.csv", PHRASE_HEADER, rows)
    with pytest.raises(DictionaryError, match=r"line 2: empty phrase \(entry 4\)"):
        Dictionary(private).lookup("마루")


# ---- the route -------------------------------------------------------------------------


@pytest.fixture
def client(private, tmp_path, lexicon_path):
    settings = AppSettings(
        lexicon=lexicon_path,
        private_repo=private,
        data_dir=tmp_path,
        observations=tmp_path / "observations.jsonl",
        facts=tmp_path / "no-facts.json",
        cache_dir=tmp_path / "cache",
        prepare_plans_on_startup=False,
        backup_on_shutdown=False,
        backup_interval_seconds=None,
    )
    return TestClient(create_app(settings, load_quiz_bank=lambda: QuizBank([], [])))


def test_the_route_serves_the_breakdown_as_private_json(client):
    response = client.get("/dictionary", params={"lemma": "바나다"})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["lemma"] == "바나다"
    assert [entry["pos"] for entry in body["entries"]] == ["명사", "동사"]
    assert set(body["entries"][0]["senses"][0]) == {"sense", "equivalent", "definition", "phrases"}
    assert client.get("/dictionary", params={"lemma": "없는말"}).json()["entries"] == []
    assert client.get("/dictionary").status_code == 422  # a lemma is needed


def test_the_route_is_one_path_for_every_page(client):
    for page in ("/quiz", "/quiz/validation"):
        assert "/dictionary?lemma=" not in client.get(page).text  # the script builds the url
    assert "/dictionary?lemma=" in client.get("/static/quiz_screens.js").text


# ---- the timeline ------------------------------------------------------------------------

AT = "2026-12-03T09:14:05.500+09:00"
SCREEN = {
    "screen": "reveal", "shown_at": "2026-12-03T09:14:05.100+09:00",
    "answered_at": "2026-12-03T09:14:06.900+09:00", "duration_ms": 1800, "choice": "known",
}  # fmt: skip


def test_a_timeline_stores_the_actions_of_a_screen():
    actions = [{"action": "definitions_opened", "at": AT}, {"action": "examples_opened", "at": AT}]
    times = ScreenTimes.from_dict(
        {
            "session_started_at": AT,
            "time_zone": "Asia/Seoul",
            "screens": [SCREEN | {"actions": actions}],
        }
    )
    assert times.screens[0].actions == (
        ScreenAction("definitions_opened", AT),
        ScreenAction("examples_opened", AT),
    )
    assert list(asdict(times)["screens"][0]["actions"]) == actions  # as it is logged
    assert ScreenTimes.from_dict(asdict(times)) == times  # and read back


def test_a_timeline_without_actions_still_loads():
    times = ScreenTimes.from_dict(
        {"session_started_at": AT, "time_zone": "Asia/Seoul", "screens": [SCREEN]}
    )
    assert times.screens[0].actions == ()


def test_an_unknown_action_or_a_time_without_an_offset_is_refused():
    with pytest.raises(ValueError, match="unknown screen action"):
        ScreenAction("sentences_opened", AT)
    with pytest.raises(ValueError, match="no UTC offset"):
        ScreenAction("examples_opened", "2026-12-03T09:14:05.500")
    assert ScreenTime("answer", AT, AT, 5, None).actions == ()


def test_the_script_timeline_sends_actions_with_each_screen(client):
    script = client.get("/static/quiz_timeline.js").text
    assert "act(action)" in script and "choice, actions" in script
