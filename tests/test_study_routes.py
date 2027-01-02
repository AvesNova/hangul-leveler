"""The page of the study blocks and its endpoints, on the reader of a small made-up book: a whole
block through the routes, a restart in the middle of one, what is refused, and the pages around
it. The page's own exchange with the server is tested in tests/js/study_block_flow.test.mjs."""

import json
import re
from dataclasses import replace
from datetime import timedelta
from html import unescape

import pytest
from fastapi.testclient import TestClient

from held_executor import HeldExecutor
from leveler.app.main import create_app
from leveler.app.study_blocks import END_LEFT, END_REPLACED, REFUSED_FILE
from leveler.app.study_replay import replay_block
from leveler.app.study_routes import END_MESSAGES
from leveler.learner.quiz_session import QuizBank
from leveler.stored import read_jsonl
from leveler.study.next_item import ENDS_BY_RULE
from leveler.study.state import StudyState
from study_lines import FAIL, PASS, ZONE
from test_study_blocks import as_by_another_model_version
from test_study_numbers import read_first_section, reader  # noqa: F401


class Phone:
    """The page's requests, against a server that can be started again on the same logs."""

    def __init__(self, settings, now):
        self.settings, self.now = settings, now
        self.work = []  # what the server started in the background and has not done yet
        self.start_server()

    def start_server(self) -> None:
        self.app = create_app(self.settings, load_quiz_bank=lambda: QuizBank([], []))
        self.blocks = self.app.state.study_blocks
        self.blocks.now = lambda: self.now
        self.blocks.new_seed = lambda: 7
        self.blocks.in_background = self.work.append
        self.fits = self.app.state.reader.background.executor = HeldExecutor()
        # an error of the server is a reply (500), as the page gets it
        self.client = TestClient(self.app, raise_server_exceptions=False)

    def prepare(self) -> None:
        assert self.overview()["readiness"] == "preparing"
        while self.work:
            self.work.pop()()

    def overview(self) -> dict:
        reply = self.client.get("/study/overview", params={"time_zone": ZONE})
        assert reply.status_code == 200 and "no-store" in reply.headers["cache-control"]
        return reply.json()

    def open(self, minutes=3):
        return self.client.post("/study/blocks", json={"minutes": minutes, "time_zone": ZONE})

    def body(self, item: dict, answer=FAIL, seconds=5.0) -> dict:
        at, names = self.now.isoformat(), item["follow_up"]["screens"]
        screens = [
            {
                "screen": name, "shown_at": at, "answered_at": at, "choice": answer,
                "duration_ms": round(1000 * seconds / len(names)), "hidden_ms": 0,
            }
            for name in names
        ]  # fmt: skip
        return {
            "showing": item["showing"],
            "answer": answer,
            "self_grade": answer if "reveal" in names else None,
            "screen_times": {"session_started_at": at, "time_zone": ZONE, "screens": screens},
        }

    def post(self, action: str, body: dict):
        return self.client.post(f"/study/{action}", json=body)

    def answer(self, step: dict, answer=FAIL) -> dict:
        body = self.body(step["item"], answer)
        self.now += timedelta(seconds=5)
        reply = self.post("answer", body)
        assert reply.status_code == 200, reply.text
        return reply.json()

    def lines(self, kind: str) -> list[dict]:
        return [line for line in read_jsonl(self.blocks.log) if line["kind"] == kind]


def stop(item: dict, answered=False) -> dict:
    return {"showing": item["showing"], "answered": answered}


@pytest.fixture
def phone(reader, coarse_new_card_forecasts) -> Phone:  # noqa: F811
    return Phone(reader.settings, read_first_section(reader) + timedelta(hours=1))


@pytest.fixture
def ready(phone) -> Phone:
    phone.prepare()
    return phone


def test_a_whole_block_runs_through_the_routes_and_says_why_it_ended(ready):
    before = ready.overview()
    assert (before["readiness"], before["readiness_message"], before["open_block"]) == (
        "ready",
        None,
        None,
    )
    assert (before["done_today_seconds"], before["commitment_seconds"]) == (0, 1800)
    step = ready.open(3).json()
    sent = {}  # showing -> the item as the page got it
    held_with_left = []  # the seconds left at each reply that named the next item
    while not step["done"]:
        assert not step["preparing"] and step["end_message"] is None
        sent[step["item"]["showing"]] = step["item"]
        held = step["next"]
        if held:
            progress = step["progress"]
            held_with_left.append(progress["chosen_seconds"] - progress["block_seconds"])
        previous = step["item"]["showing"]
        step = ready.answer(step)
        assert step["previous"]["item"]["showing"] == previous
        assert step["previous"]["responses"]["answer"] == FAIL
        if held and not step["done"]:
            assert step["item"] == held  # the page showed it already: it must stand
    assert min(held_with_left) < 30  # the page is one item ahead near the end too
    assert step["end_reason"] in ENDS_BY_RULE
    assert step["end_message"] == END_MESSAGES[step["end_reason"]]
    shown = {line["item"]: line for line in ready.lines("item_shown")}
    assert set(sent) == set(shown) and {line["action"] for line in shown.values()} >= {
        "test",
        "teach",
    }
    for showing, item in sent.items():
        # nothing sent to the page says what the item is for
        assert set(item) == {"showing", "word", "front", "follow_up"}
        assert set(item["follow_up"]) == {
            "screens", "meaning", "first_meaning", "phrase_english",
        }  # fmt: skip
        line = shown[showing]
        assert item["front"] == {key: line["front"][key] for key in ("text", "marked")}
        assert item["word"] == ready.blocks.fronts.spelling(line["word"])
        if line["action"] == "test":
            assert item["follow_up"]["screens"] == ["answer"]
            assert item["follow_up"]["meaning"] is None
        else:
            assert item["follow_up"]["screens"] == ["answer", "reveal"]
            assert item["follow_up"]["meaning"] == line["back"]["meaning"]
    (end,) = ready.lines("block_end")
    assert end["reason"] == step["end_reason"] and end["items"] == len(sent)
    assert step["progress"]["block_seconds"] == end["seconds"] == 5 * len(sent)
    after = ready.overview()
    assert after["done_today_seconds"] == end["seconds"] and after["open_block"] is None
    choices = replay_block(ready.app.state.reader, end["block"])
    assert len(choices) == len(sent) + 1 and all(choice.same for choice in choices)


def test_a_block_opened_before_the_model_got_other_parameters_goes_on(ready):
    step = ready.answer(ready.open(15).json())
    opened_with = ready.lines("item_shown")[-1]["model"]["fit"]
    ready.start_server()
    as_by_another_model_version(ready.blocks.fits, opened_with)
    ready.app.state.reader.learner()
    ready.prepare()
    assert ready.overview()["readiness"] == "ready"
    assert ready.client.get("/study/current").json()["item"] == step["item"]
    for _ in range(3):
        step = ready.answer(step)
        assert step["item"] and not step["done"]
    assert ready.lines("item_shown")[-1]["model"]["fit"] != opened_with
    assert ready.open().status_code == 200  # and another block can take its place
    assert ready.overview()["readiness"] == "ready"


def test_a_restart_in_the_middle_of_a_block_loses_no_answer(ready):
    step = ready.answer(ready.answer(ready.open(15).json()))
    on_show, held = step["item"], step["next"]
    given = [line["item"] for line in ready.lines("answer")]
    ready.start_server()
    assert ready.client.get("/study/current").json()["item"] == on_show
    assert [line["item"] for line in ready.lines("answer")] == given
    open_block = ready.overview()["open_block"]
    assert open_block == {"block_seconds": 10, "chosen_seconds": 900}
    # the outbox sends an answer the server took before it stopped once more, and the next ones
    # before the numbers are made
    again = ready.post("answer", ready.body(step["previous"]["item"], FAIL))
    assert again.status_code == 200 and again.json()["item"] == on_show
    step = ready.answer(again.json())
    if held is not None:
        step = ready.answer(step)
    assert step["preparing"] and step["item"] is None and not step["done"]
    count = len(ready.lines("answer"))
    assert count == 3 + (held is not None)
    while ready.work:
        ready.work.pop()()
    step = ready.client.get("/study/current").json()
    assert step["item"] is not None and not step["preparing"]
    ready.answer(step)
    state = StudyState.from_log(ready.blocks.log)
    assert len(state.answered()) == count + 1
    assert all(item.answer == FAIL for item in state.answered())  # the repeated one changed nothing


def test_a_block_is_not_opened_before_the_numbers_are_made(phone):
    page = phone.client.get("/study").text
    assert "disabled>15</button>" in page  # until the overview says that it can be opened
    reply = phone.open()
    assert reply.status_code == 409 and "being prepared" in reply.json()["detail"]
    day = phone.overview()
    assert day["readiness"] == "preparing" and "being prepared" in day["readiness_message"]
    assert day["due_today"] is None and len(phone.work) == 1
    phone.work.pop()()
    assert phone.open().status_code == 200


def test_a_failed_preparation_is_told_and_tried_again(phone, monkeypatch):
    monkeypatch.setattr(phone.blocks.numbers, "at", lambda *_: 1 / 0)
    phone.prepare()
    reply = phone.client.get("/study/overview", params={"time_zone": ZONE})
    assert reply.status_code == 503 and "division by zero" in reply.json()["detail"]
    monkeypatch.undo()
    phone.prepare()
    assert phone.overview()["readiness"] == "ready"


def test_without_a_book_or_evidence_the_page_says_what_to_do_first(reader):  # noqa: F811
    phone = Phone(reader.settings, None)
    reply = phone.open()
    assert reply.status_code == 409 and reply.json()["detail"].startswith("Read a page first")


def test_what_is_refused_is_kept_and_what_cannot_be_is_said(ready):
    step = ready.open(5).json()
    item, now = step["item"], ready.now.isoformat()
    refused = [
        ("answer", {**ready.body(item), "showing": "nothing"}, 404),
        ("answer", ready.body(item, "maybe"), 422),
        ("later", {"showing": "nothing", "answered": False}, 404),
        ("flag", {"showing": "x", "flagged": True, "number": 1, "time": now}, 404),
        (
            "correction",
            {
                "showing": item["showing"], "field": "answer", "new": PASS, "number": 1,
                "time": now,
            },
            422,
        ),
    ]  # fmt: skip
    for action, body, status in refused:
        assert ready.post(action, body).status_code == status, action
    kept = read_jsonl(ready.blocks.log.parent / REFUSED_FILE)
    assert [entry["action"] for entry in kept] == [action for action, _, _ in refused]
    assert all(entry["reason"] and entry["request"] for entry in kept)
    assert not ready.lines("answer")
    for minutes, zone in ((0, ZONE), (999, ZONE), (5, "Nowhere/Land")):
        body = {"minutes": minutes, "time_zone": zone}
        assert ready.client.post("/study/blocks", json=body).status_code == 422
    assert ready.client.get("/study/overview?time_zone=Nowhere").status_code == 422
    assert len(ready.lines("block_start")) == 1


@pytest.mark.parametrize("fault", ["not JSON", "unknown kind", "no kind", "refused repair"])
def test_a_bad_line_in_the_log_costs_no_answer(ready, caplog, fault):
    """The page drops an answer refused with 4xx and sends one again that met a 5xx."""
    item = ready.open(5).json()["item"]
    (shown,) = [line for line in ready.lines("item_shown") if line["item"] == item["showing"]]
    line = {"id": "bad", "time": ready.now.isoformat()}
    repair = {
        "kind": "card_repair", "word": shown["word"], "word_after": shown["word"],
        "gloss": "another", "answers_left_out": [], "closed": False,
    }  # fmt: skip
    bad_line, reason = {
        "not JSON": ("{not JSON", "JSONDecodeError"),
        "unknown kind": (json.dumps({**line, "kind": "no-such-kind"}), "unknown kind"),
        "no kind": (json.dumps(line), "KeyError: 'kind'"),
        "refused repair": (json.dumps({**line, **repair}), "which is on show"),
    }[fault]
    log, body = ready.blocks.log, ready.body(item)
    good = log.read_bytes()
    broken = good + bad_line.encode() + b"\n"
    log.write_bytes(broken)
    for _ in range(2):  # the page tries again before the log is repaired
        caplog.clear()
        assert ready.post("answer", body).status_code == 500
        (logged,) = [r for r in caplog.records if r.name == "leveler.app.study_blocks"]
        assert logged.levelname == "ERROR" and reason in logged.getMessage()
    assert log.read_bytes() == broken
    assert not (log.parent / REFUSED_FILE).exists()
    log.write_bytes(good)
    for _ in range(2):  # taken, and once only
        assert ready.post("answer", body).status_code == 200
        assert [line["item"] for line in ready.lines("answer")] == [item["showing"]]


def test_a_changed_answer_a_flag_and_a_stop_reach_the_log(ready):
    first = ready.open(15).json()
    step = ready.answer(first)
    now = ready.now.isoformat()
    change = {
        "showing": first["item"]["showing"], "field": "answer", "new": "guess", "number": 1,
        "time": now,
    }  # fmt: skip
    for _ in range(2):  # sent twice, taken once
        reply = ready.post("correction", change).json()
        assert reply["item"] == step["item"]
        assert reply["previous"]["responses"]["answer"] == "guess"
    assert len(ready.lines("answer_correction")) == 1
    flag = {
        "showing": step["item"]["showing"], "flagged": True, "note": "odd", "number": 1,
        "time": now,
    }  # fmt: skip
    assert ready.post("flag", flag).json() == {"recorded": True}
    assert [line["note"] for line in ready.lines("item_flag")] == ["odd"]
    end = ready.post("later", stop(step["item"])).json()
    assert end["done"] and end["end_reason"] == END_LEFT and end["end_message"]
    assert ready.client.get("/study/current").json()["end_reason"] is None  # none is open


def test_no_answer_disappears_when_two_tabs_or_devices_share_a_block(ready):
    """An answer is recorded, or refused with its reason: kept in the file and told to the page."""

    def refused(item: dict, answer: str, reason: str) -> None:
        before = len(ready.lines("answer")), len(ready.lines("block_end"))
        reply = ready.post("answer", ready.body(item, answer))
        assert reply.status_code in (404, 422) and reason in reply.json()["detail"]
        kept = read_jsonl(ready.blocks.log.parent / REFUSED_FILE)[-1]
        assert kept["request"]["showing"] == item["showing"] and reason in kept["reason"]
        assert kept["request"]["answer"] == answer
        assert before == (len(ready.lines("answer")), len(ready.lines("block_end")))

    # both have the first word on show; the other one answers it
    first = ready.open(15).json()
    step = ready.answer(first, PASS)
    refused(first["item"], FAIL, "answered already")
    same = ready.post("answer", ready.body(first["item"], PASS))
    assert same.status_code == 200 and same.json()["item"] == step["item"]
    # still the same answer after a change of mind about it
    change = {"showing": first["item"]["showing"], "field": "answer", "new": "guess"}
    change |= {"number": 1, "time": ready.now.isoformat()}
    assert ready.post("correction", change).status_code == 200
    assert ready.post("answer", ready.body(first["item"], PASS)).status_code == 200
    refused(first["item"], "guess", "answered already")
    # the other one opens a block, with this one's word still on show, and another one held
    assert step["next"] is not None
    second = ready.open(15).json()
    refused(step["item"], PASS, "ended before this answer")
    refused(step["next"], PASS, "ended elsewhere")
    # the other one stops
    assert ready.post("later", stop(second["item"])).status_code == 200
    refused(second["item"], PASS, "ended before this answer")


def test_a_stop_from_a_page_that_is_behind_leaves_the_block_to_the_other(ready):
    first = ready.open(15).json()
    step = ready.answer(first)
    behind = ready.post("later", stop(first["item"]))
    assert behind.status_code == 422 and "went on in another tab" in behind.json()["detail"]
    assert ready.client.get("/study/current").json()["item"] == step["item"]
    # the page that answered it and was shown nothing after it does end the block there
    assert ready.post("later", stop(first["item"], answered=True)).json()["done"]
    assert ready.lines("block_end")[-1]["items"] == 1


def test_every_end_has_a_sentence():
    assert set(END_MESSAGES) == {*ENDS_BY_RULE, END_LEFT, END_REPLACED}


def test_the_settings_are_shown_changed_and_refused(ready):
    page = ready.client.get("/study/settings").text
    assert re.search(r'id="commitment"[^>]*value="30"', page)
    assert re.search(r'id="outside"[^>]*value=""', page)
    chosen = {"daily_commitment_minutes": 45, "outside_minutes_per_day": 20}
    assert ready.client.post("/study/settings", json=chosen).json() == chosen
    assert ready.overview()["commitment_seconds"] == 2700
    page = ready.client.get("/study/settings").text
    assert re.search(r'id="commitment"[^>]*value="45"', page)
    assert re.search(r'id="outside"[^>]*value="20"', page)
    for wrong in (
        {"daily_commitment_minutes": -1, "outside_minutes_per_day": None},
        {"daily_commitment_minutes": 2000, "outside_minutes_per_day": None},
        {"daily_commitment_minutes": 30},
        {**chosen, "leech_lapses": 1},
    ):
        assert ready.client.post("/study/settings", json=wrong).status_code == 422, wrong
    assert ready.blocks.settings.load().daily_commitment_minutes == 45


def test_the_checks_page_says_what_the_command_says(ready):
    step = ready.open(2).json()
    while not step["done"]:
        step = ready.answer(step)
    page = ready.client.get("/study/checks").text
    assert "tests of the best words: 1.00 of them failed" in page
    assert "recall at review, last 7 days: no reviews yet" in page


# ---- the pages -------------------------------------------------------------------------------


def test_the_home_page_leads_to_the_blocks_and_warms_them_up(phone):
    assert 'href="/study"' in phone.client.get("/").text
    assert phone.work == []  # an app that prepares nothing by itself
    preparing = replace(phone.settings, prepare_plans_on_startup=True)
    phone.blocks.reader.settings = preparing
    phone.client.get("/")
    phone.work.pop()()
    phone.work.pop()()
    assert phone.overview()["readiness"] == "ready"


def test_the_reader_opens_no_card_block(phone):
    client = phone.client
    for page in ("/reader", "/dev/reader"):
        html = client.get(page).text
        for gone in ("word-block", "study-now", "stop-cards", "change-last-answer", "answer-row"):
            assert gone not in html
        # what stays: the questions at a chapter's end, and their way out in the menu
        assert 'id="chapter-quiz"' in html
        menu = html.split('<dialog id="reader-menu"')[1].split("</dialog>")[0]
        assert 'id="stop-quiz"' in menu
    script = client.get("/static/reader.js").text
    assert "openQuiz(section" in script
    for gone in ("word_block", "study_block", "ordBlock", "studyNow"):
        assert gone not in script
    assert client.get("/static/word_block.js").status_code == 404
    assert client.get("/reader/books/story-rewrite/chapters/0/word-block").status_code == 404


def test_the_backup_holds_the_study_log_and_the_settings(phone):
    names = [path.name for path in phone.app.state.backup._log_paths]
    assert {"study_blocks.jsonl", "study_settings.json", "step_settings.json", REFUSED_FILE} <= set(
        names
    )
    assert "word_lanes.jsonl" not in names


def test_the_flag_and_the_dictionary_sections_are_part_of_the_card(phone):
    client = phone.client
    for page in ("/quiz", "/quiz/validation", "/study"):
        html = client.get(page).text
        start = html.index('<div class="stage">')
        end = html.index(">Next</button>", start)
        card = html[start:end]
        assert card.index('id="flag"') < card.index('id="answer-row"'), page
        assert card.index('id="flag-note"') < card.index('id="answer-row"'), page
        assert card.index('id="meaning"') < card.index('id="dictionary"'), page
        assert card.index('id="dictionary"') < card.index('id="answer-row"'), page
        for section, title in (("definitions", "Definitions"), ("examples", "Examples")):
            assert f'<details id="{section}"' in card and f"<summary>{title}</summary>" in card
        assert re.search(r'<div id="dictionary"[^>]* hidden>', card), page  # shut until the meaning
        assert '<details id="definitions" class="dictionary-section" open' not in card
        chrome = html[:start] + html[end:]
        assert 'id="dictionary"' not in chrome and "<details id=" not in chrome, page
    for script in ("study_block.js", "quiz.js"):
        text = client.get(f"/static/{script}").text
        assert "showDictionary(item, (action) => timeline.act(action))" in text
        assert "showFlag" in text and 'element("flag")' not in text


def test_the_quiz_page_and_the_study_page_share_the_item_screens(phone):
    client = phone.client

    def item_screens(page: str) -> str:
        html = client.get(page).text
        start = html.index('<div class="stage">')
        return html[start : html.index(">Next</button>", start) + len(">Next</button>")]

    card = item_screens("/quiz")
    assert card == item_screens("/study")
    # the ways out and back are at the top, never next to the answers
    for page, way_out in (("/quiz", "finish-early"), ("/study", "stop")):
        html = client.get(page).text
        places = [
            html.index(part)
            for part in ('id="session"', 'id="back"', f'id="{way_out}"', '<div class="stage">')
        ]
        assert places == sorted(places)
    assert 'id="back"' not in card  # nothing under the answers comes and goes
    for name in ("word", "prompt", "meaning", "answer-row", "second-row", "next"):
        assert f'id="{name}"' in card  # what static/quiz_screens.js drives
    # screen 1: the four answers, left to right; screen 2: the two second taps on the same
    # columns, in the same place (both rows and Next are in the one pinned block, one at a time)
    assert re.findall(r'data-answer="(\w+)">([^<]+)<', card) == [
        ("unknown", "Unknown"),
        ("familiar", "Familiar"),
        ("guess", "Guess"),
        ("known", "Known"),
    ]
    # the second taps are named by the first answer, by the script, from the table on the row
    assert re.findall(r'data-second="(\w+)">([^<]*)<', card) == [("unknown", ""), ("known", "")]
    (labels,) = re.findall(r"id=\"second-row\"[^>]*data-labels='([^']+)'", card)
    assert json.loads(unescape(labels)) == {
        "unknown": {"unknown": "New", "known": "Recognise"},
        "familiar": {"unknown": "New", "known": "Recognise"},
        "guess": {"unknown": "Wrong", "known": "Right"},
        "known": {"unknown": "Wrong", "known": "Right"},
    }
    pinned = card[card.index('<div class="pinned">') :]
    rows = [pinned.index(f'id="{row}"') for row in ("answer-row", "second-row", "next")]
    assert rows == sorted(rows)
    for row in ("answer-row", "second-row", "next"):
        (tag,) = re.findall(rf'<[^>]*id="{row}"[^>]*>', card)
        assert " hidden" in tag  # each is shown by the screen that uses it
    screens = client.get("/static/quiz_screens.js").text
    # a new item's first screen ignores taps for a while; the second screen takes them at once
    assert "export const NEW_ITEM_GUARD_MS = 600;" in screens and "SECOND_TAP_GUARD" not in screens
    assert "pressStartedAt < shownAt" in screens and "SCREENS = { answer, reveal };" in screens
    # and looks as always meanwhile: only a wait for the server shows the buttons as inactive
    assert "setInactive(true)" not in screens
    # Unknown under Unknown, Known under the other three answers
    style = client.get("/static/style.css").text
    assert "#second-row { grid-auto-flow: row; grid-template-columns: repeat(4, " in style
    assert "#second-row .known { grid-column: span 3; }" in style


def test_every_element_a_script_asks_for_is_on_its_page(phone):
    """The ids `study_block.js` and the shared card screens name exist on the study page."""
    client = phone.client
    html = client.get("/study").text
    for script in ("study_block.js", "quiz_screens.js"):
        names = re.findall(r'element\("([a-z-]+)"\)', client.get(f"/static/{script}").text)
        assert names
        for name in names:
            assert f'id="{name}"' in html, (script, name)


def test_the_page_gives_the_exchange_everything_it_asks_of_the_browser(phone):
    """Without one of them the flow takes the error for a failed network and tries for ever."""
    page, flow = (
        phone.client.get(f"/static/{script}").text
        for script in ("study_block.js", "study_block_flow.js")
    )
    start = page.index("new StudyBlockFlow(")
    given = page[start : page.index('outbox: "study:outbox"', start)]
    asked = set(re.findall(r"this\.io\.(\w+)", flow))
    assert {"post", "current", "sendReading", "storage"} <= asked
    for name in asked:
        assert re.search(rf"^    {name}\b[,:]", given, re.MULTILINE), name


def test_a_fit_that_fails_after_a_block_is_reported_and_the_app_goes_on(ready, monkeypatch, capsys):
    reader = ready.app.state.reader  # noqa: F811
    at_hand = reader.learner_at_hand()

    def failing(*_):
        raise RuntimeError("the fit failed")

    step = ready.answer(ready.open().json())
    with monkeypatch.context() as broken:
        broken.setattr("leveler.app.reader.current_strength", failing)
        assert ready.post("later", stop(step["item"])).status_code == 200
        ready.fits.run()
    printed = capsys.readouterr().err
    assert "Traceback" in printed and "RuntimeError: the fit failed" in printed
    assert reader.learner_at_hand() is at_hand
    assert ready.overview()["readiness"] == "ready"
    step = ready.open().json()
    assert step["item"] and ready.lines("item_shown")[-1]["model"]["fit"] == at_hand.fingerprint
    # the next end tries again
    assert ready.post("later", stop(step["item"])).status_code == 200
    ready.fits.run()
    assert reader.learner_at_hand().fingerprint != at_hand.fingerprint
