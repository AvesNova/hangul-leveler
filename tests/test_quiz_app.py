"""The quiz endpoints on synthetic data: plans, recording answers, summary. Logs are temporary."""

import json
import shutil
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from four_button_answers import add_four_button_answers
from leveler.app.chart_theme import PALETTES, css_variables
from leveler.app.main import create_app
from leveler.app.quiz import PLANS_FOLDER
from leveler.app.settings import AppSettings
from leveler.learner import quiz_design as design
from leveler.learner.item_bank import Item
from leveler.learner.observations import meaning_was_shown, read_log, read_observations
from leveler.learner.quiz_session import QuizBank
from leveler.learner.quiz_types import QUIZ_TYPES
from private_repo import current_format_repo
from reading_snapshots import page_snapshot_fields

pytestmark = pytest.mark.usefixtures("no_results_computed")


def _letters(number: int) -> str:
    return "w" + "".join(chr(97 + int(digit)) for digit in str(number))


def lexicon_bank(lexicon) -> QuizBank:
    """A quiz bank from the test lexicon's lemmas, each with a gloss, plus made-up words."""
    ranked = sorted(
        (min(e.rank for e in es if e.rank), word)
        for word, es in lexicon.by_lemma.items()
        if any(e.rank for e in es)
    )
    items = [
        Item(word, "NOUN", rank, f"the {_letters(number)} thing", "krdict", (), "명사")
        for number, (rank, word) in enumerate(ranked[::4])
    ]
    made_up = [
        {"word": f"가나{i}", "pos": "NOUN", "base": items[i].word, "base_rank": 500}
        for i in range(30)
    ]
    return QuizBank(items, made_up)


@pytest.fixture(scope="module")
def shared_cache(tmp_path_factory):
    """One model cache for the module: every test starts from the same log, so one fit serves."""
    return tmp_path_factory.mktemp("cache")


@pytest.fixture
def settings(lexicon_path, learner_args, tmp_path, shared_cache) -> AppSettings:
    """Settings whose observation log is a temporary copy."""
    log = tmp_path / "observations.jsonl"
    shutil.copy(learner_args[1], log)
    add_four_button_answers(log)
    return AppSettings(
        lexicon=lexicon_path,
        observations=log,
        facts=Path(learner_args[3]),
        cache_dir=shared_cache,
        private_repo=current_format_repo(tmp_path / "no_repo"),
        bootstrap_repetitions=3,
        backup_on_shutdown=False,
        prepare_plans_on_startup=False,
        backup_interval_seconds=None,
    )


@pytest.fixture
def client(settings, lexicon):
    with TestClient(create_app(settings, lambda: lexicon_bank(lexicon))) as client:
        yield client


def start(client, purpose, length=None) -> dict:
    response = client.post("/quiz/sessions", json={"purpose": purpose, "length": length})
    assert response.status_code == 200, response.text
    return response.json()


LATER = "2026-12-03T09:15:00.000+09:00"


def timeline_for(screens) -> dict:
    """What the phone sends as an item's screen timeline."""
    return {
        "session_started_at": "2026-12-03T09:10:00.000+09:00",
        "time_zone": "Asia/Seoul",
        "screens": [
            {"screen": name, "shown_at": f"2026-12-03T09:14:0{number}.100+09:00",
             "answered_at": f"2026-12-03T09:14:0{number}.900+09:00", "duration_ms": 800,
             "choice": None}
            for number, name in enumerate(screens)
        ],
    }  # fmt: skip


def answers_for(plan, count=None) -> list[dict]:
    """An answer per item, doing what each item's screens ask for."""
    answers = []
    for index, item in enumerate(plan["items"][:count]):
        follow_up = item["follow_up"]
        answer = {"word": item["word"], "answer": "known" if index % 2 else "unknown",
                  "response_ms": 900 + index}  # fmt: skip
        if "reveal" in follow_up["screens"]:  # the second tap
            answer["self_grade"] = "known" if answer["answer"] == "known" else "unknown"
        answer["screen_times"] = timeline_for(follow_up["screens"])
        answers.append(answer)
    return answers


def test_home_and_quiz_pages(client):
    home = client.get("/").text
    assert 'href="/quiz"' in home and 'href="/quiz/validation"' in home
    page = client.get("/quiz").text
    assert 'data-purpose="general"' in page and "/static/quiz.js" in page
    # screen 1: the four answers, left to right; screen 2: the two second taps, unknown then known
    first_taps = ["unknown", "familiar", "guess", "known"]
    assert [page.index(f'data-answer="{name}"') for name in first_taps] == sorted(
        page.index(f'data-answer="{name}"') for name in first_taps
    )
    assert page.count("data-answer=") == 4 and page.count("data-second=") == 2
    assert page.index('data-second="unknown"') < page.index('data-second="known"')
    for label in ("Unknown", "Familiar", "Guess", "Known"):
        assert f">{label}<" in page
    for gone in ("data-grade", "data-recalled", "show-answer", ">Match<", ">Know<"):
        assert gone not in page
    # the second taps are named by the first answer; the start of the quiz says what they mean
    for label in ("Right", "Wrong", "Recognise", "New"):
        assert f"<strong>{label}</strong>" in page
    assert [f'data-length="{n}"' in page for n in (20, 40, 80)] == [True] * 3
    assert 'id="length"' in page and ">Finish early<" in page and "Abandon" not in page
    assert 'data-purpose="validation"' in client.get("/quiz/validation").text
    for script in (
        "quiz.js",
        "quiz_screens.js",
        "quiz_queue.js",
        "quiz_timeline.js",
        "chart_taps.js",
    ):
        assert client.get(f"/static/{script}").status_code == 200


def test_theme_defines_light_and_dark_palettes_for_pages_and_charts(client):
    page = client.get("/").text
    assert css_variables() in page and "prefers-color-scheme: dark" in page
    for palette in PALETTES.values():
        for colour in palette.values():
            assert colour in page
    assert PALETTES["light"] != PALETTES["dark"]


def test_general_made_up_words_have_no_card(client):
    made_up = []
    for _ in range(5):
        made_up += [i for i in start(client, "general", 80)["items"] if not i["is_real_word"]]
    assert made_up and all(i["follow_up"]["screens"] == ["answer"] for i in made_up)


@pytest.mark.parametrize("purpose", ["general", "validation"])
def test_starting_without_a_length_uses_the_types_default(client, purpose):
    assert len(start(client, purpose)["items"]) == QUIZ_TYPES[purpose].default_length
    page = client.get("/quiz" if purpose == "general" else "/quiz/validation").text
    assert 'id="length"' in page and "required" not in page.split('id="length"')[1].split(">")[0]


def test_general_plan_shape(client):
    plan = start(client, "general")
    assert plan["purpose"] == "general"
    assert len(plan["items"]) == QUIZ_TYPES["general"].default_length
    assert plan["session_id"].startswith("s")
    item = plan["items"][0]
    assert {"word", "is_real_word", "selection", "follow_up"} <= item.keys()
    real_item = next(item for item in plan["items"] if item["is_real_word"])
    parameters = real_item["selection"]["parameters"]
    assert parameters["prediction_model"] == "shared_continuous_strength_four_buttons"
    assert {"path", "path_probability", "screens", "meaning"} <= item["follow_up"].keys()
    assert "multiple_choice" not in item["follow_up"]


@pytest.mark.parametrize("length", [20, 33])
def test_session_length_presets_and_custom(client, length):
    assert len(start(client, "general", length)["items"]) == length
    assert len(start(client, "validation", min(length, 25))["items"]) == min(length, 25)


@pytest.mark.parametrize("length", [0, -3, 100_000])
def test_session_length_out_of_range_is_rejected(client, length):
    body = {"purpose": "general", "length": length}
    assert client.post("/quiz/sessions", json=body).status_code == 422


def test_validation_plan_self_tests_all_real_items(client):
    plan = start(client, "validation", 30)
    assert plan["purpose"] == "validation"
    assert len(plan["items"]) == 30
    for item in plan["items"]:
        follow_up = item["follow_up"]
        if not item["is_real_word"]:
            assert follow_up["screens"] == ["answer"]
            continue
        assert follow_up["path"] == "self_test"
        assert follow_up["path_probability"] == 1
        assert follow_up["screens"] == ["answer", "reveal"]
        assert follow_up["meaning"]


def test_unknown_purpose_is_rejected(client):
    assert client.post("/quiz/sessions", json={"purpose": "nonsense"}).status_code == 422


@pytest.fixture
def preparing_client(settings, lexicon):
    """A client whose app prepares the next plans at startup, as it does for real."""
    ready = AppSettings(**{**settings.__dict__, "prepare_plans_on_startup": True})
    with TestClient(create_app(ready, lambda: lexicon_bank(lexicon))) as client:
        client.app.state.quiz.wait_until_idle(120)
        yield client


def test_a_prepared_plan_is_ready_before_the_tap_and_used_once(preparing_client):
    client = preparing_client
    quiz = client.app.state.quiz
    built = []
    original = quiz._build
    quiz._build = lambda *arguments: built.append(arguments) or original(*arguments)
    first = start(client, "general")
    assert not built  # taken from the prepared plan: nothing was built for the tap
    second = start(client, "general")
    assert len(built) == 1 and second["session_id"] != first["session_id"]


def test_a_prepared_plan_is_dropped_once_the_log_has_changed(preparing_client):
    client = preparing_client
    quiz = client.app.state.quiz
    plan = start(client, "validation")  # takes the prepared one
    client.post(
        f"/quiz/sessions/{plan['session_id']}/answers", json={"answers": answers_for(plan, 3)}
    )
    quiz.prepare()
    quiz.wait_until_idle(120)
    again = start(client, "validation")  # prepared again, from the new log
    assert not {i["word"] for i in again["items"]} & {i["word"] for i in plan["items"][:3]}


def test_no_quiz_draws_a_word_the_study_blocks_have_in_hand(client):
    quiz, blocks = client.app.state.quiz, client.app.state.study_blocks
    assert blocks.words_in_study() == frozenset()  # no study log yet
    in_hand = frozenset(item.word for item in quiz.bank.items[::2])  # every second word
    blocks.words_in_study = lambda: in_hand
    for purpose in ("general", "validation"):
        plan = start(client, purpose, 40)
        assert not {item["word"] for item in plan["items"]} & in_hand


def test_a_plan_prepared_before_the_study_log_changed_is_stale(preparing_client):
    client = preparing_client
    quiz, blocks = client.app.state.quiz, client.app.state.study_blocks
    built = []
    original = quiz._build
    quiz._build = lambda *arguments: built.append(arguments) or original(*arguments)
    blocks.log.parent.mkdir(parents=True, exist_ok=True)
    blocks.log.write_text("", encoding="utf-8")  # the log was written to since
    start(client, "validation")
    assert len(built) == 1  # not the prepared plan: one built now


def test_validation_plan_refreshes_when_a_reader_page_finishes(preparing_client, settings):
    client = preparing_client
    book = settings.private_repo / "books" / "a-book" / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text("# First story\n\nTest page.", encoding="utf-8")
    batch = []
    words = [item.word for item in client.app.state.quiz.bank.items[:30]]
    occurrence_lemmas = {f"0:{index}": word for index, word in enumerate(words)}
    page = {
        "visit": str(uuid4()),
        "page_view": str(uuid4()),
        "book": "a-book",
        "chapter": 0,
        "version": "a" * 16,
        "start": 0,
        "end": len(words),
    }
    batch.append(
        {
            **page,
            "id": str(uuid4()),
            "kind": "shown",
            "elapsed_ms": 0,
            "time": "2026-12-03T09:15:00+09:00",
            **page_snapshot_fields(occurrence_lemmas),
            "baseline": dict.fromkeys(occurrence_lemmas),
        }
    )
    batch.append(
        {
            **page,
            "id": str(uuid4()),
            "kind": "advance",
            "elapsed_ms": 60_000,  # two seconds a word: read, not flipped past
            "time": "2026-12-03T09:16:00+09:00",
        }
    )
    assert client.post("/reader/events", json={"events": batch}).status_code == 200
    plan = start(client, "validation", 25)
    targeted = [
        item for item in plan["items"] if item["selection"]["parameters"].get("branch") == "reading"
    ]
    assert targeted
    for item in targeted:
        parameters = item["selection"]["parameters"]
        assert parameters["reading_book"] == "a-book"
        assert parameters["reading_outcome"] == "no_tap"
        assert item["word"] in words
    response = client.post(
        f"/quiz/sessions/{plan['session_id']}/answers", json={"answers": answers_for(plan)}
    )
    assert response.status_code == 200
    logged = read_observations(settings.observations)[-len(plan["items"]) :]
    assert any(answer.selection.parameters.get("branch") == "reading" for answer in logged)


@pytest.mark.parametrize("purpose", ["general", "validation"])
def test_answers_are_recorded_with_the_plans_selection_and_purpose(client, settings, purpose):
    plan = start(client, purpose)
    before = len(read_observations(settings.observations))
    answers = answers_for(plan)
    response = client.post(
        f"/quiz/sessions/{plan['session_id']}/answers", json={"answers": answers}
    )
    assert response.json() == {"recorded": len(answers), "received": len(answers)}
    new = read_observations(settings.observations)[before:]
    assert [o.word for o in new] == [i["word"] for i in plan["items"]]
    for observation, item, answer in zip(new, plan["items"], answers, strict=True):
        planned, recorded = item["follow_up"], observation.follow_up
        assert observation.purpose == purpose
        assert observation.selection.probability == item["selection"]["probability"]
        assert recorded.path == planned["path"]
        assert recorded.path_probability == planned["path_probability"]
        assert recorded.self_grade == answer.get("self_grade")


def test_resubmitting_an_answer_is_recorded_once(client, settings):
    plan = start(client, "general")
    before = len(read_observations(settings.observations))
    url = f"/quiz/sessions/{plan['session_id']}/answers"
    first = answers_for(plan, 5)
    assert client.post(url, json={"answers": first}).json()["recorded"] == 5
    again = answers_for(plan, 8)  # a retry that also carries three new answers
    assert client.post(url, json={"answers": again}).json() == {"recorded": 3, "received": 8}
    assert client.post(url, json={"answers": again}).json()["recorded"] == 0
    assert len(read_observations(settings.observations)) == before + 8


def test_invalid_answers_are_rejected_and_nothing_is_written(client, settings):
    plan = start(client, "validation")
    before = len(read_observations(settings.observations))
    url = f"/quiz/sessions/{plan['session_id']}/answers"
    word = next(i["word"] for i in plan["items"] if i["is_real_word"])
    assert (
        client.post(url, json={"answers": [{"word": "nope", "answer": "known"}]}).status_code == 422
    )
    assert (
        client.post(url, json={"answers": [{"word": word, "answer": "maybe"}]}).status_code == 422
    )
    missing_second = {"word": word, "answer": "known"}  # validation items all have a reveal
    assert client.post(url, json={"answers": [missing_second]}).status_code == 422
    old_scale = {"word": word, "answer": "know", "self_grade": "match"}
    assert client.post(url, json={"answers": [old_scale]}).status_code == 422
    assert client.post("/quiz/sessions/s20200101T000000-abcd/answers", json={"answers": []}
                       ).status_code == 404  # fmt: skip
    assert client.post("/quiz/sessions/..%2Fx/answers", json={"answers": []}).status_code == 404
    assert len(read_observations(settings.observations)) == before


def test_plan_survives_a_server_restart(client, settings, lexicon):
    plan = start(client, "general")
    with TestClient(create_app(settings, lambda: lexicon_bank(lexicon))) as restarted:
        url = f"/quiz/sessions/{plan['session_id']}/answers"
        assert restarted.post(url, json={"answers": answers_for(plan, 2)}).json()["recorded"] == 2


def test_summary_layout_counts_and_collapsed_review_list(client):
    plan = start(client, "validation", 30)
    session_id = plan["session_id"]
    answers = []
    for item in plan["items"]:
        answer = {"word": item["word"], "answer": "unknown"}
        follow_up = item["follow_up"]
        if not item["is_real_word"]:
            answer["answer"] = "known"  # fooled by made-up words
        if "reveal" in follow_up["screens"]:
            answer["self_grade"] = "unknown"
        answer["screen_times"] = timeline_for(follow_up["screens"])
        answers.append(answer)
    client.post(f"/quiz/sessions/{session_id}/answers", json={"answers": answers})
    summary = " ".join(client.get(f"/quiz/sessions/{session_id}/summary").text.split())
    assert summary.index("See results") < summary.index("New quiz") < summary.index("<section")
    assert 'href="/results"' in summary and 'href="/quiz/validation"' in summary
    assert "<details" in summary and "<details open" not in summary  # closed by default
    assert "Words to look at again" in summary
    real = [i for i in plan["items"] if i["is_real_word"]]
    assert real[0]["word"] in summary and real[0]["follow_up"]["meaning"] in summary
    made_up = [i for i in plan["items"] if not i["is_real_word"]]
    assert not made_up or "made-up word, answered known" in summary
    # the counts are the four answers of the session's scale, most knowledge first
    labels = ["known", "guess", "familiar", "unknown"]
    positions = [summary.index(f'<span class="label">{label}</span>') for label in labels]
    assert positions == sorted(positions) and summary.count('class="label"') == 4
    assert f'<span class="value">{len(real)}</span><span class="label">unknown</span>' in summary
    assert client.get("/quiz/sessions/s20200101T000000-abcd/summary").status_code == 404


def test_a_started_plan_is_kept_in_the_private_repository(client, settings, lexicon):
    plan = start(client, "validation", 5)
    stored = settings.private_repo / PLANS_FOLDER / f"{plan['session_id']}.json"
    shown = json.loads(stored.read_text(encoding="utf-8"))
    assert [item["word"] for item in shown["items"]] == [item["word"] for item in plan["items"]]
    assert not (settings.cache_dir / "sessions").exists()
    assert settings.private_repo / PLANS_FOLDER in client.app.state.backup._log_paths
    # a server started later goes on with the quiz
    with TestClient(create_app(settings, lambda: lexicon_bank(lexicon))) as later:
        response = post_records(later, plan, answers=answers_for(plan, 1))
        assert response.status_code == 200 and response.json()["recorded"] == 1


def test_finishing_a_session_starts_a_background_backup(client):
    plan = start(client, "general", 5)
    response = client.post(f"/quiz/sessions/{plan['session_id']}/finish")
    assert response.status_code == 202
    client.app.state.backup.wait_until_idle(30)
    status = client.get("/backup/status").json()
    assert status["finished"] and "not a git repository" in status["message"]  # none in tests
    assert client.post("/quiz/sessions/s20200101T000000-abcd/finish").status_code == 404


def test_general_quiz_without_a_log_is_unavailable(settings, lexicon, tmp_path):
    empty = AppSettings(**{**settings.__dict__, "observations": tmp_path / "none.jsonl"})
    with TestClient(create_app(empty, lambda: lexicon_bank(lexicon))) as fresh:
        assert fresh.post("/quiz/sessions", json={"purpose": "general"}).status_code == 503


def post_records(client, plan, **records):
    url = f"/quiz/sessions/{plan['session_id']}/answers"
    return client.post(url, json=records)


def test_corrections_and_flags_are_written_and_read_back(client, settings):
    plan = start(client, "validation", 8)
    answers = answers_for(plan)
    first = plan["items"][0]
    graded = next(a for a in answers if "self_grade" in a)
    corrected_grade = "unknown" if graded["self_grade"] == "known" else "known"
    changes = [
        {"word": first["word"], "field": "answer", "old": answers[0]["answer"], "new": "guess",
         "number": 1, "time": LATER},
        {"word": graded["word"], "field": "self_grade", "old": graded["self_grade"],
         "new": corrected_grade, "number": 2, "time": LATER},
    ]  # fmt: skip
    flags = [
        {
            "word": first["word"],
            "screen": "answer",
            "flagged": True,
            "note": None,
            "number": 3,
            "time": LATER,
        },
        {
            "word": first["word"],
            "screen": "reveal",
            "flagged": True,
            "note": "odd",
            "number": 4,
            "time": LATER,
        },
    ]
    result = post_records(client, plan, answers=answers, corrections=changes, flags=flags)
    assert result.json() == {"recorded": len(answers) + 4, "received": len(answers) + 4}
    assert post_records(client, plan, corrections=changes, flags=flags).json()["recorded"] == 0
    log = read_log(settings.observations)
    effective = {o.word: o for o in log.observations}
    assert effective[first["word"]].answer == "guess"
    assert effective[graded["word"]].follow_up.self_grade == corrected_grade
    assert [(c.field, c.old, c.new) for c in log.corrections][0][0] == "answer"
    assert [f.note for f in log.flags] == [None, "odd"]
    assert log.flags[0].target == f"{plan['session_id']}-000" and log.flags[0].source.endswith(
        plan["session_id"]
    )
    assert log.flagged_ids() == {f"{plan['session_id']}-000"}
    lines = [json.loads(line) for line in settings.observations.read_text().splitlines()]
    assert {line.get("kind") for line in lines[-4:]} == {"correction", "flag"}
    assert (
        next(line for line in lines if line["id"] == f"{plan['session_id']}-000")["answer"]
        == (answers[0]["answer"])
    )  # the original tap stays in the log


def test_a_flag_or_correction_without_its_answer_is_refused(client, settings):
    plan = start(client, "validation", 4)
    word = plan["items"][0]["word"]
    before = settings.observations.read_text()
    flag = {"word": word, "screen": "answer", "flagged": True, "note": None, "number": 1}
    assert post_records(client, plan, flags=[flag]).status_code == 422
    answers = answers_for(plan, 1)
    for not_a_button in ("maybe", "know"):  # "know" is a button of the old scale
        bad_value = {"word": word, "field": "answer", "old": "known", "new": not_a_button}
        bad_value |= {"number": 2, "time": LATER}
        refused = post_records(client, plan, answers=answers, corrections=[bad_value])
        assert refused.status_code == 422
    # the second tap takes its two buttons, whatever the first tap was
    bad_second = {"word": word, "field": "self_grade", "old": "known", "new": "guess"}
    refused = post_records(client, plan, corrections=[bad_second | {"number": 3, "time": LATER}])
    assert refused.status_code == 422
    assert settings.observations.read_text() == before


def test_the_summary_review_list_marks_flagged_words(client):
    plan = start(client, "validation", 6)
    answers = [{**a, "answer": "known"} for a in answers_for(plan)]
    for answer in answers:
        if "self_grade" in answer:
            answer["self_grade"] = "known"
    flagged = next(item["word"] for item in plan["items"] if item["is_real_word"])
    flag = {
        "word": flagged,
        "screen": "reveal",
        "flagged": True,
        "note": None,
        "number": 1,
        "time": LATER,
    }
    post_records(client, plan, answers=answers, flags=[flag])
    summary = " ".join(client.get(f"/quiz/sessions/{plan['session_id']}/summary").text.split())
    assert "Words to look at again (" in summary and flagged in summary and "flag-mark" in summary
    assert summary.count("flag-mark") == 1
    unflag = {**flag, "flagged": False, "number": 2}
    post_records(client, plan, flags=[unflag])
    summary = client.get(f"/quiz/sessions/{plan['session_id']}/summary").text
    assert "flag-mark" not in summary


def test_screen_times_are_stored_and_phone_times_kept_on_flags(client, settings):
    plan = start(client, "validation", 4)
    answers = answers_for(plan)
    bare = {key: value for key, value in answers[0].items() if key != "screen_times"}
    assert post_records(client, plan, answers=[bare]).status_code == 422
    flag = {"word": answers[0]["word"], "screen": "answer", "flagged": True, "note": None,
            "number": 1, "time": LATER}  # fmt: skip
    assert post_records(client, plan, answers=answers, flags=[flag]).status_code == 200
    log = read_log(settings.observations)
    written = [o for o in log.observations if o.id.startswith(plan["session_id"])]
    assert [o.screen_times.time_zone for o in written] == ["Asia/Seoul"] * 4
    first = written[0].screen_times.screens
    assert [s.screen for s in first] == plan["items"][0]["follow_up"]["screens"]
    assert log.flags[0].time == LATER


def test_the_time_a_screen_was_hidden_is_stored_with_it(client, settings):
    plan = start(client, "validation", 4)
    answers = answers_for(plan)
    answers[0]["screen_times"]["screens"][0]["hidden_ms"] = 300  # of its 800 ms
    assert post_records(client, plan, answers=answers).status_code == 200
    written = [
        o
        for o in read_log(settings.observations).observations
        if o.id.startswith(plan["session_id"])
    ]
    first, second = (o.screen_times.screens[0] for o in written[:2])
    assert (first.hidden_ms, first.visible_ms) == (300, 500)
    assert (second.hidden_ms, second.visible_ms) == (None, 800)  # a page that sends none
    script = client.get("/static/quiz_timeline.js").text
    assert "visibilitychange" in script and "hidden_ms: hidden" in script


def test_opened_dictionary_sections_are_stored_with_the_screen(client, settings):
    plan = start(client, "validation", 4)
    answers = answers_for(plan)
    opened = [
        {"action": "definitions_opened", "at": LATER},
        {"action": "examples_opened", "at": LATER},
    ]
    first = answers[0]["screen_times"]["screens"][-1]
    first["actions"] = opened  # the sections were opened on the last screen of the first item
    assert post_records(client, plan, answers=answers).status_code == 200
    written = [
        o
        for o in read_log(settings.observations).observations
        if o.id.startswith(plan["session_id"])
    ]
    assert [a.action for a in written[0].screen_times.screens[-1].actions] == [
        "definitions_opened", "examples_opened"
    ]  # fmt: skip
    assert all(not s.actions for o in written[1:] for s in o.screen_times.screens)


def star_record(word, wanted, number):
    return {"word": word, "wanted": wanted, "number": number, "time": LATER}


@pytest.mark.parametrize("purpose", ["general", "validation"])
def test_both_quiz_pages_offer_the_star_and_the_flag(client, purpose):
    page = client.get("/quiz" if purpose == "general" else "/quiz/validation").text
    assert 'data-learn-later="true"' in page and 'id="learn-later"' in page
    assert 'id="flag"' in page and 'id="flag-note"' in page and "data-flag" not in page


def test_stars_are_written_read_back_and_listed_in_the_summary(client, settings):
    plan = start(client, "general", 8)
    answers = answers_for(plan)
    first, second = plan["items"][0], plan["items"][1]
    stars = [
        star_record(first["word"], True, 1),
        star_record(second["word"], True, 2),
        star_record(second["word"], False, 3),  # taken off again
    ]
    result = post_records(client, plan, answers=answers, learn_later=stars)
    assert result.json() == {"recorded": len(answers) + 3, "received": len(answers) + 3}
    assert post_records(client, plan, learn_later=stars).json()["recorded"] == 0
    log = read_log(settings.observations)
    assert log.learn_later_ids() == {f"{plan['session_id']}-000"}
    assert [line.wanted for line in log.learn_later] == [True, True, False]
    assert log.learn_later[0].time == LATER and log.learn_later[0].word == first["word"]
    summary = " ".join(client.get(f"/quiz/sessions/{plan['session_id']}/summary").text.split())
    assert "Starred to learn later (1)" in summary
    section = summary[summary.index("Starred to learn later") :]
    assert first["word"] in section and second["word"] not in section
    assert "<details open" not in summary  # collapsible, closed by default


def test_a_star_without_its_answer_is_refused(client, settings):
    plan = start(client, "general", 4)
    before = settings.observations.read_text()
    star = star_record(plan["items"][0]["word"], True, 1)
    assert post_records(client, plan, learn_later=[star]).status_code == 422
    assert settings.observations.read_text() == before


def test_a_session_without_stars_has_no_starred_section(client):
    plan = start(client, "general", 4)
    post_records(client, plan, answers=answers_for(plan))
    summary = client.get(f"/quiz/sessions/{plan['session_id']}/summary").text
    assert "Starred to learn later" not in summary


def test_a_word_answered_in_one_session_can_return_in_the_next_with_its_history(
    preparing_client,
):
    client = preparing_client
    first = start(client, "general", 40)  # takes the prepared plan
    answers = answers_for(first)
    client.post(f"/quiz/sessions/{first['session_id']}/answers", json={"answers": answers})
    in_first = {i["word"] for i in first["items"] if i["is_real_word"]}
    client.app.state.quiz.prepare()  # what finishing a session does
    client.app.state.quiz.wait_until_idle(120)
    history = read_observations(client.app.state.settings.observations)
    second = start(client, "general", 40)
    returned = [i for i in second["items"] if i["is_real_word"] and i["word"] in in_first]
    for item in returned:  # the history includes the fixture log's own answers, if any
        earlier = [o for o in history if o.word == item["word"]]
        recorded = item["selection"]["parameters"]
        assert item["selection"]["design"] == design.UNCERTAINTY_FLOOR_DESIGN
        assert recorded["earlier_answer_count"] == len(earlier) >= 1
        assert recorded["meaning_shown_before"] == any(map(meaning_was_shown, earlier))
