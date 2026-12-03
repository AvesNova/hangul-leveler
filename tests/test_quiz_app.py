"""The quiz endpoints on synthetic data: plans, recording answers, summary. Logs are temporary."""

import json
import random
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from leveler.app.chart_theme import PALETTES, css_variables
from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from leveler.learner import quiz_design as design
from leveler.learner.item_bank import Item, MeaningOptions
from leveler.learner.observations import read_log, read_observations
from leveler.learner.quiz_repeats import REPEAT_DESIGN, repeat_candidates
from leveler.learner.quiz_session import QuizBank
from leveler.learner.quiz_types import QUIZ_TYPES


def _letters(number: int) -> str:
    return "w" + "".join(chr(97 + int(digit)) for digit in str(number))


def lexicon_bank(lexicon) -> QuizBank:
    """A quiz bank from the test lexicon's lemmas, each with a gloss, plus made-up words."""
    ranked = sorted(
        (min(e.rank for e in es if e.rank), word)
        for word, es in lexicon.by_lemma.items()
        if any(e.rank for e in es)
    )
    items = [  # English glosses with distinct content words, as the option rules need
        Item(word, "NOUN", rank, f"the {_letters(number)} thing", "krdict", (), "명사")
        for number, (rank, word) in enumerate(ranked[::4])
    ]
    options = MeaningOptions(items, random.Random(0))
    made_up = [
        {"word": f"가나{i}", "pos": "NOUN", "base": items[i].word, "base_rank": 500}
        for i in range(30)
    ]
    return QuizBank(items, made_up, options, design.checkable_words(items, options))


@pytest.fixture(scope="module")
def shared_cache(tmp_path_factory):
    """One model cache for the module: every test starts from the same log, so one fit serves."""
    return tmp_path_factory.mktemp("cache")


@pytest.fixture
def settings(lexicon_path, learner_args, tmp_path, shared_cache) -> AppSettings:
    """Settings whose observation log is a temporary copy."""
    log = tmp_path / "observations.jsonl"
    shutil.copy(learner_args[1], log)
    return AppSettings(
        lexicon=lexicon_path,
        observations=log,
        facts=Path(learner_args[3]),
        cache_dir=shared_cache,
        private_repo=tmp_path / "no_repo",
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
        answer = {"word": item["word"], "answer": "know" if index % 2 else "dont_know",
                  "response_ms": 900 + index}  # fmt: skip
        if "multiple_choice" in follow_up["screens"]:
            choice = follow_up["multiple_choice"]
            pick = choice["correct_option"] if index % 4 else choice["options"][0]
            answer["multiple_choice"] = {"chosen": pick}
        if "self_grade" in follow_up["screens"]:
            answer["self_grade"] = ("knew", "half", "no_idea")[index % 3]
        answer["screen_times"] = timeline_for(follow_up["screens"])
        answers.append(answer)
    return answers


def test_home_and_quiz_pages(client):
    home = client.get("/").text
    assert 'href="/quiz"' in home and 'href="/quiz/validation"' in home
    page = client.get("/quiz").text
    assert 'data-purpose="general"' in page and "/static/quiz.js" in page
    assert 'data-answer="dont_know"' in page and ">don&#39;t know<" in page
    assert [f'data-length="{n}"' in page for n in (20, 40, 80)] == [True] * 3
    assert 'id="length"' in page and ">Finish early<" in page and "Abandon" not in page
    for label in ("Knew it", "Half knew", "No idea"):
        assert f">{label}<" in page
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


def test_general_made_up_words_have_no_card_and_validation_ones_do(client):
    for purpose, screens in (("general", ["answer"]), ("validation", ["answer", "made_up"])):
        made_up = []  # made-up words are 6% of slots: collect them over a few sessions
        for _ in range(5):
            made_up += [i for i in start(client, purpose, 80)["items"] if not i["is_real_word"]]
        assert made_up and all(i["follow_up"]["screens"] == screens for i in made_up)
    assert not QUIZ_TYPES["general"].offers_flag and QUIZ_TYPES["validation"].offers_flag
    assert 'data-flag="true"' in client.get("/quiz/validation").text
    assert 'data-flag="false"' in client.get("/quiz").text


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
    assert {"path", "path_probability", "screens", "multiple_choice"} <= item["follow_up"].keys()
    choices = [i["follow_up"]["multiple_choice"] for i in plan["items"]]
    for choice in filter(None, choices):
        assert len(choice["options"]) == 5 and choice["correct_option"] in choice["options"]
        assert choice["offers_dont_know"] is True


@pytest.mark.parametrize("length", [20, 33])
def test_session_length_presets_and_custom(client, length):
    assert len(start(client, "general", length)["items"]) == length
    assert len(start(client, "validation", min(length, 25))["items"]) == min(length, 25)


@pytest.mark.parametrize("length", [0, -3, 100_000])
def test_session_length_out_of_range_is_rejected(client, length):
    body = {"purpose": "general", "length": length}
    assert client.post("/quiz/sessions", json=body).status_code == 422


def test_validation_plan_is_forced_choice_or_self_test(client):
    plan = start(client, "validation", 30)
    assert plan["purpose"] == "validation"
    real = [item for item in plan["items"] if item["is_real_word"]]
    assert real
    for item in real:
        follow_up = item["follow_up"]
        assert follow_up["path"] in ("self_test", "multiple_choice")
        if follow_up["path"] == "multiple_choice":
            assert follow_up["multiple_choice"]["offers_dont_know"] is False
            assert follow_up["screens"] == ["answer", "multiple_choice", "reveal"]
        else:
            assert follow_up["screens"] == ["answer", "reveal", "self_grade"]
    made_up = [item for item in plan["items"] if not item["is_real_word"]]
    assert all(i["follow_up"]["screens"] == ["answer", "made_up"] for i in made_up)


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
        assert (recorded.multiple_choice is not None) == ("multiple_choice" in answer)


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
        client.post(url, json={"answers": [{"word": "nope", "answer": "know"}]}).status_code == 422
    )
    assert (
        client.post(url, json={"answers": [{"word": word, "answer": "maybe"}]}).status_code == 422
    )
    missing_grade = {"word": word, "answer": "know"}  # validation items all end in a self-grade
    assert client.post(url, json={"answers": [missing_grade]}).status_code == 422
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
        answer = {"word": item["word"], "answer": "dont_know"}
        follow_up = item["follow_up"]
        if not item["is_real_word"]:
            answer["answer"] = "know"  # fooled by made-up words
        if "multiple_choice" in follow_up["screens"]:
            answer["multiple_choice"] = {"chosen": follow_up["multiple_choice"]["options"][0]}
            if follow_up["multiple_choice"]["options"][0] == follow_up["meaning"]:
                answer["multiple_choice"]["chosen"] = follow_up["multiple_choice"]["options"][1]
        if "self_grade" in follow_up["screens"]:
            answer["self_grade"] = "no_idea"
        answer["screen_times"] = timeline_for(follow_up["screens"])
        answers.append(answer)
    client.post(f"/quiz/sessions/{session_id}/answers", json={"answers": answers})
    summary = " ".join(client.get(f"/quiz/sessions/{session_id}/summary").text.split())
    assert summary.index("See results") < summary.index("New quiz") < summary.index("<section")
    assert 'href="/results"' in summary and 'href="/quiz/validation"' in summary
    assert "<details" in summary and "<details open" not in summary  # closed by default
    assert "Words to look at again" in summary
    asked = sum(1 for i in plan["items"] if i["follow_up"]["multiple_choice"])
    assert f"Multiple choice right: 0 of {asked}" in summary
    real = [i for i in plan["items"] if i["is_real_word"]]
    assert real[0]["word"] in summary and real[0]["follow_up"]["meaning"] in summary
    made_up = [i for i in plan["items"] if not i["is_real_word"]]
    assert not made_up or "made-up word, answered know" in summary
    assert client.get("/quiz/sessions/s20200101T000000-abcd/summary").status_code == 404


def test_finishing_a_session_starts_a_background_backup(client):
    plan = start(client, "general", 5)
    response = client.post(f"/quiz/sessions/{plan['session_id']}/finish")
    assert response.status_code == 202
    client.app.state.backup.wait_until_idle(30)
    status = client.get("/backup/status").json()
    assert status["state"] == "done" and "skipped" in status["message"]  # no repository in tests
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
    changes = [
        {"word": first["word"], "field": "answer", "old": answers[0]["answer"], "new": "unsure",
         "number": 1, "time": LATER},
        {"word": graded["word"], "field": "self_grade", "old": graded["self_grade"], "new": "half",
         "number": 2, "time": LATER},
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
            "screen": "made_up",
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
    assert effective[first["word"]].answer == "unsure"
    assert effective[graded["word"]].follow_up.self_grade == "half"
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
    bad_value = {"word": word, "field": "answer", "old": "know", "new": "maybe", "number": 2}
    assert post_records(client, plan, answers=answers, corrections=[bad_value]).status_code == 422
    assert settings.observations.read_text() == before


def test_the_summary_review_list_marks_flagged_words(client):
    plan = start(client, "validation", 6)
    answers = [{**a, "answer": "know"} for a in answers_for(plan)]
    for answer, item in zip(answers, plan["items"], strict=True):
        if "multiple_choice" in answer:
            answer["multiple_choice"] = {
                "chosen": item["follow_up"]["multiple_choice"]["correct_option"]
            }
    flagged = plan["items"][1]["word"]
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


def star_record(word, wanted, number):
    return {"word": word, "wanted": wanted, "number": number, "time": LATER}


@pytest.mark.parametrize("purpose", ["general", "validation"])
def test_both_quiz_pages_offer_the_star_and_only_validation_the_flag(client, purpose):
    page = client.get("/quiz" if purpose == "general" else "/quiz/validation").text
    assert 'data-learn-later="true"' in page and 'id="learn-later"' in page
    assert f'data-flag="{"true" if purpose == "validation" else "false"}"' in page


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


def test_a_word_answered_in_one_session_is_not_a_repeat_in_the_next_within_the_gap(
    preparing_client, settings
):
    client = preparing_client
    quiz = client.app.state.quiz
    first = start(client, "general", 40)  # takes the prepared plan
    answers = answers_for(first)
    client.post(f"/quiz/sessions/{first['session_id']}/answers", json={"answers": answers})
    asked = {i["word"] for i in first["items"]}
    quiz.prepare()  # what finishing a session does
    quiz.wait_until_idle(120)
    now = datetime.now(UTC)
    history = read_observations(settings.observations)
    setting = QUIZ_TYPES["general"].repeats
    assert not asked & {c.word for c in repeat_candidates(history, setting, now)}
    later = now + timedelta(hours=12.5)  # after the minimum gap they are eligible again
    unrevealed = {a["word"] for a, i in zip(answers, first["items"], strict=True)
                  if i["is_real_word"] and i["follow_up"]["path"] == "none"
                  and i["selection"]["design"] != REPEAT_DESIGN}  # fmt: skip
    assert unrevealed <= {c.word for c in repeat_candidates(history, setting, later)}
    second = start(client, "general", 40)
    assert not asked & {i["word"] for i in second["items"]}
    repeats = [i for i in second["items"] if i["selection"]["design"] == REPEAT_DESIGN]
    assert repeats  # the synthetic log's old answers are in the pool
    assert all(i["selection"]["parameters"]["gap_hours"] >= 12 for i in repeats)
