"""The web app and the observation-log backup, on synthetic data and temporary git repositories."""

import subprocess
import threading
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from leveler.app import main as main_module
from leveler.app.backup import BackupError, backup_logs
from leveler.app.backup_scheduler import BackgroundBackup
from leveler.app.chart_theme import ANSWER_LABELS, ANSWER_STYLES, PALETTES, resolve_colours
from leveler.app.charts import CALIBRATION_COLOURS, band_counts_chart, calibration_chart
from leveler.app.cli import tailscale_command
from leveler.app.main import create_app
from leveler.app.quiz_summary import SessionLog, summarise_session
from leveler.app.results import WordAnswer, band_rows
from leveler.app.settings import AppSettings
from leveler.cli import build_parser
from leveler.learner.observations import (
    ANSWERS_OF_SCALE,
    FOUR_BUTTON_SCALE,
    THREE_BUTTON_SCALE,
    FollowUp,
    Observation,
)
from private_repo import current_format_repo


@pytest.fixture(scope="module")
def settings(lexicon_path, learner_args, tmp_path_factory) -> AppSettings:
    observations, facts, cache_dir = (learner_args[i] for i in (1, 3, 5))
    return AppSettings(
        lexicon=lexicon_path,
        observations=Path(observations),
        facts=Path(facts),
        cache_dir=Path(cache_dir),
        private_repo=current_format_repo(tmp_path_factory.mktemp("no_repo")),
        bootstrap_repetitions=3,
        backup_on_shutdown=False,
        prepare_plans_on_startup=False,
        backup_interval_seconds=None,
    )


@pytest.fixture(scope="module")
def client(settings):
    with TestClient(create_app(settings)) as client:
        client.app.state.results.wait_until_idle(120)
        yield client


def test_home_links_to_results_and_quiz(client):
    page = client.get("/").text
    assert 'name="viewport" content="width=device-width, initial-scale=1"' in page
    assert 'href="/results"' in page and 'href="/quiz"' in page


def test_home_says_when_the_preparation_has_stopped(client, monkeypatch):
    assert 'role="alert"' not in client.get("/").text
    message = "Preparing story has stopped: its ceiling of $3.00 a day is reached."
    monkeypatch.setattr(client.app.state.preparer, "trouble", lambda: [message])
    assert f'<p class="error" role="alert">{message}</p>' in client.get("/").text


def test_home_and_the_reader_menu_share_one_sync_button(client):
    home = client.get("/").text
    assert 'id="sync"' in home and "syncButton(" in home
    for path in ("/reader", "/dev/reader"):
        menu = client.get(path).text.split('<dialog id="reader-menu"')[1].split("</dialog>")[0]
        assert 'id="sync" aria-label="Sync"' in menu
    assert "export function syncButton(" in client.get("/static/sync.js").text
    assert 'syncButton(element("sync")' in client.get("/static/reader.js").text


def test_vendored_scripts_are_served_locally(client):
    for name in ("htmx.min.js", "vega.min.js", "vega-lite.min.js", "vega-embed.min.js"):
        assert client.get(f"/static/{name}").status_code == 200


def test_replies_are_compressed_for_a_client_that_accepts_it(client):
    plain = client.get("/static/vega.min.js", headers={"Accept-Encoding": "identity"})
    assert "content-encoding" not in plain.headers
    compressed = client.get("/static/vega.min.js", headers={"Accept-Encoding": "gzip"})
    assert compressed.headers["content-encoding"] == "gzip"
    assert compressed.content == plain.content  # the client unpacks it
    assert compressed.num_bytes_downloaded < len(plain.content) / 2  # bytes on the wire
    # a JSON reply too, once it is large enough to be worth it; a small one is left alone
    chart = client.get("/results/charts/recall.json", headers={"Accept-Encoding": "gzip"})
    assert len(chart.content) >= 1000 and chart.headers["content-encoding"] == "gzip"
    small = client.get("/app-version", headers={"Accept-Encoding": "gzip"})
    assert "content-encoding" not in small.headers


def test_results_body_shows_estimate_counts_and_charts(client):
    body = client.get("/results/body").text
    assert "words recalled" in body and "90% range" in body
    assert "hx-trigger" not in body and 'data-version="1"' in body  # no polling in the content
    for name in ("recall", "bands", "calibration"):
        assert f"/results/charts/{name}.json" in body


def test_chart_specifications(client):
    prior = client.get("/results/charts/recall.json").json()
    curve = prior["layer"][0]["data"]["values"]
    assert {"recall", "unknown", "learning", "known"} <= set(curve[0])
    answered = prior["datasets"]["answered"]
    # the committed answers are on the old three buttons: shown as what they were
    assert curve and answered and {row["answer"] for row in answered} <= {"old: know", "old: new"}
    assert {row["scale"] for row in answered} == {"three buttons (old)"}
    colours = prior["layer"][-2]["encoding"]["color"]["scale"]
    assert set(colours["domain"]) == {row["answer"] for row in answered}
    assert len({row["word"] for row in answered}) == len(answered)  # one dot per word
    assert all(0 <= row["height"] <= 1 and row["details"] for row in answered)
    assert prior["config"]["legend"]["orient"] == "bottom" and prior["width"] == "container"
    assert {row["dot_id"] for row in answered} == set(range(len(answered)))
    bands = client.get("/results/charts/bands.json").json()["data"]["values"]
    assert len(bands) == 15 and sum(row["count"] for row in bands) > 0
    calibration = client.get("/results/charts/calibration.json").json()
    assert len(calibration["datasets"]["bands"]) in (10, 20)
    assert client.get("/results/charts/nothing.json").status_code == 404


def test_answers_of_the_two_scales_are_never_counted_or_drawn_as_one():
    assert {scale: {a for s, a in ANSWER_STYLES if s == scale} for scale in ANSWERS_OF_SCALE} == {
        scale: set(answers) for scale, answers in ANSWERS_OF_SCALE.items()
    }
    assert len(set(ANSWER_LABELS)) == len(ANSWER_STYLES) == 7  # "familiar" is two answers
    latest = [
        WordAnswer("가", 120, THREE_BUTTON_SCALE, "familiar"),
        WordAnswer("나", 150, FOUR_BUTTON_SCALE, "familiar"),
        WordAnswer("다", 180, FOUR_BUTTON_SCALE, "guess"),
        WordAnswer("라", 6000, THREE_BUTTON_SCALE, "know"),
    ]
    rows = band_rows(latest)
    assert len(rows) == 5 * 7 and sum(row["count"] for row in rows) == 4
    counted = {(row["scale"], row["answer"]): row["count"] for row in rows if row["count"]}
    assert counted == {
        ("three buttons (old)", "old: familiar"): 1,
        ("four buttons", "familiar"): 1,
        ("four buttons", "guess"): 1,
        ("three buttons (old)", "old: know"): 1,
    }
    chart = band_counts_chart(rows)
    assert chart["encoding"]["xOffset"]["sort"] == ["four buttons", "three buttons (old)"]
    assert chart["encoding"]["color"]["scale"]["domain"] == list(ANSWER_LABELS)
    # a log of one scale shows only that scale
    only_new = band_rows(latest[1:3])
    assert len(only_new) == 5 * 4 and {row["scale"] for row in only_new} == {"four buttons"}
    assert band_counts_chart(only_new)["encoding"]["color"]["scale"]["domain"] == [
        "known",
        "guess",
        "familiar",
        "unknown",
    ]
    assert band_rows([]) == []
    # every calibration reading has a colour of its own, and only those with rows are listed
    readings = ['second tap "Known"', 'first tap "know"']
    rows = [
        {"reading": r, "predicted": 0.5, "observed": 0.5, "n": 3, "details": r} for r in readings
    ]
    scale = calibration_chart(rows)["layer"][1]["encoding"]["color"]["scale"]
    assert scale["domain"] == readings and len(set(scale["range"])) == 2
    assert len(set(CALIBRATION_COLOURS.values())) == len(CALIBRATION_COLOURS) == 5


def session_of(scale: str, answers: list[tuple[str, str | None]]) -> SessionLog:
    observations = []
    for number, (answer, second) in enumerate(answers):
        follow_up = FollowUp.none()
        if second is not None:
            protocol = "conditioned" if scale == THREE_BUTTON_SCALE else None
            follow_up = FollowUp("self_test", 1.0, True, None, second, protocol)
        observations.append(
            Observation(
                id=f"o{number}",
                time="2026-12-18T09:00:00.000+00:00",
                source="quiz/s1",
                kind="vocabulary_answer",
                word=f"단어{number}",
                part_of_speech="NOUN",
                is_real_word=True,
                answer_scale=scale,
                answer=answer,
                response_ms=900,
                purpose="general",
                selection=None,
                follow_up=follow_up,
                screen_times=None,
            )
        )
    return SessionLog(observations, frozenset(), frozenset())


def test_a_session_is_summarised_on_the_scale_it_was_answered_on():
    taps = [("known", "known"), ("known", "unknown"), ("guess", None), ("familiar", None)]
    summary = summarise_session(session_of(FOUR_BUTTON_SCALE, taps + [("unknown", None)]), {})
    assert summary.answer_counts == {"known": 2, "guess": 1, "familiar": 1, "unknown": 1}
    # to look at again: unknown first, or unknown after the meaning
    assert [(entry.word, entry.reason) for entry in summary.review] == [
        ("단어1", "unknown after the meaning"),
        ("단어4", "unknown"),
    ]
    old = [("know", "match"), ("know", "miss"), ("familiar", "unrecognized"), ("new", None)]
    summary = summarise_session(session_of(THREE_BUTTON_SCALE, old), {})
    assert summary.answer_counts == {"old: know": 2, "old: familiar": 1, "old: new": 1}
    assert [entry.reason for entry in summary.review] == [
        "meaning missed",
        "meaning not recognized",
        "new",
    ]
    assert summarise_session(SessionLog([], frozenset(), frozenset()), {}).answered == 0
    mixed = session_of(FOUR_BUTTON_SCALE, taps).observations
    mixed += session_of(THREE_BUTTON_SCALE, old).observations
    with pytest.raises(ValueError, match="more than one scale"):
        summarise_session(SessionLog(mixed, frozenset(), frozenset()), {})


def test_chart_colours_follow_the_requested_scheme(client):
    light = client.get("/results/charts/recall.json?scheme=light").text
    dark = client.get("/results/charts/recall.json?scheme=dark").text
    assert "var(--" not in light and "var(--" not in dark
    assert PALETTES["light"]["ink"] in light and PALETTES["dark"]["ink"] in dark
    assert PALETTES["dark"]["ink"] not in light
    assert client.get("/results/charts/recall.json?scheme=sepia").status_code == 422
    assert resolve_colours({"a": ["var(--ink)", "plain"]}, "dark") == {
        "a": [PALETTES["dark"]["ink"], "plain"]
    }


def test_results_page_keeps_its_content_and_only_polls_a_status_line(settings):
    with TestClient(create_app(settings)) as fresh:
        page = fresh.get("/results").text
        fresh.app.state.results.wait_until_idle(120)
        results_container = page[page.index('id="results"') :]
    assert 'hx-get="/results/status"' in page and "Computing the first numbers" in page
    assert 'hx-get="/results/body"' in results_container  # the content is fetched, not polled
    assert "every" not in results_container.split("</div>")[0]


def test_status_asks_for_the_content_once_when_a_new_version_is_ready(client):
    version = client.app.state.results.snapshot().version
    stale = client.get("/results/status", params={"shown": str(version - 1)})
    assert stale.headers["HX-Trigger"] == "resultsChanged" and "hx-trigger" not in stale.text
    current = client.get("/results/status", params={"shown": str(version)})
    assert "HX-Trigger" not in current.headers


def test_missing_log_is_reported_on_the_page(settings, tmp_path):
    missing = AppSettings(**{**settings.__dict__, "observations": tmp_path / "none.jsonl"})
    with TestClient(create_app(missing)) as fresh:
        fresh.app.state.results.wait_until_idle(60)
        assert "could not be computed" in fresh.get("/results/status").text


def test_tailscale_command_and_parser():
    assert tailscale_command(8765) == ["tailscale", "serve", "--bg", "8765"]
    args = build_parser().parse_args(["app", "--tailscale"])
    assert args.port == 8765 and args.tailscale


# --- backup -----------------------------------------------------------------------------


def git(directory, *arguments):
    subprocess.run(["git", "-C", str(directory), *arguments], check=True, capture_output=True)


@pytest.fixture
def private_repo(tmp_path):
    """A repository with a bare remote and one committed observation line."""
    remote, repo = tmp_path / "remote.git", tmp_path / "private"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(remote)], check=True,
                   capture_output=True)  # fmt: skip
    current_format_repo(repo)
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "test")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "remote", "add", "origin", str(remote))
    log = repo / "learner" / "observations.jsonl"
    log.parent.mkdir()
    log.write_text('{"id": "a"}\n', encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "first")
    git(repo, "push", "-u", "origin", "main")
    return repo, log, remote


def test_backup_commits_and_pushes_new_answers_only_when_changed(private_repo):
    repo, log, remote = private_repo
    assert "unchanged" in backup_logs(repo, (log,))
    log.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c"}\n', encoding="utf-8")
    message = backup_logs(repo, (log,), today=date(2026, 12, 2))
    assert "Observations: 2 new answers (2026-12-02)" in message
    subject = subprocess.run(["git", "-C", str(remote), "log", "-1", "--format=%s", "main"],
                             check=True, capture_output=True, text=True).stdout.strip()  # fmt: skip
    assert subject == "Observations: 2 new answers (2026-12-02)"


def test_backup_is_a_no_op_outside_a_git_repository(tmp_path):
    log = tmp_path / "observations.jsonl"
    log.write_text("{}\n", encoding="utf-8")
    assert "skipped" in backup_logs(tmp_path, (log,))


def test_backup_reports_git_failures(private_repo):
    repo, log, _ = private_repo
    git(repo, "remote", "set-url", "origin", str(repo / "nowhere"))
    log.write_text('{"id": "a"}\n{"id": "b"}\n', encoding="utf-8")
    with pytest.raises(BackupError, match="push"):
        backup_logs(repo, (log,))


def test_backup_endpoint_and_shutdown_hook(settings, private_repo):
    repo, log, remote = private_repo
    pointed = AppSettings(
        **{
            **settings.__dict__,
            "private_repo": repo,
            "observations": log,
            "backup_on_shutdown": True,
        }
    )
    with TestClient(create_app(pointed)) as client:
        reading = client.app.state.reader.reading_log.path
        reading.parent.mkdir()
        reading.write_text('{"id": "page-a"}\n', encoding="utf-8")
        other = repo / "unrelated.txt"
        other.write_text("unrelated change", encoding="utf-8")
        git(repo, "add", "--", other.name)
        log.write_text('{"id": "a"}\n{"id": "b"}\n', encoding="utf-8")
        assert client.post("/backup").status_code == 202
        client.app.state.backup.wait_until_idle(30)
        message = client.get("/backup/status").json()["message"]
        assert "1 new answers" in message and "1 new events" in message
        reading.write_text('{"id": "page-a"}\n{"id": "page-b"}\n', encoding="utf-8")
    count = subprocess.run(["git", "-C", str(remote), "rev-list", "--count", "main"],
                           check=True, capture_output=True, text=True).stdout.strip()  # fmt: skip
    assert count == "3"  # first, the endpoint's commit, the reading-only shutdown commit
    tracked = subprocess.check_output(
        ["git", "-C", str(remote), "ls-tree", "-r", "--name-only", "main"], text=True
    ).splitlines()
    assert tracked == ["FORMAT_VERSION", "learner/observations.jsonl", "reader/events.jsonl"]
    pushed = subprocess.check_output(
        ["git", "-C", str(remote), "show", "main:reader/events.jsonl"], text=True
    )
    assert pushed == reading.read_text(encoding="utf-8")


# --- the background backup never blocks ---------------------------------------------------


def test_a_backup_runs_off_the_calling_thread_and_requests_return_at_once(tmp_path):
    started, release = threading.Event(), threading.Event()
    threads = []

    def slow_backup(repo, log):
        threads.append(threading.current_thread())
        started.set()
        release.wait(10)
        return "pushed"

    backup = BackgroundBackup(tmp_path, (tmp_path / "log.jsonl",), None, slow_backup)
    backup.request()  # returns although the backup is still blocked
    assert started.wait(10) and backup.status().state == "running"
    assert threads[0] is not threading.current_thread()
    release.set()
    assert backup.wait_until_idle(10)
    assert backup.status().state == "done" and backup.status().message == "pushed"


def test_backups_are_serialised_and_a_request_during_one_runs_it_again(tmp_path):
    running, overlaps, calls = [], [], []
    started, release = threading.Event(), threading.Event()

    def backup_function(repo, log):
        running.append(1)
        overlaps.append(len(running) > 1)
        calls.append(1)
        started.set()
        release.wait(10)
        running.pop()
        return "ok"

    backup = BackgroundBackup(tmp_path, (tmp_path / "log.jsonl",), None, backup_function)
    backup.request()
    assert started.wait(10)
    backup.request()  # answers arrived meanwhile
    backup.request()
    release.set()
    assert backup.wait_until_idle(10)
    assert len(calls) == 2 and not any(overlaps)


def test_a_failed_backup_is_reported_not_raised(tmp_path):
    def broken(repo, log):
        raise BackupError("git push failed: no network")

    backup = BackgroundBackup(tmp_path, (tmp_path / "log.jsonl",), None, broken)
    backup.request()
    backup.wait_until_idle(10)
    status = backup.status()
    assert status.state == "failed" and "no network" in status.message


def test_periodic_backup_runs_when_only_the_reading_log_changes(tmp_path):
    log = tmp_path / "log.jsonl"
    reading = tmp_path / "events.jsonl"
    log.write_text("{}\n", encoding="utf-8")
    calls = []
    ticked = threading.Event()

    def backup_function(repo, path):
        calls.append(1)
        ticked.set()
        return "ok"

    backup = BackgroundBackup(tmp_path, (log, reading), 0.05, backup_function)
    backup.start_periodic()
    assert ticked.wait(10)
    backup.wait_until_idle(10)
    count = len(calls)
    threading.Event().wait(0.3)  # several ticks without new answers: nothing more to back up
    assert len(calls) == count
    reading.write_text("{}\n", encoding="utf-8")
    deadline = threading.Event()
    for _ in range(100):
        if len(calls) > count:
            break
        deadline.wait(0.05)
    backup.stop(final_backup=False)
    assert len(calls) == count + 1


def test_stop_makes_a_final_backup_of_unsaved_answers(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text("{}\n", encoding="utf-8")
    calls = []
    backup = BackgroundBackup(tmp_path, (log,), None, lambda repo, path: calls.append(1) or "ok")
    backup.stop(final_backup=True)
    assert calls == [1]
    backup.stop(final_backup=True)  # nothing new since: no second backup
    assert calls == [1]


def test_pages_name_their_scripts_by_the_app_version(client):
    """A page carries the app's version and asks for every script and style at an address
    that holds it, and the import map sends the scripts' imports of each other there too."""
    import json
    import re

    from leveler.app.assets import asset_version

    version = asset_version()
    assert client.get("/app-version").json() == {"version": version}
    assert client.get("/app-version").headers["cache-control"] == "no-store"
    for address in ("/", "/reader", "/quiz", "/study", "/results"):
        page = client.get(address).text
        assert f'<meta name="app-version" content="{version}">' in page
        addresses = re.findall(r'(?:src|href)="(/static/[^"]+\.(?:js|css)[^"]*)"', page)
        assert addresses and all(found.endswith(f"?v={version}") for found in addresses)
        assert page.index('type="importmap"') < page.index('type="module"')
    imports = json.loads(re.search(r'<script type="importmap">(.*?)</script>', page).group(1))
    assert imports["imports"]["/static/study_block.js"] == f"/static/study_block.js?v={version}"
    assert client.get(f"/static/study_block.js?v={version}").status_code == 200


def test_pages_show_the_commit_the_server_started_from(client, monkeypatch):
    from leveler.app import code_version

    started = code_version.STARTED_FROM
    assert started == code_version.checkout_commit() and started.short_hash and started.committed
    line = f"Version {started.short_hash} · {started.committed}"
    assert line + "</p>" in client.get("/").text
    assert line + "</p>" in client.get("/reader").text
    # the checkout moved on while the server kept running: the line says a restart is pending
    monkeypatch.setattr(code_version, "checkout_commit", lambda: code_version.Commit("0a1b2c3", ""))
    moved = f"{line} (restart pending: the files are at 0a1b2c3)</p>"
    assert moved in client.get("/").text and moved in client.get("/reader").text


def test_app_version_changes_with_the_commit_the_server_started_from(monkeypatch):
    from leveler.app import assets, code_version

    before = assets.asset_version()
    monkeypatch.setattr(assets, "STARTED_FROM", code_version.Commit("0a1b2c3", ""))
    assert assets.asset_version() != before


def test_app_version_follows_the_files(tmp_path, monkeypatch):
    from leveler.app import assets

    static, templates = tmp_path / "static", tmp_path / "templates"
    static.mkdir()
    templates.mkdir()
    (static / "reader.js").write_text("one")
    (templates / "base.html").write_text("page")
    monkeypatch.setattr(assets, "STATIC_DIR", static)
    monkeypatch.setattr(assets, "TEMPLATE_DIR", templates)
    before = assets.asset_version()
    assert assets.asset_version() == before
    (static / "reader.js").write_text("two, longer")
    assert assets.asset_version() != before
    changed = assets.asset_version()
    (templates / "base.html").write_text("another page")
    assert assets.asset_version() != changed


def test_the_server_checks_at_start_then_probes_until_shutdown(settings, monkeypatch):
    calls = []
    preparer = main_module.Preparer

    created = []

    def probe_due(self, last_shown):
        if self is created[0].state.preparer:  # not a preparer of another test still running
            calls.append("probe")
            time.sleep(0.05)  # a probe under way when the server stops is waited for

    monkeypatch.setattr(preparer, "started", lambda self, last_shown: calls.append("started"))
    monkeypatch.setattr(preparer, "probe_due", probe_due)
    created.append(create_app(replace(settings, prepare_books=True), probe_look_seconds=0.01))
    with TestClient(created[0]) as client:
        deadline = time.time() + 10
        while len(calls) < 3 and time.time() < deadline:
            time.sleep(0.01)
        thread = client.app.state.preparer._thread
    assert calls[0] == "started" and set(calls[1:]) == {"probe"}  # one check, then probes only
    assert not thread.is_alive()  # stopped and joined at shutdown
    count = len(calls)
    time.sleep(0.1)
    assert len(calls) == count


def test_a_server_that_does_not_prepare_has_no_preparation_and_shows_nothing(settings, monkeypatch):
    from leveler.preparation import settings as settings_module

    base = settings_module.PreparationSettings()
    clashing = replace(base, ceilings_usd={**base.ceilings_usd, "retelling": 1.0})
    monkeypatch.setattr(settings_module, "PreparationSettings", lambda: clashing)
    with TestClient(create_app(settings)) as client:  # without --prepare
        preparer = client.app.state.preparer
        assert preparer._thread is None and preparer.trouble() == []
        assert "preparation" not in client.get("/").text.lower()
