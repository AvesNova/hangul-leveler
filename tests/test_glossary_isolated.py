"""Isolated glossary runs (docs/glossary.md section 13.4): every step from a sequential base
run's state, concurrent calls, resume, scoring, and the OpenRouter batch path against a local
fake server."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from leveler.books.annotation.store import RunStore
from leveler.books.glossary.build import GlossaryBuilder, ResumeRefused
from leveler.books.glossary.compare import compare_runs, load_run
from leveler.rewrite.providers import (
    FakeProvider,
    OpenAICompatibleProvider,
    ProviderError,
    openrouter_extras,
)
from leveler.text.resolver import Resolver
from test_glossary import STRESS, _request, answer, listed, scripted

SHOP = {"term": "은빛고래 상회", "type": "name", "confidence": 0.9,
        "description": "A shop selling dreams."}  # fmt: skip
TASTY = {"word": "존맛이었다", "type": "real_word", "confidence": 0.9, "lemma": "존맛",
         "register": "slang", "gloss": "super tasty"}  # fmt: skip


@pytest.fixture(scope="module")
def resolver(analyser, lexicon):
    return Resolver(analyser, lexicon)


def _build(tmp_path, resolver, fn, providers=None, **changes):
    provider = FakeProvider("scripted", fn=fn)
    builder = GlossaryBuilder(
        _request(tmp_path, activate=False, **changes),
        resolver,
        providers or {"names": provider, "words": provider},
        {"kiwi": "test"},
        sleep=lambda seconds: None,
        log=lambda line: None,
    )
    return builder.build(), provider


def _base(tmp_path, resolver):
    outcomes, _ = _build(tmp_path, resolver, scripted({}))
    return outcomes[-1].run_id


def _parts(store: RunStore, pass_name: str) -> dict[int, dict]:
    return {r["step"]: r["passes"][pass_name] for r in store.records()}


def test_isolated_inputs_are_the_base_state_and_steps_are_independent(tmp_path, resolver):
    base_id = _base(tmp_path, resolver)
    # step 1 adds a name the base run never added: step 2's input must not change
    adds_shop = scripted({1: lambda m: answer(m[0]["content"], added=[SHOP])})
    outcomes, _ = _build(tmp_path, resolver, adds_shop, isolated_from=base_id)
    glossary_dir = tmp_path / "glossary"
    base, isolated = RunStore(glossary_dir / base_id), RunStore(glossary_dir / outcomes[0].run_id)
    run = isolated.run()
    assert run["mode"] == "isolated" and run["base_run"] == base_id
    assert run["base_identity_sha256"].startswith("sha256:")
    base_names, isolated_names = _parts(base, "names"), _parts(isolated, "names")
    assert sorted(isolated_names) == [1, 2, 3]
    for step in (1, 2, 3):  # same base state, same settings: the very same names input
        assert isolated_names[step]["user_message"] == base_names[step]["user_message"]
        assert isolated_names[step]["input_hash"] == base_names[step]["input_hash"]
    assert "은빛고래 상회" not in isolated_names[2]["user_message"].split("Passage:")[0]
    # the words pass sees the names its own names pass found in the same step
    assert "은빛고래 상회" in _parts(isolated, "words")[1]["names_listed"]
    assert "은빛고래 상회" not in _parts(base, "words")[1]["names_listed"]
    assert "isolated on base run" in isolated.report_path.read_text()


def test_an_isolated_run_cannot_build_on_an_isolated_run(tmp_path, resolver):
    base_id = _base(tmp_path, resolver)
    isolated = _build(tmp_path, resolver, scripted({}), isolated_from=base_id)[0][0].run_id
    with pytest.raises(ResumeRefused, match="itself isolated"):
        _build(tmp_path, resolver, scripted({}), isolated_from=isolated)


def test_steps_limit_and_base_coverage(tmp_path, resolver):
    outcomes, _ = _build(tmp_path, resolver, scripted({}), steps=(1, 2))
    base = RunStore(tmp_path / "glossary" / outcomes[-1].run_id)
    assert [r["step"] for r in base.records()] == [1, 2] and base.run()["step_range"] == [1, 2]
    # step 3 needs the base state after step 2, which the base has; step 4 does not exist
    isolated = _build(tmp_path, resolver, scripted({}), isolated_from=base.run_id)[0][0]
    assert isolated.steps_done == 3


def test_scoring_an_isolated_run_uses_the_base_state_plus_its_own_step(tmp_path, resolver):
    base_id = _base(tmp_path, resolver)
    words = scripted({}, {1: lambda m: listed([TASTY])})
    outcomes, _ = _build(tmp_path, resolver, words, isolated_from=base_id)
    glossary_dir = tmp_path / "glossary"
    runs = [glossary_dir / base_id, glossary_dir / outcomes[0].run_id]
    loaded = load_run(runs[1])
    assert "존맛" in loaded.glossary_at(1).entries
    assert "존맛" not in loaded.glossary_at(2).entries  # step 2 starts from the base state
    table = compare_runs(STRESS / "expected.json", runs, None, resolver)
    tasty = table.split("- 존맛  expected")[1].split("\n- ")[0]
    checks = [line.strip() for line in tasty.split("\n") if "checks:" in line]
    assert checks == ["checks: reader X", "checks: reader ok"]
    assert ", isolated]" in table


def test_resume_calls_only_what_is_missing(tmp_path, resolver):
    base_id = _base(tmp_path, resolver)
    refuse = {"on": True}

    def words_of_step_2(messages):
        if refuse["on"]:
            raise ProviderError("HTTP 401: no auth", retryable=False, status=401)
        return listed()

    fn = scripted({}, {2: words_of_step_2})
    outcomes, provider = _build(tmp_path, resolver, fn, isolated_from=base_id, parallel=1)
    first = outcomes[0]
    assert "request refused at step 2 (words)" in first.stopped
    store = RunStore(tmp_path / "glossary" / first.run_id)
    assert [r["step"] for r in store.records()] == [1]  # step 1 had both passes
    assert {key for key in store.parts()} >= {(1, "names"), (2, "names"), (3, "names")}
    refuse["on"] = False
    again, provider = _build(tmp_path, resolver, fn, resume_run=first.run_id)
    assert again[0].stopped is None and again[0].failed_steps == []
    assert len(provider.calls) == 2  # words of steps 2 and 3 only
    assert sorted(r["step"] for r in store.records()) == [1, 2, 3]


def test_calls_run_concurrently(tmp_path, resolver):
    base_id = _base(tmp_path, resolver)
    lock = threading.Lock()
    state = {"in_flight": 0, "most": 0}
    reply = scripted({})

    def slow(system, messages):
        with lock:
            state["in_flight"] += 1
            state["most"] = max(state["most"], state["in_flight"])
        time.sleep(0.2)
        with lock:
            state["in_flight"] -= 1
        return reply(system, messages)

    outcomes, provider = _build(tmp_path, resolver, slow, isolated_from=base_id, parallel=3)
    assert outcomes[0].steps_done == 3 and len(provider.calls) == 6
    assert state["most"] == 3  # all three steps of a pass at once


# --- the batch path, against a local fake of OpenRouter's batch API ----------------------


class FakeOpenRouter:
    """POST /batches, GET /batches/{id}, GET /batches/{id}/results (two rows a page) and
    POST /chat/completions, answering with a scripted reply function."""

    def __init__(self, reply, failing=()):
        self.reply = reply
        self.failing = set(failing)  # custom ids the batch answers with an error
        self.batches: dict[str, dict] = {}
        self.submitted: list[dict] = []
        self.sync_calls = 0
        self.results_refused = 0  # refuse this many results requests with 401
        self.polls: dict[str, int] = {}

    def completion(self, body: dict) -> dict:
        system, *messages = body["messages"]
        text = self.reply(system["content"], messages)
        usage = {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.0001}
        return {"id": "gen-1", "model": "m", "provider": "Host", "usage": usage,
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}]}  # fmt: skip

    def handle(self, method: str, path: str, body: dict | None) -> tuple[int, dict]:
        if method == "POST" and path == "/chat/completions":
            self.sync_calls += 1
            return 200, self.completion(body)
        if method == "POST" and path == "/batches":
            assert list(body)[-1] == "requests"  # scalar fields first
            batch_id = f"batch-{len(self.batches) + 1}"
            self.submitted.append(body)
            self.batches[batch_id] = body
            self.polls[batch_id] = 0
            return 202, self.batch(batch_id, "validating")
        parts = path.split("?")[0].split("/")
        batch_id = parts[2]
        if len(parts) == 3:
            self.polls[batch_id] += 1
            status = "in_progress" if self.polls[batch_id] < 2 else "completed"
            return 200, self.batch(batch_id, status)
        if self.results_refused:
            self.results_refused -= 1
            return 401, {"error": {"code": 401, "message": "No auth credentials found."}}
        rows = []
        for item in self.batches[batch_id]["requests"]:
            if item["custom_id"] in self.failing:
                error = {"type": "server", "message": "upstream failed", "param": None}
                rows.append({"id": "r", "custom_id": item["custom_id"], "response": None,
                             "error": error})  # fmt: skip
            else:
                body = self.completion(item["body"])
                rows.append({"id": "r", "custom_id": item["custom_id"], "error": None,
                             "response": {"status_code": 200, "request_id": "q",
                                          "body": body}})  # fmt: skip
        rows.reverse()  # results come in no particular order
        cursor = int(path.split("cursor=")[1]) if "cursor=" in path else 0
        page = rows[cursor : cursor + 2]
        more = cursor + 2 < len(rows)
        return 200, {"object": "list", "data": page, "has_more": more,
                     "next_cursor": str(cursor + 2) if more else None}  # fmt: skip

    def batch(self, batch_id: str, status: str) -> dict:
        total = len(self.batches[batch_id]["requests"])
        done = total if status == "completed" else 0
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.0003}
        return {"id": batch_id, "object": "batch", "status": status,
                "request_counts": {"total": total, "completed": done, "failed": 0},
                "usage": usage if status == "completed" else None, "results": None,
                "error": None}  # fmt: skip


@pytest.fixture
def fake_openrouter():
    servers = []

    def start(reply, failing=()):
        fake = FakeOpenRouter(reply, failing)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _answer(self, method):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                status, data = fake.handle(method, self.path, body)
                payload = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                self._answer("GET")

            def do_POST(self):
                self._answer("POST")

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        provider = OpenAICompatibleProvider(
            "vendor/model",
            base_url=f"http://127.0.0.1:{server.server_port}",
            api_key_env="NO_SUCH_KEY_IN_TESTS",
            extra_body=openrouter_extras(["Host"], json_output=True),
            name="openrouter",
        )
        return fake, {"names": provider, "words": provider}

    yield start
    for server in servers:
        server.shutdown()


def test_batch_submit_poll_collect_and_fallback(tmp_path, resolver, fake_openrouter):
    base_id = _base(tmp_path, resolver)
    fake, providers = fake_openrouter(scripted({}), failing=["words-step-2"])
    outcomes, _ = _build(
        tmp_path, resolver, None, providers, isolated_from=base_id, batch=True,
        provider="openrouter",
    )  # fmt: skip
    outcome = outcomes[0]
    assert outcome.stopped is None and outcome.steps_done == 3
    assert len(fake.submitted) == 2  # one batch per pass
    names_batch = fake.submitted[0]
    assert names_batch["endpoint"] == "/v1/chat/completions"
    assert names_batch["model"] == "vendor/model"
    assert names_batch["provider"] == {"only": ["Host"], "allow_fallbacks": False}
    request = names_batch["requests"][0]
    assert request["custom_id"] == "names-step-1" and "model" not in request["body"]
    assert "provider" not in request["body"] and request["body"]["messages"][0]["role"] == "system"
    assert fake.sync_calls == 1  # the request the batch answered with an error
    store = RunStore(tmp_path / "glossary" / outcome.run_id)
    jobs = store.batches()
    assert [job["id"] for job in jobs["names"]] == ["batch-1"]
    assert jobs["words"][0]["status"] == "completed" and jobs["words"][0]["collected"]
    assert (store.directory / "batch-batch-1.jsonl").read_text().count("\n") == 3
    first = _parts_by_step(store, "names")[1]["attempts"][0]
    assert first["batch"] == {"id": "batch-1", "custom_id": "names-step-1"}
    assert first["cost_source"] == "billed" and first["cost_usd"] == 0.0001
    fallback = _parts_by_step(store, "words")[2]["attempts"][0]
    assert "batch" not in fallback and "upstream failed" in fallback["network_errors"][0]
    report = store.report_path.read_text()
    assert "batch names batch-1: completed" in report and "5 by batch" in report


def _parts_by_step(store: RunStore, pass_name: str) -> dict[int, dict]:
    return {r["step"]: r["passes"][pass_name] for r in store.records()}


def test_batch_resume_polls_the_submitted_job(tmp_path, resolver, fake_openrouter):
    base_id = _base(tmp_path, resolver)
    fake, providers = fake_openrouter(scripted({}))
    fake.results_refused = 1  # the run stops after submitting and polling the names batch
    outcomes, _ = _build(
        tmp_path, resolver, None, providers, isolated_from=base_id, batch=True,
        provider="openrouter",
    )  # fmt: skip
    assert "names batch" in outcomes[0].stopped
    store = RunStore(tmp_path / "glossary" / outcomes[0].run_id)
    assert store.batches()["names"][0]["status"] == "completed" and not store.records()
    again, _ = _build(
        tmp_path, resolver, None, providers, resume_run=outcomes[0].run_id, batch=True,
        provider="openrouter",
    )  # fmt: skip
    assert again[0].steps_done == 3
    assert len(fake.submitted) == 2  # names once (polled again, not resubmitted), words once
    assert fake.sync_calls == 0


def test_steps_and_isolated_runs_through_the_cli(tmp_path, lexicon_path):
    from leveler.cli import main

    book = tmp_path / "story.md"
    book.write_text((STRESS / "story.md").read_text(encoding="utf-8"), encoding="utf-8")
    glossary_dir = tmp_path / "runs"
    common = [str(book), "--lexicon", str(lexicon_path), "--data-dir", str(tmp_path),
              "--glossary-dir", str(glossary_dir), "--provider", "fake"]  # fmt: skip
    main(["books", "glossary", *common, "--steps", "1-2"])
    (base_id,) = [path.name for path in glossary_dir.iterdir()]
    main(["books", "glossary", *common, "--isolated-from", base_id, "--parallel", "2"])
    isolated = [path for path in glossary_dir.iterdir() if path.name != base_id]
    run = RunStore(isolated[0]).run()
    assert run["mode"] == "isolated" and run["parallel"] == 2 and run["batch"] is False
    assert len(RunStore(isolated[0]).records()) == 3
    with pytest.raises(SystemExit, match="--provider openrouter"):
        main(["books", "glossary", *common, "--isolated-from", base_id, "--batch"])
    with pytest.raises(SystemExit, match="not a step range|2"):
        main(["books", "glossary", *common, "--steps", "3-1"])
