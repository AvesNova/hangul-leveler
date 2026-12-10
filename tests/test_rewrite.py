"""Rewrite pipeline v0: chunking, plans, checks, prompts, the loop (fake provider), CLI."""

import json

import pytest

from conftest import DATA, cutoff_model, first_appearance
from leveler.cli import main
from leveler.learner.model import level_size
from leveler.rewrite.check import Criteria, check, hangul_share, ranking_score
from leveler.rewrite.chunking import chunk_text, is_dialogue, paragraph_separator, paragraphs
from leveler.rewrite.pipeline import Pipeline, Settings
from leveler.rewrite.plan import AVOID, TEACH, TextScorer, build_plans, select_teach
from leveler.rewrite.prompts import (
    FEEDBACK,
    LEVEL_ONLY,
    PLAN,
    clean_output,
    feedback_message,
    system_prompt,
    user_message,
)
from leveler.rewrite.providers import FakeProvider, source_of
from leveler.rewrite.report import attempt_cost, summarise
from leveler.rewrite.runlog import RunLog

SAMPLE = DATA / "sample_passage.txt"
SAMPLE_TEXT = SAMPLE.read_text(encoding="utf-8")


def _para(n: int, word: str = "말") -> str:
    return " ".join([word] * n) + "."


# --- chunking ----------------------------------------------------------------


def test_paragraphs_blank_lines_and_line_mode():
    assert paragraphs("가 나.\n다 라.\n\n마 바.") == ["가 나.\n다 라.", "마 바."]
    assert paragraph_separator("가.\n나.") == "\n"
    assert paragraphs("가.\n\n\n나.\n") == ["가.", "나."]
    assert paragraphs("가.\n나.\n") == ["가.", "나."]


def test_chunks_respect_paragraphs_and_target():
    text = "\n\n".join(_para(60) for _ in range(7))
    chunks = chunk_text(text, target=100, hard_cap=200)
    # each chunk is whole paragraphs; nothing lost or reordered
    assert "\n\n".join(c.text for c in chunks) == text
    assert all(c.eojeol % 60 == 0 for c in chunks)
    assert all(c.eojeol <= 200 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_dialogue_stays_with_its_paragraph():
    narration = _para(90)
    text = "\n\n".join([narration, '"그래?"', "“응, 맞아.”", narration])
    chunks = chunk_text(text, target=90, hard_cap=300)
    assert is_dialogue("“응") and not is_dialogue("그는")
    assert chunks[0].text == "\n\n".join([narration, '"그래?"', "“응, 맞아.”"])
    assert chunks[1].text == narration


def test_only_oversized_paragraph_is_split_at_sentences():
    long_para = " ".join(_para(30) for _ in range(5))  # 150 eojeol, 5 sentences
    chunks = chunk_text(_para(10) + "\n\n" + long_para, target=50, hard_cap=100)
    assert all(c.eojeol <= 100 for c in chunks)
    assert sum(c.eojeol for c in chunks) == 160
    assert all(c.text.rstrip().endswith(".") for c in chunks)


def test_chunk_ids_are_stable_and_content_addressed():
    a = chunk_text(SAMPLE_TEXT, target=80)
    b = chunk_text(SAMPLE_TEXT, target=80)
    assert [c.id for c in a] == [c.id for c in b]
    assert a[0].id.startswith("c0000-")
    changed = chunk_text(SAMPLE_TEXT.replace("고양이", "강아지"), target=80)
    assert changed[0].id == a[0].id and changed[1].id != a[1].id


def test_chunk_text_rejects_bad_sizes():
    with pytest.raises(ValueError):
        chunk_text("가.", target=100, hard_cap=50)


# --- plan / check ----------------------------------------------------------------


@pytest.fixture(scope="module")
def scorer(analyser, lexicon):
    # names now have to be listed (the scorer no longer trusts Kiwi's NNP guesses)
    return TextScorer(
        analyser,
        lexicon,
        first_appearance(cutoff_model(lexicon, 3000).word_recall),
        frozenset({"민지"}),
    )


@pytest.fixture(scope="module")
def sample(scorer):
    chunks = chunk_text(SAMPLE_TEXT, target=80)
    return chunks, build_plans(chunks, scorer)


def test_level_size(lexicon):
    """The rank where P(known) drops below one half, to within the width of a ln-rank bin."""
    assert 3000 <= level_size(cutoff_model(lexicon, 4000)) <= 5500


def test_plans_list_unknown_words_and_names(sample):
    chunks, plans = sample
    assert len(plans.chunks) == len(chunks) and plans.teach == []
    p = plans.chunks[0]
    assert p.words and all(w.action == AVOID for w in p.words)
    assert all(w.count >= 1 for w in p.words)
    assert "민지" in p.must_keep
    assert 0 < p.baseline_coverage < 1 and p.baseline_coverage == p.raw_coverage


def test_teach_words_are_most_frequent_and_not_counted(scorer):
    from collections import Counter

    counts = Counter({"가": 5, "나": 3, "다": 3, "라": 1})
    assert select_teach(counts, 1000, 2, set()) == ["가", "나"]
    assert select_teach(counts, 1000, 2, {"가"}) == ["나", "다"]
    assert select_teach(counts, 400, 2, set()) == []  # budget floor(0.8) = 0

    chunks = chunk_text(SAMPLE_TEXT, target=80)
    plans = build_plans(chunks, scorer, teach_per_1000=10)
    assert len(plans.teach) == int(10 * plans.content_tokens / 1000)
    base = build_plans(chunks, scorer)
    for p, b in zip(plans.chunks, base.chunks, strict=True):
        if p.lemmas(TEACH):
            assert p.baseline_coverage > b.baseline_coverage
            assert p.raw_coverage == b.raw_coverage


def test_keep_terms_are_kept_and_not_counted(scorer):
    text = "민지는 마나석을 들고 웃었다."
    chunks = chunk_text(text)
    plans = build_plans(chunks, scorer, keep_terms=["마나석"])
    p = plans.chunks[0]
    assert "마나석" in p.must_keep and "민지" in p.must_keep
    assert "마나석" not in p.lemmas(AVOID)


def test_check_echo_matches_baseline(sample, scorer):
    chunks, plans = sample
    c, p = chunks[0], plans.chunks[0]
    crit = Criteria(target_coverage=0.5)
    v = check(c.text, p, scorer, plans.allowed, crit)
    assert v.accepted and v.length_ratio == 1.0 and v.missing == []
    assert v.coverage == pytest.approx(p.baseline_coverage)
    assert {u["lemma"] for u in v.unknown} == set(p.lemmas(AVOID))
    assert v.report["content_tokens"] == p.content_tokens


def test_check_failures(sample, scorer):
    chunks, plans = sample
    p = plans.chunks[0]
    crit = Criteria(target_coverage=0.5)
    short = check("민지는 집에 갔다.", p, scorer, plans.allowed, crit)
    assert short.failed == ["length"]
    nameless = check(chunks[0].text.replace("민지", "그녀"), p, scorer, plans.allowed, crit)
    assert "names" in nameless.failed and nameless.missing == ["민지"]
    english = check(" ".join(["Minji walked home."] * 20), p, scorer, plans.allowed, crit)
    assert "korean" in english.failed
    empty = check("", p, scorer, plans.allowed, crit)
    assert not empty.accepted and "coverage" in empty.failed
    strict = check(chunks[0].text, p, scorer, plans.allowed, Criteria(target_coverage=0.99))
    assert strict.failed == ["coverage"]


def test_ranking_score():
    c = Criteria()
    assert ranking_score(True, 0.95, 1.0, 0, True, c) > ranking_score(False, 1.0, 1.0, 0, True, c)
    assert ranking_score(True, 0.97, 1.1, 0, True, c) > ranking_score(True, 0.96, 1.0, 0, True, c)
    assert ranking_score(False, 0.9, 2.0, 0, True, c) < ranking_score(False, 0.9, 1.4, 0, True, c)
    assert hangul_share("민지 walked") == pytest.approx(2 / 8)
    assert hangul_share("...") == 0.0


# --- prompts -----------------------------------------------------------------------


def test_prompts_per_condition(sample):
    chunks, plans = sample
    c, p = chunks[0], plans.chunks[0]
    sys_ = system_prompt(3000)
    assert "3,000 most common Korean words" in sys_ and "{" not in sys_
    plain = user_message(LEVEL_ONLY, c.text, p)
    planned = user_message(PLAN, c.text, p)
    assert f"<source>\n{c.text}\n</source>" in plain
    assert "avoid" not in plain and "민지" not in plain.split("<source>")[0]
    assert "Words to avoid" in planned
    for w in p.lemmas(AVOID):
        assert f"- {w}\n" in planned
    assert "- 민지" in planned
    assert source_of([{"role": "user", "content": planned}]) == c.text


def test_feedback_message(sample, scorer):
    chunks, plans = sample
    p = plans.chunks[0]
    crit = Criteria()
    v = check(chunks[0].text + " " + chunks[0].text, p, scorer, plans.allowed, crit)
    msg = feedback_message(v, p, crit)
    assert "target is at least 95%" in msg and "Length:" in msg and "shorter" in msg
    assert p.lemmas(AVOID)[0] in msg


def test_clean_output():
    assert clean_output("<think>hmm</think>\n\n본문이다.") == "본문이다."
    assert clean_output("```\n본문이다.\n```") == "본문이다."
    assert clean_output("<rewrite>본문이다.</rewrite>") == "본문이다."


# --- pipeline with the fake provider -----------------------------------------------


def _pipeline(tmp_path, scorer, provider, condition, **kw):
    chunks = chunk_text(SAMPLE_TEXT, target=80)
    plans = build_plans(chunks, scorer)
    settings = Settings(condition=condition, level_n=3000, **kw)
    log = RunLog(tmp_path / "run")
    log.start({"condition": condition})
    return chunks, Pipeline(provider, scorer, plans, settings, log, progress=lambda m: None), log


def test_feedback_stops_at_first_accepted_attempt(tmp_path, scorer):
    fake = FakeProvider(script=["민지는 갔다.", "{source}", "never used"])
    chunks, pipe, log = _pipeline(
        tmp_path, scorer, fake, FEEDBACK, criteria=Criteria(target_coverage=0.5)
    )
    rec = pipe.run_chunk(chunks[0], pipe.plans.chunks[0])
    assert rec["accepted"] and rec["attempts"] == 2 and rec["chosen_attempt"] == 1
    attempts = log.attempts()
    assert [a["round"] for a in attempts] == [0, 1]
    assert "Length:" in attempts[1]["feedback"]
    # the revision request carries the conversation so far
    _, messages = fake.calls[1]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == "민지는 갔다."


def test_feedback_gives_up_after_k_rounds_and_keeps_best(tmp_path, scorer):
    fake = FakeProvider(script=["{source}", "민지는 갔다."])
    chunks, pipe, log = _pipeline(tmp_path, scorer, fake, FEEDBACK, rounds=2)
    rec = pipe.run_chunk(chunks[0], pipe.plans.chunks[0])
    assert rec["attempts"] == 3 and not rec["accepted"]
    assert rec["chosen_attempt"] == 0  # the echo beats the truncated replies
    assert rec["output"] == chunks[0].text


def test_best_of_n_picks_best_sample(tmp_path, scorer):
    fake = FakeProvider(script=["민지.", "{source}", "민지는 갔다."])
    chunks, pipe, log = _pipeline(
        tmp_path, scorer, fake, "best-of-n", samples=3, criteria=Criteria(target_coverage=0.5)
    )
    rec = pipe.run_chunk(chunks[0], pipe.plans.chunks[0])
    assert rec["attempts"] == 3 and rec["chosen_attempt"] == 1 and rec["accepted"]
    assert len({a["prompt_hash"] for a in log.attempts()}) == 1


def test_failed_calls_leave_chunk_for_resume(tmp_path, scorer):
    def boom(system, messages):
        raise ConnectionError("offline")

    chunks, pipe, log = _pipeline(tmp_path, scorer, FakeProvider(fn=boom), PLAN)
    result = pipe.run(chunks, "\n\n")
    assert result["done"] == 0 and log.chunks() == {}
    assert all("offline" in a["error"] for a in log.attempts())
    assert (log.dir / "output.txt").read_text(encoding="utf-8").strip() == SAMPLE_TEXT.strip()

    pipe.provider = FakeProvider()
    assert pipe.run(chunks, "\n\n", limit=1)["done"] == 1
    assert pipe.run(chunks, "\n\n")["done"] == len(chunks)
    assert len(log.attempts()) == 2 * len(chunks)  # failed + successful, nothing redone
    out = (log.dir / "output.txt").read_text(encoding="utf-8")
    assert out.strip() == "\n\n".join(c.text for c in chunks)


def test_runlog_refuses_incompatible_resume(tmp_path):
    log = RunLog(tmp_path / "r")
    log.start({"condition": "plan", "model": "a"})
    log.start({"condition": "plan", "model": "a", "label": "other"})  # compatible
    with pytest.raises(SystemExit, match="model"):
        log.start({"condition": "plan", "model": "b"})


def test_attempt_cost():
    rec = {
        "provider": "anthropic",
        "model": "claude-sonnet-5-5",
        "usage": {"input_tokens": 1_000_000, "output_tokens": 100_000},
    }
    assert attempt_cost(rec) == pytest.approx(2.0 + 1.0)
    assert attempt_cost({**rec, "model": "claude-unknown"}) is None
    assert attempt_cost({**rec, "provider": "openai-compatible"}) == 0.0


# --- CLI -----------------------------------------------------------------------------


def test_cli_plan_run_report(tmp_path, capsys, lexicon_path, joint_learner_args):
    common = ["--lexicon", str(lexicon_path), "--chunk-size", "80", *joint_learner_args]
    main(["rewrite", "plan", str(SAMPLE), *common, "--json"])
    plan = json.loads(capsys.readouterr().out)
    assert 2000 <= plan["level_n"] <= 5000 and len(plan["chunks"]) == 4
    assert "\n\n".join(c["text"] for c in plan["chunks"]) == SAMPLE_TEXT.strip()

    main(["rewrite", "plan", str(SAMPLE), *common, "--prompt", "plan"])
    assert "<source>" in capsys.readouterr().out

    runs = []
    for cond in ("plan", "feedback"):
        d = tmp_path / cond
        argv = ["rewrite", "run", str(SAMPLE), *common, "--provider", "fake"]
        main(argv + ["--condition", cond, "--rounds", "1", "--run-dir", str(d)])
        runs.append(d)
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        assert cfg["condition"] == cond and cfg["n_chunks"] == 4
        assert cfg["system_prompt"] == system_prompt(plan["level_n"])
        assert (d / "output.txt").read_text(encoding="utf-8").strip() == SAMPLE_TEXT.strip()
    capsys.readouterr()

    s = summarise(runs[1])
    assert s["chunks_done"] == 4 and s["attempts_per_chunk"] == 2  # echo never passes 95%
    assert s["coverage_mean"] == pytest.approx(s["baseline_coverage_mean"])

    main(["rewrite", "report", *map(str, runs), "--json"])
    rows = json.loads(capsys.readouterr().out)
    assert [r["condition"] for r in rows] == ["plan", "feedback"]
    main(["rewrite", "report", *map(str, runs)])
    out = capsys.readouterr().out
    assert "attempts / chunk" in out and "feedback" in out


# --- providers without a network -------------------------------------------------


def _sse(events: list[tuple[str, dict]]) -> bytes:
    return "".join(
        f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n" for name, data in events
    ).encode("utf-8")


def test_anthropic_provider_request_and_usage():
    anthropic = pytest.importorskip("anthropic")
    import httpx2

    from leveler.rewrite.providers import AnthropicProvider

    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["path"] = request.url.path
        msg = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 12,
                "output_tokens": 1,
                "cache_read_input_tokens": 900,
                "cache_creation_input_tokens": 0,
            },
        }
        body = _sse(
            [
                ("message_start", {"type": "message_start", "message": msg}),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "민지는 집에 갔다."},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                        "usage": {"output_tokens": 7},
                    },
                ),
                ("message_stop", {"type": "message_stop"}),
            ]
        )
        return httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})

    client = anthropic.Anthropic(
        api_key="test-key",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    p = AnthropicProvider("claude-haiku-5-5", effort="low", client=client)
    comp = p.complete("SYSTEM", [{"role": "user", "content": "<source>\n가\n</source>"}])
    assert comp.text == "민지는 집에 갔다." and comp.stop_reason == "end_turn"
    assert comp.usage == {
        "input_tokens": 12,
        "output_tokens": 7,
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": 0,
    }
    body = seen["body"]
    assert seen["path"] == "/v1/messages" and body["stream"] is True
    assert body["model"] == "claude-haiku-5-5" and body["max_tokens"] == 16000
    assert body["system"] == [
        {"type": "text", "text": "SYSTEM", "cache_control": {"type": "ephemeral"}}
    ]
    assert body["output_config"] == {"effort": "low"}
    assert "temperature" not in body and "thinking" not in body


def test_openai_compatible_provider_roundtrip():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from leveler.rewrite.providers import OpenAICompatibleProvider

    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = {
                "id": "x",
                "model": "qwen-local",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "<think>…</think>안녕."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 5},
            }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        p = OpenAICompatibleProvider("qwen-local", base_url=url, temperature=0.7)
        comp = p.complete("SYS", [{"role": "user", "content": "hi"}])
    finally:
        server.shutdown()
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "SYS"}
    assert seen["body"]["temperature"] == 0.7
    assert comp.usage == {"input_tokens": 30, "output_tokens": 5}
    assert clean_output(comp.text) == "안녕."
