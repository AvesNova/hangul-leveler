"""The vocabulary test: fitting, selection, pseudowords, storage, scorer model, server."""

import json
import math
import random
import threading
import urllib.request

import pytest

from conftest import ROOT
from leveler.cli import main
from leveler.learner.vocabtest import bank, model, pseudo, session, simulate, storage
from leveler.learner.vocabtest.bank import Bank, Item
from leveler.learner.vocabtest.server import App, make_server
from leveler.text.lexicon import glosses
from leveler.text.lexicon.table import Entry
from leveler.text.scorer import CurveModel

# --- model -----------------------------------------------------------------------


def _sample(theta, a, n, seed, floor=0.0):
    rng = random.Random(seed)
    obs = []
    for _ in range(n):
        r = math.exp(rng.uniform(math.log(50), math.log(30000)))
        p = floor + (1 - floor) * model.sigmoid(a * (theta - math.log(r)))
        obs.append((r, rng.random() < p))
    return obs


def test_fit_recovers_parameters():
    theta, a = math.log(3000), 1.5
    f = model.fit(_sample(theta, a, 3000, seed=1))
    assert f.theta == pytest.approx(theta, abs=0.1)
    assert f.a == pytest.approx(a, rel=0.1)
    sd = math.sqrt(f.cov[0][0])
    assert 0.01 < sd < 0.1  # the posterior narrows with lots of data


def test_fit_without_data_is_the_prior():
    f = model.fit([])
    assert f.theta == pytest.approx(model.PRIOR_THETA[0])
    assert f.a == pytest.approx(math.exp(model.PRIOR_LOG_A[0]))


def test_floor_fit_undoes_overclaiming():
    theta, a = math.log(3000), 1.5
    obs = _sample(theta, a, 4000, seed=2, floor=0.15)
    plain, adjusted = model.fit(obs), model.fit(obs, floor=0.15)
    assert adjusted.theta == pytest.approx(theta, abs=0.15)
    assert adjusted.a == pytest.approx(a, rel=0.15)
    assert plain.rank50 > adjusted.rank50  # overclaiming inflates the raw estimate


def test_known_count_matches_exact_sum():
    theta, a = math.log(2500), 1.3
    exact = sum(model.sigmoid(a * (theta - math.log(r))) for r in range(1, model.TOP_N + 1))
    assert model.known_count(theta, a) == pytest.approx(exact, rel=0.002)


def test_summary_interval_contains_estimate():
    f = model.fit(_sample(math.log(3000), 1.5, 120, seed=3))
    s = model.summary(f)
    assert s["known_90"][0] < s["known"] < s["known_90"][1]
    assert s["rank50_90"][0] < s["rank50"] < s["rank50_90"][1]


# --- selection and sessions --------------------------------------------------------


def _letters(n):
    """1 -> "b", 27 -> "bb": a distinct English-looking token per number."""
    out = ""
    while True:
        n, r = divmod(n, 26)
        out = chr(97 + r) + out
        if not n:
            return out


def _bank(n=3000, glossed=False):
    items = [
        Item(f"w{r}", "NOUN", r, f"the {_letters(r)}" if glossed and r % 2 else None)
        for r in range(1, n + 1)
    ]
    pseudos = [
        {"word": f"p{i}", "pos": "NOUN", "base": "", "base_rank": 10 * i} for i in range(300)
    ]
    return Bank(items, pseudos)


def _run(s, answer=lambda p: storage.KNOW):
    shown = []
    while not s.done:
        p = s.pending
        if p["kind"] == "meaning":
            s.meaning(p["index"], -1, 500)
            continue
        shown.append(p["word"])
        s.answer(p["index"], answer(p), 700)
    return shown


def test_session_never_repeats_and_respects_history(tmp_path):
    b = _bank()
    history = storage.Results()
    history.add(
        [{"type": "word", "word": f"w{r}", "rank": r, "answer": "know"} for r in range(1, 400)]
    )
    s = session.Session.new(b, tmp_path, 60, history, seed=5)
    shown = _run(s, lambda p: storage.KNOW if (p["item"] and p["item"].rank < 1500) else "dont")
    assert len(shown) == len(set(shown)) == 60
    assert not set(shown) & {f"w{r}" for r in range(1, 400)}
    n_pseudo = sum(w.startswith("p") for w in shown)
    assert n_pseudo == round(session.PSEUDO_SHARE * 60)
    assert not any(w.startswith("p") for w in shown[:3])


def test_sweep_spans_the_range():
    s = session.Session.new(_bank(30000), None, 12, storage.Results(), seed=1)
    ranks = []
    while not s.done:
        p = s.pending
        if p["item"]:
            ranks.append(p["item"].rank)
        s.answer(p["index"], "dont", 0)
    assert min(ranks) < 150 and max(ranks) > 10000


def test_stale_answers_are_ignored(tmp_path):
    s = session.Session.new(_bank(), tmp_path, 10, storage.Results(), seed=2)
    s.answer(0, "know", 100)
    s.answer(0, "know", 100)  # double tap
    assert s.answered == 1
    with pytest.raises(ValueError):
        s.answer(1, "maybe", 100)


def test_meaning_check(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "MEANING_SHARE", 1.0)
    monkeypatch.setattr(session, "PSEUDO_SHARE", 0.0)
    s = session.Session.new(_bank(glossed=True), tmp_path, 30, storage.Results(), seed=3)
    while s.pending["kind"] != "meaning":
        s.answer(s.pending["index"], "know", 100)
    p = s.pending
    item = p["item"]
    assert item.gloss in p["options"] and len(set(p["options"])) == 4
    assert s.view()["pending"]["options"] == p["options"]
    s.meaning(p["index"], p["options"].index(item.gloss), 900)
    check = [e for e in s.events if e["type"] == "meaning"][-1]
    assert check["correct"] and s.events[-1]["type"] == "show"  # then the next item


def test_storage_round_trip_and_resume(tmp_path):
    b = _bank(glossed=True)
    s = session.Session.new(b, tmp_path, 20, storage.Results(), seed=4)
    for _ in range(8):
        p = s.pending
        if p["kind"] == "meaning":
            s.meaning(p["index"], -1, 100)  # "I don't actually know"
        else:
            s.answer(p["index"], "know", 100)
    events = storage.read(s.path)
    assert events == s.events
    assert all("fit" in e for e in events if e["type"] == "word")

    resumed = session.Session.resume(b, s.path, storage.Results())
    assert resumed.answered == s.answered and not resumed.done
    answered = {e["word"] for e in events if e["type"] in ("word", "pseudo")}
    assert resumed.pending["word"] not in answered

    resumed.stop()
    results = storage.load_all(tmp_path)
    assert results.sessions == 1 and len(results.words) + len(results.pseudos) == s.answered
    observed = results.observed()
    for e in results.words:
        failed = any(m["word"] == e["word"] for m in results.meanings)
        assert observed[e["word"]] == (e["answer"] == "know" and not failed)


# --- pseudowords and the bank --------------------------------------------------------


def test_jamo_round_trip():
    assert pseudo.decompose("한") == (18, 0, 4)
    assert pseudo.compose(*pseudo.decompose("힣")) == "힣"
    assert pseudo.decompose("a") is None


def test_mutate_keeps_shape():
    common = pseudo.common_syllables(["공부하다", "사랑하다", "학교", "부사", "공사"] * 20)
    rng = random.Random(0)
    for _ in range(200):
        out = pseudo.mutate("공부하다", "PRED", common, rng)
        if out:
            assert out.endswith("하다") and len(out) == 4 and out != "공부하다"
            changed = sum(x != y for x, y in zip(out, "공부하다", strict=True))
            assert changed == 1


def test_pseudoword_filter(analyser):
    kiwi = analyser.kiwi
    assert not pseudo.is_pseudoword("학교", "NOUN", {"학교"}, kiwi)  # in a list
    assert not pseudo.is_pseudoword("핵교", "NOUN", set(), kiwi)  # Kiwi's dictionary has it
    assert not pseudo.is_pseudoword("사렁하다", "PRED", {"사렁"}, kiwi)  # stem is a list word
    assert pseudo.is_pseudoword("갈벙", "NOUN", set(), kiwi)
    assert pseudo.is_pseudoword("깨꼿하다", "PRED", set(), kiwi)


def test_pseudowords_next_to_another_common_word_are_rejected():
    assert "원래" in set(pseudo.one_jamo_away("워래"))
    assert pseudo.near_common_word("워래", "오래", {"오래", "원래"})
    assert not pseudo.near_common_word("워래", "오래", {"오래"})  # only its own base
    assert not pseudo.near_common_word("갈벙", "갈비", {"오래", "원래"})


def test_testable_pos(analyser):
    pos = {w: bank.testable_pos(w, analyser) for w in
           ["공부하다", "학교", "빨리", "먹다", "서울", "사람들", "것", "깨끗"]}  # fmt: skip
    assert pos == {
        "공부하다": "PRED",
        "학교": "NOUN",
        "빨리": "ADV",
        "먹다": "PRED",
        "서울": None,  # proper noun
        "사람들": None,  # noun + suffix
        "것": None,  # bound noun
        "깨끗": None,  # bare root
    }


def test_build_bank_from_committed_data(analyser, lexicon_path):
    paths = [ROOT / "data" / f for f in bank.LIST_FILES if f.startswith("sources/")]
    master = glosses.load_master(ROOT / "data/sources/master_words.csv")
    b = bank.build(lexicon_path, paths, master, analyser, n_pseudo=60)
    words = {i.word for i in b.items}
    assert {"공부하다", "학교", "먹다"} <= words
    assert not words & {"서울", "것"}
    assert [i.rank for i in b.items] == sorted(i.rank for i in b.items)
    assert next(i for i in b.items if i.word == "학교").gloss  # from master_words.csv
    assert len(b.pseudos) >= 40
    listed = bank.list_words(paths)
    assert not {p["word"] for p in b.pseudos} & (listed | words)


# --- scorer integration -----------------------------------------------------------------


def _entry(lemma, rank):
    return Entry(lemma, "NOUN", rank, "test", {"test": rank}, {})


def test_curve_model():
    m = CurveModel(math.log(1000), 2.0, {"고양이": False, "사료": True})
    assert m(_entry("밥", 1000)) == pytest.approx(0.5)
    assert m(_entry("밥", 100)) > 0.99 and m(_entry("밥", 10000)) < 0.01
    assert m(_entry("고양이", 50)) == 0.0  # tested: overrides the curve
    assert m(_entry("사료", 20000)) == 1.0
    assert m(_entry("x", None)) == 0.0 and m(None) == 0.0


def _write_session(directory):
    rng = random.Random(0)
    events = [{"type": "start", "ts": "0", "session": "s"}]
    for i, r in enumerate(sorted(math.exp(rng.uniform(4, 10)) for _ in range(80))):
        rank = round(r)
        ans = (
            "know"
            if rng.random() < model.sigmoid(1.5 * (math.log(2000) - math.log(rank)))
            else "dont"
        )
        events.append(
            {"type": "word", "ts": f"{i:04}", "word": f"w{i}", "rank": rank, "answer": ans}
        )
    events.append({"type": "word", "ts": "9998", "word": "고양이", "rank": 50, "answer": "dont"})
    events.append({"type": "pseudo", "ts": "9999", "word": "갈벙", "answer": "dont"})
    for e in events:
        storage.append(directory / "s.jsonl", e)


def test_known_model_from_sessions(tmp_path):
    _write_session(tmp_path)
    m, desc = storage.known_model(tmp_path)
    assert "81 answers" in desc
    assert m(_entry("고양이", 50)) == 0.0
    assert 300 < math.exp(m.theta) < 10000
    assert storage.known_model(tmp_path / "empty") is None


def test_cli_score_with_vocabtest(tmp_path, capsys, lexicon_path):
    _write_session(tmp_path)
    sample = str(ROOT / "tests/data/sample_passage.txt")
    args = ["score", sample, "--lexicon", str(lexicon_path), "--vocabtest-dir", str(tmp_path)]
    main(args + ["--vocabtest", "--json"])
    s = json.loads(capsys.readouterr().out)
    assert 0.3 < s["token_coverage"] < 1.0
    with pytest.raises(SystemExit):
        main(["score", sample, "--vocabtest", "--vocabtest-dir", str(tmp_path / "none")])


# --- statistics hardening ----------------------------------------------------------------


def _results(n_words=40, pseudo_answers=(), meanings=()):
    """Words w0..w(n-1) at ranks 100..; "know" below rank 2000."""
    r = storage.Results()
    events = []
    for i in range(n_words):
        rank = 100 + 100 * i
        ans = "know" if rank < 2000 else "dont"
        events.append(
            {
                "type": "word",
                "ts": f"{i:04}",
                "session": "s",
                "word": f"w{i}",
                "rank": rank,
                "answer": ans,
            }  # fmt: skip
        )
    for j, ans in enumerate(pseudo_answers):
        events.append({"type": "pseudo", "ts": f"5{j:03}", "word": f"p{j}", "answer": ans})
    for k, (word, correct) in enumerate(meanings):
        events.append(
            {
                "type": "meaning",
                "ts": f"{word[1:]:0>4}x{k}",
                "session": "s",
                "word": word,
                "correct": correct,
            }  # fmt: skip
        )
    r.add(events)
    return r


def test_false_alarms_need_five_pseudowords():
    """Item 10: fewer than 5 pseudoword answers: no adjustment."""
    r = _results(pseudo_answers=["know", "dont", "dont", "dont"])
    assert r.false_alarm_rate == 0.25 and r.floor() == 0.0 and r.invalid() is None
    view = session.results_view(r)
    assert view["adjusted"] is None and "fewer than 5" in view["adjustment_note"]
    r = _results(pseudo_answers=["know"] + ["dont"] * 4)
    assert r.floor() == pytest.approx(0.2) and session.results_view(r)["adjusted"]


def test_too_many_false_alarms_is_invalid(tmp_path, capsys, lexicon_path):
    """Item 10: above 0.4 the result is reported invalid and the scorer refuses it."""
    r = _results(pseudo_answers=["know", "know", "know", "dont", "dont", "dont"])
    assert "overclaim" in r.invalid()
    view = session.results_view(r)
    assert view["invalid"] and view["adjusted"] is None
    assert "INVALID" in report_format(view)
    assert _results(pseudo_answers=["know"] * 3).invalid()  # 3 of at least 5 is already > 0.4
    for e in r.words + r.pseudos:
        storage.append(tmp_path / "s.jsonl", e)
    with pytest.raises(storage.InvalidTest, match="overclaim"):
        storage.known_model(tmp_path)
    sample = str(ROOT / "tests/data/sample_passage.txt")
    with pytest.raises(SystemExit, match="cannot be used"):
        main(["score", sample, "--lexicon", str(lexicon_path), "--vocabtest",
              "--vocabtest-dir", str(tmp_path)])  # fmt: skip


def report_format(view):
    from leveler.text.report import format_vocabtest

    return format_vocabtest(view)


def test_log_post_with_floor_survives_saturated_sigmoid():
    """Item 11: a 'dont' where sigmoid(z) rounds to 1 used to hit log(0)."""
    value = model._log_post([(0.0, 0.0)], theta=20.0, b=math.log(5.0), floor=0.1)
    assert math.isfinite(value)
    assert value == pytest.approx(
        -100.0 + math.log(0.9) + model._log_post([], 20.0, math.log(5.0), 0.1)
    )
    f = model.fit([(1, False)] * 5 + [(30000, True)] * 5, floor=0.3)
    assert math.isfinite(f.theta) and math.isfinite(f.a)


def test_failed_meaning_check_is_not_known_in_the_fit():
    """Item 12."""
    plain = _results()
    checked = _results(meanings=[(f"w{i}", False) for i in range(10, 19)])
    assert [k for _, k in checked.word_obs()].count(True) == 10
    assert checked.fit().rank50 < plain.fit().rank50
    assert checked.observed()["w12"] == 0.0 and checked.observed()["w2"] == 1.0


def test_known_model_needs_twenty_word_answers(tmp_path):
    """Item 13."""
    for e in _results(n_words=19).words:
        storage.append(tmp_path / "s.jsonl", e)
    with pytest.raises(storage.InvalidTest, match="at least 20"):
        storage.known_model(tmp_path)


def test_truncated_last_line_is_skipped(tmp_path):
    """Item 14."""
    path = tmp_path / "s.jsonl"
    storage.append(path, {"type": "start", "ts": "0"})
    storage.append(path, {"type": "word", "ts": "1", "word": "w", "rank": 5, "answer": "know"})
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"type": "word", "ts": "2", "wo')
    assert [e["type"] for e in storage.read(path)] == ["start", "word"]
    # append() starts the next event on a new line, so the damaged line can end
    # up mid-file; it is still skipped (with a warning) rather than fatal
    storage.append(path, {"type": "end", "ts": "3"})
    assert [e["type"] for e in storage.read(path)] == ["start", "word", "end"]


def test_observed_know_is_discounted_under_overclaiming():
    """Item 15: unchecked 'know' is P(known | said know) unless false alarms are rare."""
    pseudos = ["know"] + ["dont"] * 4  # 20% false alarms
    r = _results(pseudo_answers=pseudos, meanings=[("w3", True)])
    f = r.fit(r.floor())
    obs = r.observed(f, r.floor())
    assert obs["w3"] == 1.0  # meaning check passed
    c = f.p(100 + 100 * 15)
    assert obs["w15"] == pytest.approx(c / (0.2 + 0.8 * c)) and obs["w15"] < 1.0
    assert obs["w30"] == 0.0
    honest = _results(pseudo_answers=["dont"] * 25)
    assert honest.observed(honest.fit(), 0.0)["w15"] == 1.0  # false alarms below 5%


# --- simulation and server -------------------------------------------------------------


def test_simulation_recovers_vocabulary_size():
    b = simulate.synthetic_bank()
    learner = simulate.Learner(4000, 1.5)
    runs = [simulate.run_one(b, learner, 200, seed) for seed in range(4)]
    est = sum(r[200]["raw"]["known"] for r in runs) / len(runs)
    assert est == pytest.approx(learner.known, rel=0.25)


def test_server_smoke(tmp_path):
    app = App(_bank(), tmp_path, 120)
    server = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(), method="POST")
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    try:
        with urllib.request.urlopen(base + "/") as r:
            assert "<title>Vocabulary test</title>" in r.read().decode()
        st = post("/api/start", {"n_items": 6})
        while not st["session"]["done"]:
            p = st["session"]["pending"]
            assert set(p) == {"kind", "index", "word"}  # never reveals pseudo/rank
            st = post("/api/answer", {"index": p["index"], "answer": "dont", "rt_ms": 1})
        assert st["results"]["session"]["words"] + st["results"]["session"]["pseudos"] == 6
        with urllib.request.urlopen(base + "/api/state") as r:
            assert json.loads(r.read())["session"]["done"]
    finally:
        server.shutdown()
        server.server_close()
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1 and storage.read(files[0])[-1]["type"] == "end"


# --- crash safety ------------------------------------------------------------------------


def _until(s, kind, min_answered=0):
    """Answer "know" until the pending question is of `kind`."""
    while not (s.pending["kind"] == kind and s.answered >= min_answered):
        p = s.pending
        if p["kind"] == "meaning":
            s.meaning(p["index"], 0, 100)
        else:
            s.answer(p["index"], "know", 100)


def test_resume_asks_the_same_question_again(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "MEANING_SHARE", 1.0)
    b = _bank(glossed=True)
    s = session.Session.new(b, tmp_path, 40, storage.Results(), seed=7)
    _until(s, "meaning", 5)
    view = s.view()
    resumed = session.Session.resume(b, s.path, storage.Results())
    assert resumed.view() == view  # the pending meaning check is not dropped
    p = resumed.pending
    resumed.meaning(p["index"], p["options"].index(p["item"].gloss), 100)
    assert resumed.events[-2]["type"] == "meaning" and resumed.events[-2]["correct"]

    _until(resumed, "item", resumed.answered)
    view = resumed.view()
    again = session.Session.resume(b, s.path, storage.Results())
    assert again.view() == view  # the same word, not a new pick
    answered = [e for e in storage.read(s.path) if e["type"] in ("word", "pseudo")]
    assert len(answered) == again.answered


def test_answer_for_another_word_is_ignored(tmp_path):
    s = session.Session.new(_bank(), tmp_path, 10, storage.Results(), seed=8)
    p = s.pending
    s.answer(p["index"], "know", 100, word="not what the server shows")
    assert s.answered == 0
    s.answer(p["index"], "know", 100, word=p["word"])
    assert s.answered == 1


def test_torn_last_line_is_skipped(tmp_path):
    b = _bank()
    s = session.Session.new(b, tmp_path, 10, storage.Results(), seed=9)
    for _ in range(3):
        s.answer(s.pending["index"], "dont", 100)
    with open(s.path, "ab") as f:
        f.write('{"type": "word", "word": "반쯤'.encode())  # cut off by a crash
    resumed = session.Session.resume(b, s.path, storage.Results())
    assert resumed.answered == 3
    resumed.answer(resumed.pending["index"], "know", 100)
    events = storage.read(s.path)  # the new event starts on its own line
    assert sum(e["type"] == "word" for e in events) == 4


_SERVER = """
import sys
from leveler.learner.vocabtest.bank import Bank, Item
from leveler.learner.vocabtest.server import App, make_server
def gloss(r):
    return "the " + "".join(chr(97 + int(d)) for d in str(r))  # 12 -> "the bc"
items = [Item(f"w{r}", "NOUN", r, gloss(r)) for r in range(1, 3001)]
pseudos = [{"word": f"p{i}", "pos": "NOUN", "base": "", "base_rank": 10 * i} for i in range(300)]
server = make_server(App(Bank(items, pseudos), __import__("pathlib").Path(sys.argv[1]), 50),
                     "127.0.0.1", 0)
print(server.server_address[1], flush=True)
server.serve_forever()
"""


def test_kill_9_loses_nothing(tmp_path):
    """A real server process, killed with SIGKILL in the middle of a session."""
    import subprocess
    import sys

    proc = subprocess.Popen(
        [sys.executable, "-c", _SERVER, str(tmp_path)], stdout=subprocess.PIPE, text=True
    )
    try:
        base = f"http://127.0.0.1:{proc.stdout.readline().strip()}"

        def post(path, body):
            req = urllib.request.Request(base + path, json.dumps(body).encode(), method="POST")
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read())

        st = post("/api/start", {"n_items": 50})["session"]
        for i in range(30):
            p = st["pending"]
            if p["kind"] == "meaning":
                st = post("/api/meaning", {"index": p["index"], "choice": 0, "word": p["word"]})
            else:
                body = {"index": p["index"], "answer": "know" if i % 2 else "dont"}
                st = post("/api/answer", {**body, "word": p["word"]})
            st = st["session"]
    finally:
        proc.kill()  # SIGKILL: no cleanup, no flush
        proc.wait()

    app = App(_bank(glossed=True), tmp_path, 50)  # what a restarted server sees
    assert app.session.view() == st
    events = storage.read(next(tmp_path.glob("*.jsonl")))
    assert sum(e["type"] in ("word", "pseudo") for e in events) == st["answered"]


def test_meaning_options_avoid_overlap_and_mixed_sources():
    items = [Item("눈", "NOUN", 100, "snow", "krdict", ("eye", "eyesight", "snow"), "명사")]
    items += [
        Item("눈삽", "NOUN", 101, "snow shovel", "krdict", (), "명사"),  # overlaps snow
        Item("안경", "NOUN", 102, "glasses; eyeglasses", "krdict", (), "명사"),  # overlaps eye
        Item("시력", "NOUN", 103, "vision", "krdict", ("vision", "snow"), "명사"),  # its sense
        Item("학교", "NOUN", 104, "school", "master", ("school",), ""),  # other source
    ]
    items += [
        Item(f"w{i}", "NOUN", 105 + i, f"the {_letters(i + 1000)}", "krdict", (), "명사")
        for i in range(10)
    ]
    sel = session.Selector(Bank(items), set(), random.Random(0))
    for seed in range(20):
        sel.rng.seed(seed)
        options = sel.meaning_options(items[0])
        assert "snow" in options and len(set(options)) == 4
        assert not {"snow shovel", "glasses; eyeglasses", "vision", "school"} & set(options)
