"""The words pass without a model: prompt, reply checks, how decisions change the reader view,
the run loop (fake providers, threads, resume), the report, the CLI and the app's chapter view.
Invented Korean text and names only."""

import json
import threading
from functools import lru_cache

import pytest

from glossary_runs import activate_for_whole_book
from leveler.app.main import create_app
from leveler.books.annotation.steps import book_steps, written_words
from leveler.books.glossary.decisions import Decisions, TermDecision, WordFix, sentence_key
from leveler.books.glossary.reader import GlossaryRun, reader_step, shown_units
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import ResumeRefused
from leveler.books.glossary.store import RunStore, active_run, glossary_dir
from leveler.books.glossary.terms import KIND_INVENTED, KIND_NAME, Proposal, TermList
from leveler.books.glossary.words_prompt import (
    WORDS_PROMPT_VERSION,
    WORDS_SCHEMA,
    WORDS_SYSTEM_PROMPT,
    reader_line,
    words_user_message,
)
from leveler.books.glossary.words_reply import (
    check_words_reply,
    parse_words_reply,
)
from leveler.books.glossary.words_run import WordsRequest, piece_sentences, run_words_pass
from leveler.cli import main
from leveler.learner.reading_pages import page_snapshot
from leveler.rewrite import roles
from leveler.rewrite.providers import Completion, FakeProvider
from leveler.text.analyser import READER_MODEL, shared_analyser
from leveler.text.lexicon.krdict import KrdictIndex
from leveler.text.lexicon.table import Entry, Lexicon
from leveler.text.resolver import Resolver
from test_reading_log import _SNAPSHOT_FIELDS, make_reader, shown_event


def entry(lemma, pos, rank):
    return Entry(lemma, pos, rank, "test", {"test": rank}, {})


@pytest.fixture(scope="module")
def base(analyser):
    lexicon = Lexicon(
        [
            entry("하늘", "NOUN", 100),
            entry("보이다", "PRED", 50),
            entry("쳐다보다", "PRED", 3000),
            entry("되다", "PRED", 5),
            entry("친구", "NOUN", 200),
        ],
        krdict=KrdictIndex({"오색찬란하다": {"PRED": "고급"}}),
    )
    return Resolver(shared_analyser(READER_MODEL), lexicon)


def term_list(*terms):
    listed = TermList()
    listed.fold([Proposal(kind, term, "x", gloss) for kind, term, gloss in terms], 1, 0)
    return listed


S1 = "하늘이 오색찬란한 새로 보였다."
S2 = "친구가 일이 됬다."
S3 = "도윤은 하늘을 보았다."
TEXT = f"{S1} {S2} {S3}"


def fix(sentence, word, problem, lemma="", spelling="", gloss=""):
    return WordFix(sentence_key(sentence), word, problem, lemma, spelling, gloss)


def decisions(*items):
    result = Decisions()
    for item in items:
        table = result.words if isinstance(item, WordFix) else result.terms
        table.setdefault(item.sentence, []).append(item)
    return result


def shown(text, base, glossary=None, step=1):
    return {
        (u.start, u.end): u for u in shown_units(text, base, glossary, step) if u.resolved.lemma
    }


def lemmas(units):
    return [u.resolved.lemma for u in units if u.resolved.unit.category in ("content", "proper")]


# --- prompt ------------------------------------------------------------------------------


def test_words_prompt_is_fixed_and_the_schema_is_strict():
    assert WORDS_PROMPT_VERSION == "glossary-v0-words-3"
    assert WORDS_SYSTEM_PROMPT.startswith("You are checking the reader view of a Korean novel")
    assert WORDS_SCHEMA["additionalProperties"] is False
    words = WORDS_SCHEMA["properties"]["words"]["items"]
    assert words["required"] == ["sentence", "word", "problem", "lemma", "spelling", "gloss"]
    assert words["properties"]["problem"]["enum"] == [
        "wrong_reading", "typo", "slang", "dialect", "missed_name",
    ]  # fmt: skip
    assert WORDS_SCHEMA["required"] == ["words"]  # no homograph answers: the ambiguity pass's
    assert words["additionalProperties"] is False
    assert "「?」" not in WORDS_SYSTEM_PROMPT and "terms" not in WORDS_SCHEMA["properties"]


def test_user_message_numbers_sentences_and_marks_terms():
    forms = [("도윤", "name"), ("하늘", "name"), ("보다", "")]
    assert reader_line(forms) == "「도윤」 · 「하늘」 · 보다"
    message = words_user_message([(S3 + " ", forms), ("네.", [])])
    assert message == f"S1  {S3}\n    「도윤」 · 「하늘」 · 보다\nS2  네."


# --- reply -------------------------------------------------------------------------------


def views(base, text=TEXT, terms=None):
    step = book_steps(f"# 장\n\n{text}\n")[0]
    return list(piece_sentences(step, GlossaryRun(terms or term_list()), base))


def test_piece_sentences_hold_the_reader_units_of_each_sentence(base):
    sentences = views(base, terms=term_list((KIND_NAME, "도윤", None), (KIND_NAME, "하늘", None)))
    assert [view.text.strip() for view in sentences][1:] == [S1, S2, S3]  # title line is S1
    last = sentences[-1]
    assert [(u.lemma, u.kind, u.homograph) for u in last.units] == [
        ("도윤", "name", False), ("하늘", "name", True), ("보다", "content", False),
    ]  # fmt: skip
    assert all(last.text[u.start : u.end] in (u.lemma, "보") for u in last.units)


def test_reply_items_are_checked_against_the_sentences(base):
    sentences = views(base, terms=term_list((KIND_NAME, "하늘", None), (KIND_NAME, "도윤", None)))
    s = lambda n: f"S{n}"  # noqa: E731  (the title line is S1)
    words = [
        {"sentence": s(3), "word": "됬다.", "problem": "typo", "lemma": "", "spelling": "됐다",
         "gloss": ""},  # fmt: skip
        {"sentence": s(2), "word": "보였다.", "problem": "wrong_reading", "lemma": "보이다",
         "spelling": "", "gloss": ""},  # same lemma as shown
        {"sentence": s(2), "word": "보였다.", "problem": "wrong_reading", "lemma": "먹어치우다",
         "spelling": "", "gloss": ""},  # not a dictionary word, no gloss
        {"sentence": s(2), "word": "새로", "problem": "missed_name", "lemma": "새",
         "spelling": "", "gloss": "a bird"},  # fine
        {"sentence": s(9), "word": "새로", "problem": "slang", "lemma": "x", "spelling": "",
         "gloss": ""},  # no such sentence
        {"sentence": s(2), "word": "없는말", "problem": "slang", "lemma": "x", "spelling": "",
         "gloss": ""},  # not in sentence
        {"sentence": s(2), "word": "하늘이", "problem": "slang", "lemma": "x", "spelling": "",
         "gloss": ""},  # a name already
        {"sentence": s(3), "word": "친구가", "problem": "typo", "lemma": "", "spelling": "",
         "gloss": ""},  # no spelling
        {"sentence": s(3), "word": "친구가", "problem": "dialect", "lemma": "", "spelling": "",
         "gloss": ""},  # no lemma
        {"sentence": s(2), "word": "새로", "problem": "missed_name", "lemma": "새", "spelling": "",
         "gloss": ""},  # duplicate
    ]  # fmt: skip
    checked = check_words_reply(words, sentences, lambda lemma: lemma != "먹어치우다", frozenset())
    assert [(i["kind"], i["word"]) for i in checked.accepted] == [
        ("word", "됬다"), ("word", "새로"),
    ]  # fmt: skip
    assert checked.accepted[1]["sentence"] == S1  # stored by the sentence's text, not its number
    dropped = sorted(p.rsplit(": ", 1)[1] for p in checked.problems)
    assert dropped == sorted([
        "lemma as shown", "non-dictionary lemma without a gloss", "no such sentence",
        "word not in sentence", "already a name",
        "no spelling", "no lemma", "duplicate",
    ])  # fmt: skip


def test_words_the_ambiguity_pass_decided_are_left_alone(base):
    sentences = views(base)
    words = [
        {"sentence": "S2", "word": "새로", "problem": "missed_name", "lemma": "새", "spelling": "",
         "gloss": "a bird"},
    ]  # fmt: skip
    decided = frozenset({(sentence_key(S1), "새로")})
    checked = check_words_reply(words, sentences, lambda lemma: True, decided)
    assert checked.accepted == []
    assert checked.problems == ["word missed_name 새로: decided by the ambiguity pass"]


def test_reply_must_be_the_answer_json():
    assert parse_words_reply('{"words": []}') == []
    for bad in (
        "nope",
        "[]",
        "{}",
        '{"words": [], "terms": []}',
        '{"words": [{"sentence": "S1"}]}',
    ):
        with pytest.raises(ValueError):
            parse_words_reply(bad)


def test_written_words_strip_punctuation_and_quotes():
    assert [w for _, _, w in written_words('"안녕," 그가 말했다.')] == ["안녕", "그가", "말했다"]
    assert written_words("…") == []


# --- applying decisions ------------------------------------------------------------------


def test_without_decisions_names_and_homographs_are_as_the_terms_say(base):
    glossary = GlossaryRun(term_list((KIND_NAME, "하늘", None), (KIND_INVENTED, "도윤", "a boy")))
    units = shown_units(TEXT, base, glossary, 1)
    names = [(u.term, u.gloss, u.homograph) for u in units if u.term]
    assert names == [("하늘", None, True), ("도윤", "a boy", False), ("하늘", None, True)]


def test_an_invented_term_after_a_digit_is_the_term_and_a_name_is_not(base):
    sentence = "송이는 50반짝만 냈다. 장미 5송이를 샀다."
    glossary = GlossaryRun(term_list((KIND_INVENTED, "반짝", "a coin"), (KIND_NAME, "송이", None)))
    terms = [(u.term, u.gloss) for u in shown_units(sentence, base, glossary, 1) if u.term]
    assert terms == [("송이", None), ("반짝", "a coin")]  # 5송이: five flowers


def test_a_term_decided_as_the_word_is_ordinary_text_in_that_sentence_only(base):
    glossary = GlossaryRun(
        term_list((KIND_NAME, "하늘", None)),
        decisions(TermDecision(sentence_key(S3), "하늘", "하늘을", "word")),
    )
    units = shown_units(TEXT, base, glossary, 1)
    kinds = [
        (u.resolved.lemma, u.resolved.unit.category) for u in units if u.resolved.lemma == "하늘"
    ]
    assert kinds == [("하늘", "proper"), ("하늘", "content")]  # S1 stays a name, S3 is the word
    word = [
        u for u in units if u.resolved.lemma == "하늘" and u.resolved.unit.category == "content"
    ][0]
    assert TEXT[word.start : word.end] == "하늘" and word.resolved.rank == 100


def test_a_term_decision_applies_to_its_written_word_only(base):
    sentence = "하늘은 하늘을 보았다."
    glossary = GlossaryRun(
        term_list((KIND_NAME, "하늘", None)),
        decisions(TermDecision(sentence_key(sentence), "하늘", "하늘을", "word")),
    )
    units = shown_units(sentence, base, glossary, 1)
    kinds = [u.resolved.unit.category for u in units if u.resolved.lemma == "하늘"]
    assert kinds == ["proper", "content"]  # the man looks at the sky
    assert [u.resolved.lemma for u in units if u.start > TEXT.index(S3) and u.term] == []


def test_corrections_change_the_shown_lemma_for_that_written_word_only(base):
    spread = f"{S1} {S1}"
    glossary = GlossaryRun(
        term_list(),
        decisions(fix(S1, "보였다", "wrong_reading", "쳐다보다", gloss="stare")),
    )
    units = shown_units(spread, base, glossary, 1)
    stare = [u for u in units if u.resolved.lemma == "쳐다보다"]
    assert [spread[u.start : u.end] for u in stare] == ["보였", "보였"]  # same sentence text
    assert stare[0].gloss == "stare" and stare[0].resolved.rank == 3000  # resolution for scoring
    elsewhere = shown_units(f"{S2} 그가 보였다.", base, glossary, 1)
    assert "쳐다보다" not in lemmas(elsewhere)  # no spreading to other sentences


def test_typo_shows_the_lemmas_of_the_spelling_and_a_missed_name_is_a_name(base):
    glossary = GlossaryRun(
        term_list(),
        decisions(
            fix(S2, "됬다", "typo", spelling="됐다"),
            fix(S1, "새로", "missed_name", "새", gloss="a bird"),
        ),
    )
    units = shown_units(TEXT, base, glossary, 1)
    assert "되다" in lemmas(units)
    bird = [u for u in units if u.term == "새"][0]
    assert (bird.gloss, TEXT[bird.start : bird.end]) == ("a bird", "새")
    plain = shown_units(TEXT, base, None, 1)
    assert [u for u in plain if u.term is None and u.resolved.lemma == "새"]  # was a word


def test_joined_word_is_one_reader_unit_with_its_resolution(base):
    unit = next(u for u in shown_units(S1, base) if u.resolved.lemma == "오색찬란하다")
    assert S1[unit.start : unit.end] == "오색찬란한"


def test_reader_step_gives_the_resolution_of_every_unit(base):
    step = book_steps(f"# 장\n\n{S2}\n")[0]
    glossary = GlossaryRun(term_list(), decisions(fix(S2, "됬다", "typo", spelling="됐다")))
    units = reader_step(step, glossary, base)
    assert all(unit.resolved is not None for unit in units)
    assert [unit.lemma for unit in units if unit.kind == "content"][-2:] == ["일", "되다"]


# --- the run -----------------------------------------------------------------------------

BOOK = f"# 첫 장\n\n{S1}\n\n{S2}\n\n# 둘째 장\n\n{S3}\n"


def make_run_json(run_id, settings):
    """What run.json holds after a terms pass (the fields the report reads)."""
    return {
        "run_id": run_id, "book": "story", "started": "2026-01-01T00:00:00Z", "model": "m",
        "settings": settings, "prompt_version": "p", "code": {"commit": None, "dirty": False},
    }  # fmt: skip


@pytest.fixture
def book(tmp_path):
    path = tmp_path / "books" / "story" / "book.md"
    path.parent.mkdir(parents=True)
    path.write_text(BOOK, encoding="utf-8")
    store = RunStore(glossary_dir(path) / "20260101-000000-test")
    store.create(make_run_json(store.run_id, {"step_characters": 8000}))
    store.write_terms(term_list((KIND_NAME, "하늘", None), (KIND_NAME, "도윤", None)))
    activate_for_whole_book(path, store.run_id)
    return path


def label_of(user, text):
    """The sentence label the message gives to the sentence starting with `text`."""
    return next(line.split()[0] for line in user.splitlines() if line[4:].startswith(text))


def scripted(**overrides):
    """A fake model that answers a typo in S2 for the piece that holds it."""
    threads = set()

    def answer(system, messages):
        threads.add(threading.get_ident())
        user = messages[0]["content"]
        words = []
        if "친구가" in user:
            words = [{"sentence": label_of(user, "친구가"), "word": "됬다.", "problem": "typo",
                      "lemma": "", "spelling": "됐다", "gloss": ""}]  # fmt: skip
        reply = json.dumps({"words": words}, ensure_ascii=False)
        return overrides.get(user.splitlines()[0], reply)

    provider = FakeProvider("fake/model", fn=answer)
    provider.threads = threads
    return provider


def run(book, base, provider, **kwargs):
    request = WordsRequest(book_path=book, model="fake/model", **kwargs)
    outcome = run_words_pass(request, base, provider, lambda s: None, lambda message: None)
    return outcome, RunStore(glossary_dir(book) / outcome.run_id)


def test_words_pass_stores_every_request_and_applies_in_the_reader_view(book, base):
    provider = scripted()
    outcome, store = run(book, base, provider, piece_characters=30, concurrency=3)
    records = store.word_records()
    assert outcome.failed_pieces == [] and outcome.pieces_done == len(records) >= 3
    assert {(r["step"], r["piece"]) for r in records} == {
        (r["step"], r["piece"]) for r in records
    }  # one record per piece
    assert all(r["prompt_version"] == WORDS_PROMPT_VERSION for r in records)
    attempt = records[0]["attempts"][0]
    assert attempt["system"] == WORDS_SYSTEM_PROMPT and attempt["request"].startswith("S1  ")
    for key in ("reply", "reasoning", "provider", "latency_ms", "cost_usd", "finish_reason"):
        assert key in attempt
    assert {system for system, _ in provider.calls} == {WORDS_SYSTEM_PROMPT}
    # the reader line of S3 shows both terms as names: 「도윤」 and 「하늘」, no homograph mark
    assert any("「도윤」 · 「하늘」 · 보다" in call[1][0]["content"] for call in provider.calls)

    accepted = [item for r in store.word_records() for item in r["accepted"]]
    assert [item["kind"] for item in accepted] == ["word"]
    glossary = GlossaryRun.load(book)
    assert glossary.decisions.words[sentence_key(S2)][0].spelling == "됐다"

    report = format_report(store)
    assert "words listed: typo x1" in report and "pieces recorded" in report
    assert "homograph" not in report
    assert store.report_path.read_text(encoding="utf-8").strip() == report


def test_pieces_run_in_any_order_in_a_thread_pool_and_resume(book, base):
    provider = scripted()
    outcome, store = run(book, base, provider, piece_characters=30, concurrency=4, steps=(1, 1))
    first = len(store.word_records())
    assert 0 < first and {r["step"] for r in store.word_records()} == {1}
    resumed = scripted()
    again, store = run(book, base, resumed, piece_characters=30, steps=(1, 2))
    assert again.run_id == outcome.run_id and again.pieces_done == len(store.word_records()) - first
    assert all("친구가" not in c[1][0]["content"] for c in resumed.calls)  # step 1 not asked again
    # a different setting is another identity
    with pytest.raises(ResumeRefused, match="settings"):
        run(book, base, scripted(), piece_characters=31)


def test_failed_pieces_are_counted(book, base):
    cut = Completion("{}", "m", stop_reason="length")
    first_line = "S1  첫 장"
    outcome, store = run(
        book, base, scripted(**{first_line: cut}), piece_characters=30, steps=(1, 1)
    )
    assert outcome.failed_pieces and all(s == 1 for s, _ in outcome.failed_pieces)
    failed = [r for r in store.word_records() if r["status"] == "failed"][0]
    assert [a["status"] for a in failed["attempts"]] == ["cut_off", "cut_off"] and failed[
        "accepted"
    ] == []


def test_cost_ceiling_stops_the_pass(book, base):
    priced = Completion('{"words": []}', "m", usage={"cost_usd": 1.0})
    provider = FakeProvider("fake/model", script=[priced])
    outcome, store = run(book, base, provider, piece_characters=30, concurrency=1, max_cost=1.5)
    assert outcome.stopped and outcome.pieces_done == 1


def test_cli_words_with_the_fake_provider(book, lexicon_path, tmp_path, capsys, monkeypatch):
    provider = FakeProvider("fake/model", script=['{"words": []}'])
    monkeypatch.setattr(roles, "make_provider", lambda name, model, **options: provider)
    main(
        ["books", "glossary", "words", str(book), "--steps", "1-2", "--concurrency", "2",
         "--lexicon", str(lexicon_path), "--data-dir", str(tmp_path)]
    )  # fmt: skip
    assert provider.params[0]["max_tokens"] == 4000 and "thinking" not in provider.params[0]
    assert provider.params[0]["schema"] == WORDS_SCHEMA
    assert "pieces recorded, 0 failed" in capsys.readouterr().out
    main(["books", "glossary", "report", str(book)])
    assert "Words pass of run" in capsys.readouterr().out
    assert active_run(glossary_dir(book))


# --- the app -----------------------------------------------------------------------------


def test_app_chapter_shows_the_glossary_reader_view(tmp_path, lexicon_path):
    reader, book = make_reader(
        tmp_path, lexicon_path, text="# 장\n\n친구가 일이 됬다. 하늘을 오색찬란한 집에 갔다.\n"
    )
    title, body = reader.chapters(book)[0]

    def lemma_rows():
        data = reader.chapter_data(book, 0, title, body)
        return data["version"], {row["lemma"]: row for row in data["words"].values()}

    plain_version, plain = lemma_rows()
    assert "친구" in plain and plain["친구"]["kind"] == "content"
    # marks made on this analysis: a tap on 친구, a check on 일 and a tap on its particle 이
    before = reader.chapter_data(book, 0, title, body)
    place = {
        row["surface"]: (key, row) for key, row in before["layout"]["words"].items()
    }  # the first sentence's surfaces are distinct
    after_shown = dict(book="book", version=plain_version, baseline=None)
    after_shown.update(dict.fromkeys(_SNAPSHOT_FIELDS))
    reader.reading_log.append(
        [
            shown_event(**after_shown, kind=kind, word=place[surface][0], elapsed_ms=elapsed)
            for elapsed, (kind, surface) in enumerate(
                [("tap", "친구"), ("check", "일"), ("tap", "이")], start=1
            )
        ]
    )
    marked = reader.chapter_data(book, 0, title, body)
    assert marked["marks"] == sorted([place["친구"][0], place["이"][0]])
    assert marked["checks"] == [place["일"][0]]
    # an active run: 친구 is an invented term with a gloss
    store = RunStore(glossary_dir(book) / "20260101-000000-test")
    store.create(make_run_json(store.run_id, {}))
    store.write_terms(term_list((KIND_INVENTED, "친구", "pal")))
    activate_for_whole_book(book, store.run_id)
    named_version, named = lemma_rows()
    assert named["친구"]["kind"] == "name" and named["친구"]["meanings"] == ("pal",)
    assert named_version == plain_version  # the same text: recorded marks stay with it
    # a words record: the corrected lemma is shown
    sentence = "친구가 일이 됬다."
    record = {"step": 1, "piece": 1, "chapter": 0, "accepted": [
        fix(sentence, "일이", "slang", "일거리", gloss="work").to_json()]}  # fmt: skip
    store.append_word_record(record)
    fixed_version, fixed = lemma_rows()
    assert "일거리" in fixed and "일" not in fixed and fixed_version == named_version
    # the marks made on the first analysis are still on their words
    fixed_data = reader.chapter_data(book, 0, title, body)
    assert (fixed_data["marks"], fixed_data["checks"]) == (marked["marks"], marked["checks"])
    assert fixed["일거리"]["meanings"] == ("work",)
    # the stored page context resolves with the same view
    layout = reader.rendered_chapter("book", 0)["layout"]
    context = page_snapshot(layout, 0, len(layout.groups)).context_text
    assert {u.lemma for u in reader.resolve_page_in_book("book", context)} >= {"일거리", "친구"}


def test_a_page_built_while_the_glossary_changes_is_not_saved_as_the_new_glossarys(
    tmp_path, lexicon_path
):
    """A build that started before a words record was written saves its page under the
    glossary it read: after a restart the page is built with the record, not served stale."""
    reader, book = make_reader(tmp_path, lexicon_path, text="# 장\n\n친구가 일이 됬다.\n")
    title, body = reader.chapters(book)[0]
    store = RunStore(glossary_dir(book) / "20260101-000000-test")
    store.create(make_run_json(store.run_id, {}))
    store.write_terms(term_list((KIND_INVENTED, "친구", "pal")))
    activate_for_whole_book(book, store.run_id)
    text_before_the_record = reader.page_text(book, 0, title, body)
    record = {"step": 1, "piece": 1, "chapter": 0, "accepted": [
        fix("친구가 일이 됬다.", "일이", "slang", "일거리", gloss="work").to_json()]}  # fmt: skip
    store.append_word_record(record)
    reader.build_page(book, 0, text_before_the_record, None)  # the build ends after the change

    restarted = create_app(reader.settings).state.reader
    words = restarted.chapter_data(book, 0, title, body)["words"].values()
    assert "일거리" in {row["lemma"] for row in words}


def test_two_threads_asking_for_the_glossary_at_once_get_the_same_run(tmp_path, lexicon_path):
    """Pages are compared by the glossary object they were built with: a run loaded twice at
    the same stamp would make a page just built look like a page of another text."""
    reader, book = make_reader(tmp_path, lexicon_path, text="# 장\n\n친구가 일이 됬다.\n")
    store = RunStore(glossary_dir(book) / "20260101-000000-test")
    store.create(make_run_json(store.run_id, {}))
    store.write_terms(term_list((KIND_INVENTED, "친구", "pal")))
    activate_for_whole_book(book, store.run_id)
    # Both loads would meet here if two could run at once; one alone gives up waiting.
    both_loading = threading.Barrier(2, timeout=1)
    load_run = reader.load_glossary.__wrapped__

    def load_when_both_are_here_or_alone(*arguments):
        try:
            both_loading.wait()
        except threading.BrokenBarrierError:
            pass
        return load_run(*arguments)

    reader.load_glossary = lru_cache(maxsize=4)(load_when_both_are_here_or_alone)
    loaded = []
    threads = [
        threading.Thread(target=lambda: loaded.append(reader.glossary(book))) for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert loaded[0] is not None and loaded[0] is loaded[1]
