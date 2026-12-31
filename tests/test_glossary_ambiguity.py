"""The ambiguity questions without a model: the ㄹ flag, items and their windows, answer handling,
the batches (fake providers), how stored decisions reach the reader view, the report and the
pass over a retold book. Invented Korean text and names only."""

import json
import re
from dataclasses import asdict, replace

import pytest

from glossary_runs import activate_for_whole_book, use_provider
from leveler.books.annotation.steps import book_steps
from leveler.books.glossary import ambiguity_run
from leveler.books.glossary.ambiguity import (
    CONTEXT_AFTER,
    CONTEXT_BEFORE,
    KIND_HOMOGRAPH,
    KIND_RIEUL,
    rieul_flag,
    rieul_other_reading,
    step_items,
)
from leveler.books.glossary.ambiguity_prompt import (
    AMBIGUITY_PROMPT_VERSION,
    AMBIGUITY_SCHEMA,
    SYSTEM_PROMPT,
    user_message,
)
from leveler.books.glossary.ambiguity_reply import check_ambiguity_reply, parse_ambiguity_reply
from leveler.books.glossary.ambiguity_run import pending_batches, run_batch
from leveler.books.glossary.calls import Budget
from leveler.books.glossary.decisions import ReadingCorrection, TermDecision, sentence_key
from leveler.books.glossary.reader import GlossaryRun, ReaderUnit, shown_units
from leveler.books.glossary.report import format_report
from leveler.books.glossary.rewrite_ambiguity import (
    RewriteAmbiguityRequest,
    run_rewrite_ambiguity_pass,
)
from leveler.books.glossary.rewrite_view import (
    load_rewrite_glossary,
    own_ambiguity_records,
    source_chapter,
)
from leveler.books.glossary.store import RunStore, glossary_dir
from leveler.books.glossary.terms import KIND_NAME, KIND_UPDATE, Proposal, TermList
from leveler.cli import main
from leveler.rewrite.paid import CallLog
from leveler.rewrite.providers import (
    AnthropicProvider,
    Completion,
    FakeProvider,
    OpenAICompatibleProvider,
)
from leveler.rewrite.roles import AMBIGUITY, DEFAULT_ROLES, call_params, provider_for
from leveler.text.analyser import READER_MODEL, shared_analyser
from leveler.text.lexicon.krdict import KrdictIndex
from leveler.text.lexicon.table import Entry, Lexicon
from leveler.text.resolver import Resolver

AMBIGUITY_DEFAULT = DEFAULT_ROLES[AMBIGUITY]


def entry(lemma, pos, rank):
    return Entry(lemma, pos, rank, "test", {"test": rank}, {})


def small_lexicon(with_gal: bool = True) -> Lexicon:
    """사다, 살다 and 가다 are words; 갈다 (to grind) only when `with_gal`."""
    krdict = {"사다": {"PRED": "초급"}, "살다": {"PRED": "초급"}, "가다": {"PRED": "초급"}}
    krdict.update({"하늘": {"NOUN": "초급"}, "먹다": {"PRED": "초급"}, "파다": {"PRED": "초급"}})
    krdict.update({"팔다": {"PRED": "초급"}})
    if with_gal:
        krdict["갈다"] = {"PRED": "중급"}
    rows = [entry("사다", "PRED", 100), entry("가다", "PRED", 10), entry("하늘", "NOUN", 100)]
    rows += [entry("살다", "PRED", 90), entry("친구", "NOUN", 200), entry("먹다", "PRED", 20)]
    return Lexicon(rows, krdict=KrdictIndex(krdict))


@pytest.fixture(scope="module")
def base():
    return Resolver(shared_analyser(READER_MODEL), small_lexicon())


def unit(sentence, written, lemma):
    """A content unit over the written stem `written` (first occurrence) shown as `lemma`."""
    start = sentence.index(written)
    return ReaderUnit(start, start + len(written), lemma, "content")


# --- the ㄹ flag --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sentence", "written", "shown", "other"),
    [
        ("친구는 사는 곳이 좋다.", "사", "사다", "살다"),  # ㄴ follows: 사는 can be 살는 -> 사는
        ("친구가 집에 산다.", "산", "살다", "사다"),  # shown 살다, written 산: fused ㄴ
        ("친구가 집에 삽니다.", "삽", "사다", "살다"),  # fused ㅂ
        ("친구가 사세요.", "사", "사다", "살다"),  # ㅅ follows
        ("친구가 사오는 길.", "사", "사다", "살다"),  # 오 follows
        ("그는 가는 길.", "가", "가다", "갈다"),  # 가다 is not a ㄹ verb but 갈다 is a word
        ("친구가 파는 책.", "파", "파다", "팔다"),
        ("친구가 사는 책.", "사", "살다", "사다"),  # shown 살다 with the stem's ㄹ dropped
    ],
)
def test_rieul_flag_positive_cases(sentence, written, shown, other):
    lexicon = small_lexicon()
    assert rieul_flag(sentence, unit(sentence, written, shown), lexicon) == other


@pytest.mark.parametrize(
    ("sentence", "written", "shown"),
    [
        ("친구가 책을 사고 왔다.", "사", "사다"),  # ㄹ does not drop before 고
        ("친구가 책을 샀다.", "샀", "사다"),  # 샀 is not 산 or 삽
        ("친구가 밥을 먹는다.", "먹", "먹다"),  # a stem ending in another final
        ("친구가 좋은 곳.", "좋", "좋다"),
        ("친구가 사는 곳.", "사", "사"),  # not a verb lemma
        ("친구가 살았다.", "살", "살다"),  # ㄹ kept: no drop
    ],
)
def test_rieul_flag_negative_cases(sentence, written, shown):
    assert rieul_flag(sentence, unit(sentence, written, shown), small_lexicon()) is None


def test_rieul_flag_needs_the_other_reading_in_the_dictionary():
    sentence = "그는 가는 길."
    assert rieul_other_reading(sentence, unit(sentence, "가", "가다")) == "갈다"  # by form alone
    assert rieul_flag(sentence, unit(sentence, "가", "가다"), small_lexicon()) == "갈다"
    assert rieul_flag(sentence, unit(sentence, "가", "가다"), small_lexicon(with_gal=False)) is None


def test_rieul_flag_only_for_content_units():
    sentence = "사는 곳"
    name = ReaderUnit(0, 1, "사다", "name")
    assert rieul_flag(sentence, name, small_lexicon()) is None


def test_rieul_drops_before_honorific_sieut_only():
    # 사서 is 사 + 아서: 살다 would be 살아서, so it is not flagged; 사세요 can be either
    lexicon = small_lexicon()
    plain = "친구가 사서 왔다."
    assert rieul_flag(plain, unit(plain, "사", "사다"), lexicon) is None
    honorific = "어디 사세요?"
    assert rieul_flag(honorific, unit(honorific, "사", "사다"), lexicon) == "살다"


def test_rieul_does_not_drop_before_a_bieup_syllable():
    sentence = "다 사버렸다."
    assert rieul_flag(sentence, unit(sentence, "사", "사다"), small_lexicon()) is None


# --- items -------------------------------------------------------------------------------

SENTENCES = [
    "친구가 책을 샀다.",
    "그는 집에 갔다.",
    "친구는 사는 곳이 좋다.",
    "그가 하늘을 보았다.",
    "아무 일도 없었다.",
    "끝났다.",
]
TEXT = " ".join(SENTENCES)


def term_list(*terms):
    listed = TermList()
    listed.fold([Proposal(KIND_NAME, term, description) for term, description in terms], 1, 0)
    return listed


def the_step(text=TEXT):
    return book_steps(f"# 장\n\n{text}\n")[0]


def test_items_carry_the_window_the_mark_and_the_choices(base):
    terms = term_list(("하늘", "a man who runs a bakery"))
    items = step_items(the_step(), terms, base)
    assert [(item.kind, item.word) for item in items] == [
        (KIND_RIEUL, "사는"),
        (KIND_HOMOGRAPH, "하늘을"),
    ]
    rieul, homograph = items
    assert (CONTEXT_BEFORE, CONTEXT_AFTER) == (2, 1)
    assert rieul.context_before == (SENTENCES[0], SENTENCES[1])  # two before
    assert rieul.target == "친구는 「사는」 곳이 좋다."
    assert rieul.context_after == (SENTENCES[3],)  # one after
    assert rieul.choices == ("사다", "살다") and (rieul.shown, rieul.other) == ("사다", "살다")
    assert rieul.key == sentence_key(SENTENCES[2]) and rieul.offset == 4
    assert homograph.target == "그가 「하늘을」 보았다."
    assert homograph.context_before == (SENTENCES[1], SENTENCES[2])
    assert homograph.context_after == (SENTENCES[4],)
    assert homograph.choices == (
        "the story's name 하늘: a man who runs a bakery",
        "the ordinary Korean word 하늘",
    )
    assert homograph.other == ""


def test_the_window_stops_at_the_step_edges(base):
    first = step_items(the_step("친구가 사는 곳. 그가 갔다. 끝."), term_list(), base)[0]
    assert first.context_before == ("장",)  # the title line is the step's first sentence
    last = step_items(the_step("그가 갔다. 끝. 친구가 사는 곳."), term_list(), base)[0]
    assert last.context_after == () and len(last.context_before) == 2


def test_items_are_built_from_the_terms_alone_and_the_same_flag_counts_once(base):
    text = "친구는 사는 곳이 좋다. 친구는 사는 곳이 좋다 사는 곳."
    items = step_items(the_step(text), term_list(), base)
    assert [(item.sentence_index, item.word) for item in items] == [(1, "사는"), (2, "사는")]
    # a term decided `word` elsewhere changes nothing here: no decisions go in
    assert all(item.kind == KIND_RIEUL for item in items)


def test_user_message_numbers_the_items_with_their_context(base):
    items = step_items(the_step(), term_list(("하늘", "a man")), base)
    message = user_message(items)
    first = message.split("\n\n")[0]
    assert first == (
        "Item I1. Choices: A = 사다; B = 살다\n"
        f"(context) {SENTENCES[0]}\n(context) {SENTENCES[1]}\n"
        f"TARGET: 친구는 「사는」 곳이 좋다.\n(context) {SENTENCES[3]}"
    )
    assert message.count("Item I") == 2 and "Item I2. Choices: A = the story's name" in message


def test_prompt_is_fixed_and_the_schema_is_strict():
    assert AMBIGUITY_PROMPT_VERSION == "glossary-v0-ambiguity"
    assert SYSTEM_PROMPT.startswith("You resolve ambiguous words in Korean text")
    assert AMBIGUITY_SCHEMA["additionalProperties"] is False
    answer = AMBIGUITY_SCHEMA["properties"]["answers"]["items"]
    assert answer["required"] == ["item", "choice", "lemma"]
    assert answer["properties"]["choice"]["enum"] == ["A", "B", "neither"]
    assert answer["additionalProperties"] is False


# --- answers -----------------------------------------------------------------------------


def answer(item, choice, lemma=""):
    return {"item": item, "choice": choice, "lemma": lemma}


def check(base, answers, is_word=lambda lemma: lemma != "없는말"):
    items = step_items(the_step(), term_list(("하늘", "a man")), base)  # I1 ㄹ, I2 homograph
    return check_ambiguity_reply(answers, items, is_word)


def test_choice_a_keeps_the_shown_reading_and_for_a_term_means_the_term(base):
    checked = check(base, [answer("I1", "A"), answer("I2", "A")])
    assert checked.accepted == [
        TermDecision(sentence_key(SENTENCES[3]), "하늘", "하늘을", "term").to_json()
    ]
    assert checked.problems == [] and checked.choices["A"] == 2 and checked.unanswered == 0


def test_choice_b_is_the_other_reading(base):
    checked = check(base, [answer("I1", "B"), answer("I2", "B")])
    assert checked.accepted == [
        ReadingCorrection(sentence_key(SENTENCES[2]), "사는", "살다").to_json(),
        TermDecision(sentence_key(SENTENCES[3]), "하늘", "하늘을", "word").to_json(),
    ]
    assert checked.accepted[0] == {  # the stored form of a reading correction
        "kind": "word", "sentence": SENTENCES[2], "word": "사는", "problem": "wrong_reading",
        "lemma": "살다", "spelling": "", "gloss": "",
    }  # fmt: skip


def test_neither_is_accepted_for_a_new_word_and_dropped_otherwise(base):
    accepted = check(base, [answer("I1", "neither", "사오다")])
    assert accepted.accepted == [
        ReadingCorrection(sentence_key(SENTENCES[2]), "사는", "사오다").to_json()
    ]
    for lemma, reason in [
        ("", "no lemma"),
        ("사다", "lemma as shown"),
        ("없는말", "not a dictionary word"),
    ]:
        dropped = check(base, [answer("I1", "neither", lemma)])
        assert dropped.accepted == [] and dropped.problems == [f"rieul 사는: {reason}"]
    term = check(base, [answer("I2", "neither", "하늘")])
    assert term.accepted == [] and term.problems == ["homograph 하늘을: neither for a term"]


def test_unknown_items_duplicates_and_unanswered_items(base):
    checked = check(base, [answer("I9", "A"), answer("I1", "B"), answer("I1", "A")])
    assert [item["lemma"] for item in checked.accepted] == ["살다"]  # the first answer counts
    assert checked.problems == ["item I9: unknown item", "rieul 사는: duplicate answer"]
    assert checked.unanswered == 1  # I2 has no answer: it stays a name


def test_reply_must_be_the_answer_json():
    good = '{"answers": [{"item": "I1", "choice": "A", "lemma": ""}]}'
    assert parse_ambiguity_reply(good) == [answer("I1", "A")]
    for bad in (
        "nope",
        "[]",
        '{"answers": {}}',
        '{"answers": [{"item": "I1"}]}',
        '{"answers": [{"item": "I1", "choice": "C", "lemma": ""}]}',
    ):
        with pytest.raises(ValueError):
            parse_ambiguity_reply(bad)


# --- the run -----------------------------------------------------------------------------

CHAPTER_ONE = "친구가 사는 곳. 친구가 파는 책. 그는 가는 길. 그가 하늘을 보았다."
BOOK = f"# 첫 장\n\n{CHAPTER_ONE}\n\n# 둘째 장\n\n친구가 사는 곳.\n"


def make_run_json(run_id, settings):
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
    store.write_terms(term_list(("하늘", "a man")))
    activate_for_whole_book(path, store.run_id)
    return path


def answering(choice_for):
    """A fake model answering every item of a request with `choice_for(kind_is_term)`."""

    def reply(system, messages):
        user = messages[0]["content"]
        labels = re.findall(r"Item (I\d+)\. Choices: A = (the story's)?", user)
        answers = [answer(label, choice_for(bool(term))) for label, term in labels]
        return json.dumps({"answers": answers}, ensure_ascii=False)

    return FakeProvider("fake/model", fn=reply)


def ask_batches(book, base, provider, steps):
    """The records of the batches of steps `steps` of the book's active run, each asked once."""
    store = RunStore(glossary_dir(book) / "20260101-000000-test")
    chosen = [step for step in book_steps(BOOK) if step.number in steps]
    batches = pending_batches(chosen, store.terms(), base, set())
    asking = (provider, Budget(None), None, base.lexicon.is_word)
    log = CallLog(store.directory)
    return [
        run_batch(batch, *asking, None, log, f"batch-{batch.index}") for batch in batches
    ], store


def test_batches_hold_every_request_and_the_decisions(book, base, monkeypatch):
    monkeypatch.setattr(ambiguity_run, "BATCH_SIZE", 2)
    records, _ = ask_batches(book, base, answering(lambda is_term: "B"), {1})
    # step 1 has 3 ㄹ items and a homograph (+ none from the title): 4 items, 2 batches of 2
    assert [(r["step"], r["batch"], len(r["items"])) for r in records] == [(1, 1, 2), (1, 2, 2)]
    assert all(r["prompt_version"] == AMBIGUITY_PROMPT_VERSION for r in records)
    attempt = records[0]["attempts"][0]
    assert attempt["system"] == SYSTEM_PROMPT and attempt["request"].startswith("Item I1.")
    for key in ("reply", "reasoning", "provider", "latency_ms", "cost_usd", "finish_reason"):
        assert key in attempt
    assert records[0]["items"][0]["id"] == "I1" and records[0]["items"][0]["kind"] in (
        KIND_RIEUL,
        KIND_HOMOGRAPH,
    )
    accepted = [item for r in records for item in r["accepted"]]
    assert [item["kind"] for item in accepted] == ["word", "word", "word", "term"]
    assert accepted[-1]["use"] == "word"  # B for the homograph: the ordinary word


def test_batches_with_a_record_are_not_asked_again(book, base):
    store = RunStore(glossary_dir(book) / "20260101-000000-test")
    steps = book_steps(BOOK)
    assert [
        (b.step.number, b.index) for b in pending_batches(steps, store.terms(), base, set())
    ] == [
        (1, 1),
        (2, 1),
    ]
    (left,) = pending_batches(steps, store.terms(), base, {(1, 1)})
    assert (left.step.number, left.index) == (2, 1)


def test_a_cut_off_batch_is_retried_once_then_marked_failed(book, base):
    cut = Completion("{}", "m", stop_reason="length")
    retried = FakeProvider(
        "fake/model", script=[cut, '{"answers": [{"item": "I1", "choice": "A", "lemma": ""}]}']
    )
    (record,), _ = ask_batches(book, base, retried, {2})
    assert record["status"] == "ok" and [a["status"] for a in record["attempts"]] == [
        "cut_off", "ok",
    ]  # fmt: skip
    failed, _ = ask_batches(book, base, FakeProvider("fake/model", script=[cut]), {1})
    assert failed and all(
        r["status"] == "failed" and r["accepted"] == [] and r["unanswered"] == len(r["items"])
        for r in failed
    )


def test_report_has_a_section_for_a_run_that_holds_ambiguity_records(book, base):
    records, store = ask_batches(book, base, answering(lambda is_term: "B"), {1, 2})
    for record in records:
        store.append_ambiguity_record(record)
    report = format_report(store)
    assert "Ambiguity pass of run" in report and "items: rieul x4, homograph x1" in report
    assert "answers: A 0, B 5, neither 0; unanswered 0" in report
    assert "decisions: wrong_reading x4, term word x1" in report
    assert "dropped answers: none" in report and "cut off 0" in report


# --- the stored decisions in the reader view ------------------------------------------------

S_VERB = "친구가 사는 곳."


def ambiguity_record(*accepted):
    """A record with the fields the report and the reader read, holding the accepted items."""
    return {
        "attempts": [],
        "items": [],
        "problems": [],
        "choices": {},
        "unanswered": 0,
        "status": "ok",
        "step": 1,
        "batch": 1,
        "time": "2026-01-01T00:00:00Z",
        "chapter": 0,
        "accepted": list(accepted),
    }


def test_glossary_run_loads_the_ambiguity_decisions_and_the_reader_applies_them(book, base):
    store = RunStore(glossary_dir(book) / "20260101-000000-test")
    without = shown_units(S_VERB, base, GlossaryRun.load(book), 1)
    assert "사다" in [u.resolved.lemma for u in without]
    correction = ReadingCorrection(sentence_key(S_VERB), "사는", "살다")
    store.append_ambiguity_record(ambiguity_record(correction.to_json()))
    glossary = GlossaryRun.load(book)
    assert glossary.decisions.readings == {sentence_key(S_VERB): [correction]}
    lemmas = [u.resolved.lemma for u in shown_units(S_VERB, base, glossary, 1)]
    assert "살다" in lemmas and "사다" not in lemmas


def test_a_stored_word_item_that_is_no_reading_correction_is_refused(book):
    store = RunStore(glossary_dir(book) / "20260101-000000-test")
    correction = ReadingCorrection(sentence_key(S_VERB), "사는", "살다")
    store.append_ambiguity_record(ambiguity_record({**correction.to_json(), "problem": "slang"}))
    with pytest.raises(ValueError, match="not a reading correction"):
        GlossaryRun.load(book)


# --- rewritten books -----------------------------------------------------------------------

SKY = "그가 하늘을 보았다."


@pytest.fixture
def rewritten(tmp_path):
    """A source book whose term 하늘 (also a word) is first listed in its second chapter, and its
    rewrite: one section of each chapter, both saying `SKY`."""
    from leveler.rewrite.run import write_book

    source = tmp_path / "books" / "story" / "book.md"
    source.parent.mkdir(parents=True)
    source.write_text(f"# 첫 장\n\n친구가 책을 샀다.\n\n# 둘째 장\n\n{SKY}\n", encoding="utf-8")
    store = RunStore(glossary_dir(source) / "20260101-000000-test")
    store.create(make_run_json(store.run_id, {"step_characters": 8000}))
    terms = TermList()
    terms.fold([Proposal(KIND_NAME, "하늘", "a man")], 2, 1)
    store.write_terms(terms)
    activate_for_whole_book(source, store.run_id)
    records = [
        {"id": f"ch0{chapter}-s00-x", "title": "장", "level": "at level",
         "lost_facts": 0, "quiz": [], "paragraphs": [SKY]}
        for chapter in (0, 1)
    ]  # fmt: skip
    return write_book(tmp_path / "books", "story", tmp_path / "run", records)


def shown_sky(base, view, step):
    """(lemma, category) of the units of `SKY` as the reader shows them at `step`."""
    return {
        (u.resolved.lemma, u.resolved.unit.category) for u in shown_units(SKY, base, view, step)
    }


def test_a_rewritten_section_reads_the_terms_listed_by_the_end_of_its_source_chapter(
    rewritten, base
):
    view = load_rewrite_glossary(rewritten)
    assert view.step_of_block == {(0, 0): 1, (1, 0): 2}  # sections numbered as their chapters
    assert ("하늘", "content") in shown_sky(base, view, 1)  # not listed yet: the word
    assert ("하늘", "proper") in shown_sky(base, view, 2)
    assert source_chapter("ch12-s03-1a2b3c4d") == 12
    with pytest.raises(ValueError, match="not a section id"):
        source_chapter("s0")


GATE = "도윤이 오래된 성문 앞에 혼자 서 있었다."
KEY = "도윤이 열쇠를 훔쳤다."
AWAY = "도윤이 달아났다."


def retold_with_descriptions(tmp_path, section_ids: list[str]) -> GlossaryRun:
    """The view of a retold book of three sections, one of each paragraph of its source's one
    chapter. The source's list was made in two steps, the title and `GATE`, then `KEY` and
    `AWAY`, and described 도윤 after each."""
    from leveler.rewrite.run import write_book

    source = tmp_path / "books" / "story" / "book.md"
    source.parent.mkdir(parents=True)
    source.write_text(f"# 첫 장\n\n{GATE}\n\n{KEY}\n\n{AWAY}\n", encoding="utf-8")
    store = RunStore(glossary_dir(source) / "20260101-000000-test")
    store.create(make_run_json(store.run_id, {"step_characters": 30}))
    listed = Proposal(KIND_NAME, "도윤", "a boy at the gate")
    update = Proposal(KIND_UPDATE, "도윤", "the boy who got away with the key")
    terms = TermList()
    terms.fold([listed], 1, 0)
    terms.fold([update], 2, 0)
    store.write_terms(terms)
    store.append({"step": 1, "accepted": [listed.to_json()]})
    store.append({"step": 2, "accepted": [update.to_json()]})
    activate_for_whole_book(source, store.run_id)
    assert GlossaryRun.load(source).step_of_block == {(0, 0): 1, (0, 1): 2, (0, 2): 2}
    records = [
        {"id": identifier, "title": "장", "level": "at level", "lost_facts": 0, "quiz": [],
         "paragraphs": [f"도윤이 {number}번 문을 보았다."]}
        for number, identifier in enumerate(section_ids, 1)
    ]  # fmt: skip
    return load_rewrite_glossary(write_book(tmp_path / "books", "story", tmp_path / "run", records))


def described(base, view: GlossaryRun, section: int) -> list[tuple[str, str | None]]:
    """(category, description) of 도윤 in the paragraph of retold section `section` (from 1)."""
    text = f"도윤이 {section}번 문을 보았다."
    return [
        (unit.resolved.unit.category, unit.description)
        for unit in shown_units(text, base, view, view.step_of_text[text])
        if unit.term == "도윤"
    ]


def test_a_retold_section_shows_what_the_list_said_by_the_end_of_its_own_source_part(
    tmp_path, base
):
    from leveler.books.rewritten import section_id

    ids = [section_id(0, number, text) for number, text in enumerate((GATE, KEY, AWAY), 1)]
    view = retold_with_descriptions(tmp_path, ids)
    # he is a name in every section (the terms are those listed by the end of the chapter) ...
    assert set(view.step_of_text.values()) == {2}
    assert described(base, view, 1) == [("proper", "a boy at the gate")]
    # ... but the second section does not show what was written with the third's text in view
    assert described(base, view, 2) == [("proper", "a boy at the gate")]
    assert described(base, view, 3) == [("proper", "the boy who got away with the key")]


def test_a_retold_section_whose_source_part_is_not_found_shows_what_was_said_before_its_chapter(
    tmp_path, base
):
    from leveler.books.rewritten import section_id

    # the first section's id is of another text than the source has: its part is not found, and
    # nor is that of the sections after it in the chapter, which start where it ends
    ids = ["ch00-s01-00000000", section_id(0, 2, KEY), section_id(0, 3, AWAY)]
    view = retold_with_descriptions(tmp_path, ids)
    assert [described(base, view, section) for section in (1, 2, 3)] == [[("proper", None)]] * 3


def test_the_rewrite_ambiguity_pass_asks_each_section_once_and_the_reader_applies_it(
    rewritten, base
):
    provider = answering(lambda is_term: "B")
    request = RewriteAmbiguityRequest(book_path=rewritten, model="fake/model")
    outcome = run_rewrite_ambiguity_pass(request, base, provider, progress=lambda m: None)
    assert (outcome.source_run, outcome.batches_done, outcome.failed_batches) == (
        "20260101-000000-test", 1, [],
    )  # fmt: skip
    first = outcome.without_batches
    records = own_ambiguity_records(rewritten)
    # the first section is not asked about 하늘: its chapter has not listed the term yet
    assert len(first) == 1 and first != ["ch01-s00-x"]  # nothing in it to ask
    assert [(r["section"], r["step"], [i["kind"] for i in r["items"]]) for r in records] == [
        ("ch01-s00-x", 2, [KIND_HOMOGRAPH])
    ]
    assert ("하늘", "content") in shown_sky(
        base, load_rewrite_glossary(rewritten), 2
    )  # B: the word

    again = answering(lambda is_term: "B")
    outcome = run_rewrite_ambiguity_pass(request, base, again, progress=lambda m: None)
    assert (outcome.batches_done, outcome.without_batches) == (0, first)
    assert again.calls == []

    # records made with another source run are not this run's: not applied, asked again
    runs = glossary_dir(rewritten.parent.parent / "story" / "book.md")
    other = RunStore(runs / "20260101-000000-new")
    other.create(make_run_json(other.run_id, {"step_characters": 8000}))
    other.write_terms(RunStore(runs / "20260101-000000-test").terms())
    activate_for_whole_book(rewritten.parent.parent / "story" / "book.md", other.run_id)
    assert own_ambiguity_records(rewritten) == []
    assert ("하늘", "proper") in shown_sky(base, load_rewrite_glossary(rewritten), 2)


def test_the_rewrite_pass_sends_effort_thinking_and_schema_and_costs_an_anthropic_reply(
    rewritten, base
):
    reply = json.dumps({"answers": [answer("I1", "B")]})
    usage = {"input_tokens": 1000, "output_tokens": 500, "cache_read_input_tokens": 200}
    provider = FakeProvider(
        script=[Completion(reply, "claude-haiku-5-5", "end_turn", usage)], model="claude-haiku-5-5"
    )
    request = RewriteAmbiguityRequest(
        rewritten,
        AMBIGUITY_DEFAULT.model,
        asdict(AMBIGUITY_DEFAULT),
        params=call_params(AMBIGUITY_DEFAULT, AMBIGUITY_SCHEMA),
    )
    outcome = run_rewrite_ambiguity_pass(request, base, provider, progress=lambda m: None)
    assert provider.params == [
        {"max_tokens": 16_000, "effort": "high", "thinking": True, "schema": AMBIGUITY_SCHEMA}
    ]
    expected = (1000 * 0.10 + 500 * 0.50 + 200 * 0.01) / 1e6  # Haiku 5.5 prices, per million
    assert outcome.spent == pytest.approx(expected)
    (record,) = own_ambiguity_records(rewritten)
    assert record["settings"] == {
        "provider": "anthropic",
        "model": "claude-haiku-5-5",
        "effort": "high",
        "thinking": True,
        "max_tokens": 16_000,
    }
    (attempt,) = record["attempts"]
    assert attempt["cost_usd"] == pytest.approx(expected)
    assert attempt["finish_reason"] == "end_turn" and attempt["provider"] is None


def run_rewrite_ambiguity_cli(rewritten, lexicon_path, tmp_path, monkeypatch, *role_options):
    """`leveler rewrite ambiguity` on the rewritten book with a fake in place of every
    provider; returns the (provider, model) pairs it was asked to build and the fake."""
    from leveler.data_format import DATA_FORMAT_VERSION

    (tmp_path / "FORMAT_VERSION").write_text(f"{DATA_FORMAT_VERSION}\n", encoding="utf-8")
    fake = FakeProvider(script=[json.dumps({"answers": [answer("I1", "B")]})])
    # `make_provider` is looked up when a provider is made, so the fake is in place whichever
    # module imported `provider_for` first, and gone again after the test
    asked = use_provider(monkeypatch, fake)
    main(
        ["rewrite", "ambiguity", "story-rewrite", "--max-cost", "0.1", "--chapter", "1",
         "--private-repo", str(tmp_path), "--lexicon", str(lexicon_path),
         "--observations", str(tmp_path / "observations.jsonl"),
         "--facts", str(tmp_path / "facts.json"), "--cache-dir", str(tmp_path / "cache"),
         *role_options]
    )  # fmt: skip
    return asked, fake


def test_cli_rewrite_ambiguity_defaults_to_haiku_with_the_schema(
    rewritten, lexicon_path, tmp_path, monkeypatch, capsys
):
    asked, fake = run_rewrite_ambiguity_cli(rewritten, lexicon_path, tmp_path, monkeypatch)
    assert asked == [("anthropic", "claude-haiku-5-5")]
    assert (AMBIGUITY_DEFAULT.provider, AMBIGUITY_DEFAULT.model) == asked[0]
    (params,) = fake.params
    params.pop("batch_slot")  # it goes on with paid work: a batch left waiting is collected
    assert params == call_params(AMBIGUITY_DEFAULT, AMBIGUITY_SCHEMA)
    assert "1 batches recorded, 0 sections with nothing to ask, 0 failed" in capsys.readouterr().out
    (record,) = own_ambiguity_records(rewritten)
    assert record["settings"] == asdict(AMBIGUITY_DEFAULT)


def test_cli_rewrite_ambiguity_role_options_change_the_endpoint(
    rewritten, lexicon_path, tmp_path, monkeypatch
):
    asked, _ = run_rewrite_ambiguity_cli(
        rewritten, lexicon_path, tmp_path, monkeypatch,
        "--role", "ambiguity.provider=openrouter", "--role", "ambiguity.model=vendor/some-model",
        "--role", "ambiguity.effort=medium",
    )  # fmt: skip
    assert asked == [("openrouter", "vendor/some-model")]
    (record,) = own_ambiguity_records(rewritten)
    assert record["settings"] == asdict(
        replace(
            AMBIGUITY_DEFAULT, provider="openrouter", model="vendor/some-model", effort="medium"
        )
    )
    with pytest.raises(SystemExit, match="unknown role"):
        run_rewrite_ambiguity_cli(
            rewritten, lexicon_path, tmp_path, monkeypatch, "--role", "rewriter.model=x"
        )


def test_the_default_role_settings_build_the_anthropic_provider(monkeypatch):
    pytest.importorskip("anthropic")  # an optional extra (`uv sync --extra anthropic`)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    anthropic_provider = provider_for(AMBIGUITY_DEFAULT)
    assert isinstance(anthropic_provider, AnthropicProvider)
    assert anthropic_provider.model == "claude-haiku-5-5"


def test_openrouter_role_settings_send_the_same_schema_and_effort():
    other = provider_for(replace(AMBIGUITY_DEFAULT, provider="openrouter", model="vendor/m"))
    assert isinstance(other, OpenAICompatibleProvider) and other.name == "openrouter"
    body = other.request_body("system", [], **call_params(AMBIGUITY_DEFAULT, AMBIGUITY_SCHEMA))
    assert body["response_format"]["json_schema"]["schema"] == AMBIGUITY_SCHEMA
    assert body["reasoning"] == {"effort": "high"} and body["max_tokens"] == 16_000
