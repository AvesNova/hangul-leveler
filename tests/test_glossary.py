"""The book glossary (docs/glossary.md): patch log and visibility, the annotation framework,
and the names task end to end on the stress story with a scripted fake model."""

import json
import re

import pytest

from conftest import DATA
from leveler.books.annotation.keys import compare_echo, item_of_occurrence, occurrence_key
from leveler.books.annotation.reply import (
    AddedCheck,
    ItemCheck,
    SentItem,
    check_reply,
    merge_repair,
    parse_json_object,
    repair_message,
)
from leveler.books.annotation.run import Budget, Pass, Prices, call_with_retries, run_steps
from leveler.books.annotation.steps import TITLE_BLOCK, book_steps, cut_paragraph
from leveler.books.annotation.store import RunStore
from leveler.books.glossary.build import GlossaryBuilder, GlossaryRequest, ResumeRefused
from leveler.books.glossary.entries import Entry, Glossary
from leveler.books.glossary.prompt import (
    EXAMPLES,
    PromptItem,
    PromptOccurrence,
    names_system_prompt,
    quote_around,
    user_message,
    words_system_prompt,
)
from leveler.books.glossary.task import NamesSettings, NamesTask, WordsTask
from leveler.books.glossary.validate import spelling_is_matched
from leveler.rewrite.providers import Completion, FakeProvider, ProviderError
from leveler.text.resolver import Resolver

STRESS = DATA / "glossary_stress"
STORY = (STRESS / "story.md").read_text(encoding="utf-8")
INITIAL = json.loads((STRESS / "glossary_before.json").read_text(encoding="utf-8"))["entries"]
HELLO = [{"role": "user", "content": "hi"}]
_ITEM = re.compile(r"^([KN]\d+)\. (.+?)(?: \| | \(x)", re.M)


@pytest.fixture(scope="module")
def resolver(analyser, lexicon):
    return Resolver(analyser, lexicon)


@pytest.fixture(scope="module")
def steps():
    return book_steps(STORY)


def _task(resolver, occurrences="markers"):
    return NamesTask(resolver, NamesSettings(occurrences), INITIAL)


# --- scripted model ----------------------------------------------------------------------


def items_of(message: str) -> dict[str, str]:
    """term -> key of the known and new lines of a user message."""
    head = message.split("\nPassage:\n", 1)[0]
    return {term: key for key, term in _ITEM.findall(head)}


def marks_of(message: str, key: str) -> list[str]:
    """The occurrence keys of an item, in order."""
    return re.findall(r"\{(" + key + r"\.\d+)\}", message)


def answer(message: str, overrides=None, added=(), skip=()) -> str:
    """A reply: every known term "same", every new candidate "unsure", unless overridden
    (term -> fields, or a function of the item key returning fields); `skip` leaves terms
    out."""
    overrides = overrides or {}
    reply = {"known": [], "new": [], "added": list(added)}
    for term, key in items_of(message).items():
        if term in skip:
            continue
        fields = overrides.get(term)
        if callable(fields):
            fields = fields(key)
        if fields is None:
            fields = {"verdict": "same"} if key.startswith("K") else {"type": "unsure"}
        reply["known" if key.startswith("K") else "new"].append(
            {"key": key, "term": term, **fields}
        )
    return json.dumps(reply, ensure_ascii=False)


def mark_after(message: str, prefix: str, suffix: str = "") -> str:
    """The occurrence key marked right after `prefix` (and before `suffix`) in the passage."""
    pattern = re.escape(prefix) + r"\{([KN]\d+\.\d+)\}" + re.escape(suffix)
    return re.search(pattern, message).group(1)


def step_of(message: str) -> int:
    return int(message.split("\nPassage:\n", 1)[1][0])  # the title line starts with the chapter


def listed(words=(), known=()) -> str:
    """A words-pass reply."""
    return json.dumps({"words": list(words), "known": list(known)}, ensure_ascii=False)


def scripted(per_step, words=None):
    """A fake model: `per_step[n](messages)` answers step n's names pass and `words[n]` its
    words pass (the story has one step per chapter); by default names are "same"/"unsure" and
    no word is listed."""
    words = words or {}

    def reply(system, messages):
        step = step_of(messages[0]["content"])
        if system == words_system_prompt():
            handler = words.get(step)
            return handler(messages) if handler else listed()
        handler = per_step.get(step)
        return handler(messages) if handler else answer(messages[0]["content"])

    return reply


def run_story(tmp_path, resolver, steps, per_step, occurrences="markers", budget=None, words=None):
    store = RunStore(tmp_path / "run")
    store.create({"run_id": "run"})
    provider = FakeProvider("scripted", fn=scripted(per_step, words))
    passes = [
        Pass(_task(resolver, occurrences), provider, {}, {}),
        Pass(WordsTask(resolver, INITIAL), provider, {}, {}),
    ]
    run_steps(store, steps, passes, budget or Budget(None))
    records = store.records()
    return records, Glossary.fold(records, INITIAL), provider


def names_part(record: dict) -> dict:
    return record["passes"]["names"]


def words_part(record: dict) -> dict:
    return record["passes"]["words"]


def accepted(record, section, term):
    """An accepted item: `words` from the words pass, other sections from the names pass."""
    part = words_part(record) if section == "words" else names_part(record)
    return next(i for i in part["accepted"][section] if i["term"] == term)


# --- 1. patch log, visibility, fold order ------------------------------------------------


def test_description_lags_one_step_and_other_fields_do_not():
    glossary = Glossary()
    glossary.patch("하늘", 3, {"type": "name", "confidence": 0.9, "description": "A man."})
    assert "하늘" not in glossary.as_of(2).entries
    assert glossary.as_of(3).entries["하늘"] == {"type": "name", "confidence": 0.9}
    assert glossary.as_of(4).entries["하늘"]["description"] == "A man."
    glossary.patch("하늘", 5, {"description": "The owner's nephew."})
    assert glossary.as_of(5).entries["하늘"]["description"] == "A man."
    assert glossary.as_of(6).entries["하늘"]["description"] == "The owner's nephew."
    assert [p.get("description") for p in glossary.entries["하늘"].patches] == [
        "A man.",
        "The owner's nephew.",
    ]  # old descriptions stay in the log


def test_null_deletes_a_field():
    entry = Entry("애기", [{"step": 4, "type": "real_word", "lemma": "아기", "register": "casual"}])
    entry.patches.append({"step": 19, "register": None})
    assert entry.fields(18)["register"] == "casual"
    assert "register" not in entry.fields(19) and entry.fields(19)["lemma"] == "아기"


def test_type_change_without_required_fields_is_dropped_and_logged():
    glossary = Glossary()
    glossary.patch("등불", 1, {"type": "real_word", "confidence": 0.9})
    assert not glossary.patch("등불", 2, {"type": "invented_term", "confidence": 0.8})
    assert glossary.entries["등불"].fields()["type"] == "real_word"
    assert "lacks gloss, description" in glossary.log[0]
    assert glossary.patch(
        "등불",
        2,
        {
            "type": "invented_term",
            "confidence": 0.8,
            "gloss": "head keeper",
            "description": "Title of the senior night keeper.",
        },
    )
    assert glossary.entries["등불"].type_changes() == 1


def test_fold_order_known_then_new_then_added():
    record = {
        "step": 1,
        "chapter": 0,
        "known": [{"key": "K1", "term": "솔미", "written": ["솔미"]}],
        "candidates": [{"key": "N1", "term": "꿈병", "written": ["꿈병"]}],
        "accepted": {
            "known": [
                {
                    "key": "K1",
                    "term": "솔미",
                    "verdict": "update",
                    "patch": {"description": "Works at the bottle shop."},
                }
            ],
            "new": [
                {
                    "key": "N1",
                    "term": "꿈병",
                    "type": "invented_term",
                    "confidence": 0.7,
                    "gloss": "dream bottle",
                    "description": "Bottles of dreams.",
                }
            ],
            "added": [
                {
                    "term": "꿈병",
                    "type": "name",
                    "confidence": 0.5,
                    "description": "x",
                    "occurrences": [],
                }
            ],
        },
    }
    glossary = Glossary.fold([record], INITIAL)
    assert glossary.entries["솔미"].fields()["description"] == "Works at the bottle shop."
    assert [p.get("type") for p in glossary.entries["꿈병"].patches] == ["invented_term", "name"]
    assert glossary.term_set(1) == {"솔미", "밤지기"}
    assert glossary.term_set(2) == {"솔미", "밤지기", "꿈병"}


# --- 2. steps, keys, reply checks --------------------------------------------------------


def test_steps_cut_at_paragraphs_and_long_paragraphs_at_sentence_ends():
    steps = book_steps(STORY)
    assert [s.chapter for s in steps] == [0, 1, 2]
    assert steps[0].pieces[0].block == TITLE_BLOCK and steps[0].text.startswith("1장 ")
    small = book_steps(STORY, step_characters=300)
    assert len(small) > 3 and all(s.characters <= 300 + 20 for s in small)
    assert {p.block for s in small for p in s.pieces if s.chapter == 0} == {
        p.block for p in steps[0].pieces
    }
    parts = cut_paragraph("가나다. 라마바. 사아자.", 8)
    assert [part for _, part in parts] == ["가나다. ", "라마바. ", "사아자."]
    assert cut_paragraph("가" * 25, 10)[1] == (10, "가" * 10)
    step = steps[0]
    start = step.text.index("솔미는 아침")
    assert step.locate(start, start + 2)[1:] == (0, 2)


def test_keys_and_echoes():
    assert occurrence_key("N1", 1) == "N1.2" and item_of_occurrence("N12.3") == "N12"
    assert item_of_occurrence("N1") is None
    assert compare_echo("솔미", "솔미") == "equal"
    assert compare_echo("은빛고래  상회", "은빛고래 상회") == "whitespace"
    assert compare_echo("솔이", "솔미") == "different"


def _sent():
    return [
        SentItem("K1", "솔미", "known"),
        SentItem("N1", "하늘", "new"),
        SentItem("N2", "애기", "new"),
    ]


def _accept_all(sent, raw):
    if raw.get("bad"):
        return ItemCheck(None, [f"{sent.key}: bad"])
    return ItemCheck({"key": sent.key, "term": sent.term, "value": raw.get("value")})


def _no_added(raw):
    return AddedCheck(None, raw.get("term", "?"), ask_again=True)


def test_reply_keys_echoes_duplicates_and_partial_acceptance():
    assert parse_json_object('```json\n{"known": []}\n```') == {"known": []}
    assert parse_json_object("not json") is None and parse_json_object("[1]") is None
    reply = {
        "known": [{"key": "K1", "term": "솔미", "value": 1}],
        "new": [
            {"key": "N1", "term": "하늘", "bad": True},
            {"key": "N1", "term": "하늘", "value": 2},  # first valid answer is kept
            {"key": "N1", "term": "하늘", "value": 3},
            {"key": "N9", "term": "?"},
        ],
    }
    check = check_reply(json.dumps(reply), _sent(), _accept_all, {"added": _no_added})
    assert check.accepted["K1"]["value"] == 1 and check.accepted["N1"]["value"] == 2
    assert check.retry_keys == ["N2"]
    assert any("unknown key 'N9'" in p for p in check.problems)
    assert any("N2 (애기) has no answer" in p for p in check.problems)


def test_a_swapped_echo_drops_both_items():
    reply = {
        "known": [{"key": "K1", "term": "솔미"}],
        "new": [{"key": "N1", "term": "애기"}, {"key": "N2", "term": "하늘"}],
    }
    check = check_reply(json.dumps(reply), _sent(), _accept_all, {"added": _no_added})
    assert set(check.accepted) == {"K1"} and check.retry_keys == ["N1", "N2"]
    assert {m["key"] for m in check.misaligned} == {"N1", "N2"}
    assert check.misaligned[0]["swapped_with"] == "N2"


def test_repair_never_overwrites_a_valid_answer():
    first = check_reply(
        json.dumps(
            {
                "known": [{"key": "K1", "term": "솔미", "value": "first"}],
                "new": [{"key": "N1", "term": "하늘", "bad": True}],
            }
        ),
        _sent(),
        _accept_all,
        {"added": _no_added},
    )
    message = repair_message(first, {i.key: i.term for i in _sent()})
    assert "Answer again only for these keys: N1 (하늘), N2 (애기)" in message
    repair = check_reply(
        json.dumps(
            {
                "known": [{"key": "K1", "term": "솔미", "value": "changed"}],
                "new": [{"key": "N1", "term": "하늘", "value": "repaired"}],
            }
        ),
        _sent(),
        _accept_all,
        {"added": _no_added},
    )
    merged = merge_repair(first, repair)
    assert merged.accepted["K1"]["value"] == "first"
    assert merged.accepted["N1"]["value"] == "repaired"
    assert merged.retry_keys == ["N2"]


def test_network_failures_are_retried_with_backoff():
    calls, pauses = [], []

    def flaky(system, messages):
        calls.append(1)
        if len(calls) < 3:
            raise ProviderError("HTTP 429: slow down", retryable=True, status=429)
        return "{}"

    completion, errors, _ = call_with_retries(FakeProvider(fn=flaky), "s", HELLO, {}, pauses.append)
    assert completion.text == "{}" and len(errors) == 2 and pauses == [2.0, 4.0]

    def broken(system, messages):
        raise ProviderError("HTTP 400: bad request", retryable=False, status=400)

    with pytest.raises(ProviderError):
        call_with_retries(FakeProvider(fn=broken), "s", HELLO, {}, pauses.append)


# --- 3. the names task on the stress story -----------------------------------------------


def test_prompt_has_the_rules_the_examples_and_both_variants():
    markers, quotes = names_system_prompt("markers"), names_system_prompt("quotes")
    assert markers.startswith("You are building a glossary") and "<EXAMPLES>" not in markers
    assert "marked like 하늘{N1.2}" in markers and "marked like" not in quotes
    assert "Under each term that occurs more than once" in quotes
    assert EXAMPLES in markers
    for word in ("젤", "금새", "몇일", "갈께"):
        assert word not in STORY  # invented, not from any book


def test_example_corrections_pass_the_checks(resolver, lexicon):
    for lemma in ("제일", "가다"):
        assert lexicon.has_lemma(lemma)
    for spelling in ("금세", "며칠", "갈게"):
        assert spelling_is_matched(spelling, resolver)


def test_user_message_markers_and_quotes():
    text = "하늘이 왔다. 창밖의 하늘은 맑았다."
    second = text.index("하늘은")
    item = PromptItem(
        "N1",
        "하늘",
        "(x2)",
        (PromptOccurrence("N1.1", 0, 2), PromptOccurrence("N1.2", second, second + 2)),
    )
    marked = user_message(text, [], [item], "markers")
    assert "Known terms in this passage:\n(none)\n\nNew candidates:\nN1. 하늘 (x2)\n" in marked
    assert marked.endswith("Passage:\n하늘{N1.1}이 왔다. 창밖의 하늘{N1.2}은 맑았다.")
    quoted = user_message(text, [], [item], "quotes")
    assert "   N1.2: 창밖의 하늘은 맑았다." in quoted and quoted.endswith("Passage:\n" + text)
    assert quote_around("가" * 40 + "하늘" + "나" * 40, 40, 42) == "가" * 15 + "하늘" + "나" * 15


def test_first_step_sends_known_terms_and_candidates(resolver, steps):
    prepared = _task(resolver).prepare(steps[0], [])
    keys = items_of(prepared.user_message)
    assert keys["솔미"] == "K1" and keys["밤지기"] == "K2" and keys["갸우뚱"] == "K3"
    assert prepared.record["term_set"] == ["밤지기", "솔미"]
    솔미 = next(k for k in prepared.record["known"] if k["term"] == "솔미")
    assert len(솔미["occurrences"]) == 6  # one unit everywhere, thanks to the term set
    assert 솔미["line"] == "솔미 | name | description: Young woman who works at a shop."
    assert "솔미{K1.1}는 아침" in prepared.user_message
    assert "김밥천국" in {c["term"] for c in prepared.record["candidates"]}
    terms = set(keys)
    assert not {"하늘", "하늘색", "애기"} & terms  # common or matched: never candidates


def test_split_name_is_added_then_known_on_the_next_step(tmp_path, resolver, steps):
    shop = {
        "term": "은빛고래 상회",
        "type": "name",
        "confidence": 0.9,
        "description": "A shop that sells dreams in bottles.",
    }
    records, glossary, _ = run_story(
        tmp_path, resolver, steps, {1: lambda m: answer(m[0]["content"], added=[shop])}
    )
    added = accepted(records[0], "added", "은빛고래 상회")
    assert len(added["occurrences"]) == 2  # the title and the first paragraph
    assert names_part(records[0])["terms_added"] == ["은빛고래 상회"]
    assert "은빛고래 상회" in names_part(records[1])["term_set"]
    assert "은빛고래 상회" in {k["term"] for k in names_part(records[1])["known"]}
    assert not {"은빛", "고래"} & {c["term"] for c in names_part(records[1])["candidates"]}
    assert glossary.as_of(1).entries["은빛고래 상회"]["type"] == "name"
    assert "description" not in glossary.as_of(1).entries["은빛고래 상회"]
    assert glossary.as_of(2).entries["은빛고래 상회"]["description"].startswith("A shop")


def test_aegi_with_two_corrections_in_one_step(tmp_path, resolver, steps):
    baby = {
        "word": "애기를",
        "type": "real_word",
        "confidence": 0.9,
        "lemma": "아기",
        "register": "casual",
        "exceptions": [
            {
                "quote": "무슨 애기 했는지",
                "type": "real_word",
                "confidence": 0.9,
                "lemma": "얘기",
                "spelling": "얘기",
            }
        ],
    }
    records, glossary, _ = run_story(
        tmp_path, resolver, steps, {}, words={1: lambda m: listed([baby])}
    )
    item = accepted(records[0], "words", "아기")
    assert item["word"] == "애기를" and item["exceptions"][0]["lemma"] == "얘기"
    entry = glossary.entries["아기"]
    assert entry.keyed_by_lemma and set(entry.written) == {"애기"}  # the stem
    assert entry.fields() == {
        "type": "real_word",
        "confidence": 0.9,
        "lemma": "아기",
        "register": "casual",
    }
    readings = {(r["word"], r["lemma"]) for r in glossary.readings}
    # every word with the stem 애기 reads as 아기, except the one the quote exception corrects
    assert readings == {
        ("애기를", "아기"),
        ("애기는", "아기"),
        ("애기가", "아기"),
        ("애기", "얘기"),
    }
    assert {r["source"] for r in glossary.readings} == {"word", "stem", "exception"}
    assert all(r["kind"] in ("relemma", "agrees", "merge") for r in glossary.readings)
    exception = next(a for a in glossary.annotations if a["source"] == "exception")
    assert exception["spelling"] == "얘기" and exception["term"] == "아기"


def test_sea_and_girl_in_one_step_and_sky_blue_is_never_the_name(tmp_path, resolver, steps):
    haneul = {
        "term": "하늘",
        "type": "name",
        "confidence": 0.9,
        "description": "A tall, quiet man learning the night work.",
        "exceptions": [{"quote": "비구름 사이로 하늘이", "type": "real_word", "confidence": 0.95}],
    }

    def girl_and_sea(messages):
        # 바다 is a candidate here (Kiwi tags it NNP); the sea uses are exceptions by key
        message = messages[0]["content"]
        sea = [mark_after(message, "멀리 바다"), mark_after(message, "는 바다", "를 좋아")]
        exceptions = [{"key": key, "type": "real_word", "confidence": 0.95} for key in sea]
        girl = {
            "type": "name",
            "confidence": 0.95,
            "description": "A girl of ten.",
            "exceptions": exceptions,
        }
        return answer(message, {"바다": girl})

    records, glossary, _ = run_story(
        tmp_path,
        resolver,
        steps,
        {2: lambda m: answer(m[0]["content"], added=[haneul]), 3: girl_and_sea},
    )
    sky = [a for a in glossary.annotations if a["term"] == "하늘" and a["source"] == "exception"]
    assert len(sky) == 1 and sky[0]["type"] == "real_word"
    sea = [a for a in glossary.annotations if a["term"] == "바다" and a["type"] == "real_word"]
    assert [a["source"] for a in sea] == ["exception", "exception"]
    assert glossary.entries["바다"].fields()["type"] == "name"  # every other use is the girl
    blocks = {p.block: p.text for p in steps[2].pieces}
    before = {blocks[a["block"]][a["start"] - 3 : a["start"]] for a in sea}
    assert before == {"멀리 ", "다는 "} and all(
        blocks[a["block"]][a["start"] : a["end"]] == "바다" for a in sea
    )
    third = names_part(records[2])
    text = steps[2].text
    haneul_known = next(k for k in third["known"] if k["term"] == "하늘")
    starts = [o["start"] for o in haneul_known["occurrences"]]
    blocks = {o["block"] for o in haneul_known["occurrences"]}
    assert TITLE_BLOCK not in blocks  # 3장 하늘색 편지: 하늘색 is not 하늘
    assert text.count("하늘색") == 2 and len(starts) == text.count("하늘") - 2


def test_king_badne_is_merged_and_dwaetda_is_left_as_kiwi_read_it(tmp_path, resolver, steps):
    typo = {
        "word": "됬다",
        "type": "real_word",
        "confidence": 0.9,
        "lemma": "되다",
        "spelling": "됐다",
    }
    slang = {
        "word": "킹받네",
        "type": "real_word",
        "confidence": 0.9,
        "lemma": "킹받다",
        "register": "slang",
        "gloss": "infuriating",
    }
    records, glossary, _ = run_story(
        tmp_path,
        resolver,
        steps,
        {},
        words={
            1: lambda m: listed([typo]),
            3: lambda m: listed([slang]),
        },
    )
    readings = {r["word"]: r for r in glossary.readings}
    assert readings["됬다"]["kind"] == "agrees" and readings["됬다"]["spelling"] == "됐다"
    king = readings["킹받네"]
    assert king["kind"] == "merge" and king["kiwi_lemmas"][0] == "킹"
    block_text = steps[2].text  # the merged span runs from 킹 to the end of 받
    assert "킹받" in block_text
    assert king["unit_end"] - king["unit_start"] == 2
    entry = glossary.entries["킹받다"]
    assert entry.fields()["gloss"] == "infuriating" and entry.keyed_by_lemma
    assert accepted(records[2], "words", "킹받다")["lemma_not_in_dictionary"]


def test_a_known_lemma_entry_is_found_by_its_written_form(tmp_path, resolver):
    story = "# 1장\n\n아, 킹받네. 정말이야.\n\n# 2장\n\n또 킹받네."
    steps = book_steps(story)
    slang = {
        "word": "킹받네",
        "type": "real_word",
        "confidence": 0.9,
        "lemma": "킹받다",
        "register": "slang",
        "gloss": "infuriating",
    }

    def reply(system, messages):
        first = "1장" in messages[0]["content"].split("Passage:\n")[1].split("\n")[0]
        if system == words_system_prompt():
            return listed([slang] if first else [])
        return answer(messages[0]["content"])

    store = RunStore(tmp_path / "r")
    store.create({})
    provider = FakeProvider(fn=reply)
    passes = [Pass(_task(resolver), provider, {}, {}), Pass(WordsTask(resolver), provider, {}, {})]
    run_steps(store, steps, passes, Budget(None))
    second = store.records()[1]
    assert [k["term"] for k in names_part(second)["known"]] == ["킹받다"]
    assert names_part(second)["known"][0]["written"] == ["킹받"]
    # the words pass of step 2 lists it as a known word with its reading
    assert words_part(second)["known_words"][0]["word"] == "킹받"
    assert "킹받 → lemma 킹받다 | register slang" in words_part(second)["user_message"]


def test_a_quote_that_matches_twice_is_dropped(tmp_path, resolver, steps):
    haneul = {
        "term": "하늘",
        "type": "name",
        "confidence": 0.9,
        "description": "A man.",
        "exceptions": [{"quote": "하늘 씨", "type": "real_word", "confidence": 0.9}],
    }
    records, glossary, _ = run_story(
        tmp_path, resolver, steps, {2: lambda m: answer(m[0]["content"], added=[haneul])}
    )
    assert not [a for a in glossary.annotations if a["source"] == "exception"]
    assert any(
        d.get("reason", "").startswith("quote occurs") for d in names_part(records[1])["dropped"]
    )


def test_validation_rules_on_new_known_and_added_items(tmp_path, resolver, steps):
    def first(messages):
        message = messages[0]["content"]
        if len(messages) > 1:
            return answer(
                message,
                {
                    "김밥천국": {
                        "type": "name",
                        "confidence": 0.9,
                        "description": "A restaurant chain.",
                    }
                },
            )
        overrides = {
            "솔미": {"verdict": "update", "description": "Young woman who works at a shop."},
            "밤지기": {"verdict": "update", "gloss": None},
            "김밥천국": {"type": "name", "confidence": 0.9},  # no description: repaired
            "피식": {
                "type": "real_word",
                "confidence": 1.5,
                "lemma": "피식피식피식",
                "register": "cute",
                "spelling": "피식",
                "gloss": None,
            },
            "상회": lambda key: {
                "type": "real_word",
                "confidence": 0.8,
                "exceptions": [{"key": "N99.1", "type": "name", "confidence": 0.5}],
            },
            "존": {"type": "name", "confidence": 0.6, "description": " ".join(["word"] * 45)},
            "펜": {"type": "real_word", "confidence": 0.9, "description": " ".join(["long"] * 50)},
        }
        added = [
            {"term": "구름나라", "type": "name", "confidence": 0.9, "description": "x"},
            {"term": "솔미", "type": "name", "confidence": 0.9, "description": "dup"},
            {"term": "무언가", "type": "name"},
            {"word": "존맛이었다", "type": "real_word", "confidence": 0.9, "lemma": "존맛"},
        ]
        return answer(message, overrides, added)

    words = [
        {"word": "할수", "confidence": 0.9, "spelling": "할 수"},
        {"word": "할수없이", "confidence": 0.9, "spelling": "할 수 없이"},
        {"word": "존맛이었다", "confidence": 0.9, "lemma": "존맛"},
    ]
    records, glossary, provider = run_story(
        tmp_path, resolver, steps, {1: first}, words={1: lambda m: listed(words)}
    )
    record = records[0]
    kinds = [a["kind"] for a in names_part(record)["attempts"]]
    assert kinds == ["first", "repair"]
    assert "Answer again only for these keys:" in names_part(record)["attempts"][1]["request"]
    assert "무언가" in names_part(record)["attempts"][1]["request"]
    known = {i["term"]: i for i in names_part(record)["accepted"]["known"]}
    assert known["솔미"]["verdict"] == "same"  # an update that changes nothing
    assert known["밤지기"]["patch"] == {"gloss": None}
    new = {i["term"]: i for i in names_part(record)["accepted"]["new"]}
    assert new["김밥천국"]["description"] == "A restaurant chain."  # from the repair
    pisik = new["피식"]
    assert pisik["confidence"] == 1.5 and pisik["confidence_invalid"]
    assert not {"lemma", "register", "spelling"} & set(pisik)
    assert new["상회"]["exceptions"] == []
    assert new["펜"].get("description") is None  # not a real word's field: dropped
    dropped = {
        (d.get("key"), d.get("field"), d.get("reason")) for d in names_part(record)["dropped"]
    }
    assert ("N" in str(dropped)) and any(r == "not a headword" for _, _, r in dropped)
    assert any(r == "not a register" for _, _, r in dropped)
    assert any(r == "no unit or run of units in the step" for _, _, r in dropped)
    assert any(r == "already a known or new term of this step" for _, _, r in dropped)
    assert any(r == "real words are listed by the words pass" for _, _, r in dropped)
    assert new["존"]["too_long"] == ["description"]  # kept, counted in the report
    words_dropped = {d.get("reason") for d in words_part(record)["dropped"]}
    assert "not a whole word of the step" in words_dropped
    assert "lemma is no headword and there is no gloss" in words_dropped
    assert {i["word"] for i in words_part(record)["accepted"]["words"]} == {"할수없이"}
    # the gloss removal on 밤지기 is legal: invented terms need a gloss, so the fold drops it
    assert glossary.entries["밤지기"].fields()["gloss"] == "night keeper"
    assert any("밤지기" in line for line in glossary.log)


def test_unparseable_and_cut_off_replies_get_one_full_retry(tmp_path, resolver, steps):
    replies = iter(
        [
            Completion('{"known": [', "m", "length", {"input_tokens": 10, "output_tokens": 5}),
            None,  # then a valid answer
        ]
    )

    def first(messages):
        reply = next(replies, None)
        return reply if reply is not None else answer(messages[0]["content"])

    records, _, _ = run_story(tmp_path, resolver, steps, {1: first})
    attempts = names_part(records[0])["attempts"]
    assert [a["kind"] for a in attempts] == ["first", "full_retry"]
    assert attempts[0]["cut_off"] and attempts[0]["finish_reason"] == "length"
    assert records[0]["status"] == "ok"


def test_quotes_variant_lists_occurrences_and_keeps_the_passage(tmp_path, resolver, steps):
    prepared = _task(resolver, "quotes").prepare(steps[0], [])
    assert "{K1.1}" not in prepared.user_message
    assert "   K1.2: " in prepared.user_message
    assert prepared.user_message.endswith(steps[0].text)


def test_step_record_has_everything(tmp_path, resolver, steps):
    usage = {
        "input_tokens": 900,
        "cached_input_tokens": 600,
        "output_tokens": 120,
        "reasoning_tokens": 80,
        "cost_usd": 0.00042,
    }

    def billed(messages):
        return Completion(
            answer(messages[0]["content"]),
            "vendor/model-1017",
            "stop",
            usage,
            "req-1",
            "SomeHost",
            "thinking...",
        )

    records, _, _ = run_story(tmp_path, resolver, steps, {1: billed})
    record = records[0]
    for key in ("step", "chapter", "blocks", "characters", "time", "passes", "status",
                "input_hash"):  # fmt: skip
        assert key in record, key
    assert list(record["passes"]) == ["names", "words"]
    for key in ("task", "prompt_version", "input_hash", "term_set", "terms_added", "candidates",
                "known", "system_prompt", "user_message", "attempts", "accepted", "unanswered",
                "misaligned", "dropped", "status"):  # fmt: skip
        assert key in names_part(record), key
    for key in ("task", "prompt_version", "input_hash", "term_set", "names_listed",
                "known_words", "system_prompt", "user_message", "attempts", "accepted",
                "dropped", "status"):  # fmt: skip
        assert key in words_part(record), key
    assert names_part(record)["prompt_version"] == "glossary-4-names"
    assert words_part(record)["prompt_version"] == "glossary-4-words"
    attempt = names_part(record)["attempts"][0]
    assert attempt["model"] == "vendor/model-1017" and attempt["provider"] == "SomeHost"
    assert attempt["cost_usd"] == 0.00042 and attempt["cost_source"] == "billed"
    assert attempt["cached_input_tokens"] == 600 and attempt["reasoning_tokens"] == 80
    assert attempt["reasoning"] == "thinking..."
    assert record["blocks"] == [0, len(steps[0].pieces) - 2]


# --- runs: resume, re-run, degraded, cost ceiling ----------------------------------------


def _request(tmp_path, **changes):
    book = tmp_path / "story.md"
    if not book.exists():
        book.write_text(STORY, encoding="utf-8")
    fields = dict(
        book_path=book,
        glossary_dir=tmp_path / "glossary",
        provider="fake",
        model="scripted",
        initial_glossary=STRESS / "glossary_before.json",
        activate=True,
    )
    return GlossaryRequest(**{**fields, **changes})


def _builder(request, resolver, fn):
    provider = FakeProvider("scripted", fn=fn)
    return GlossaryBuilder(
        request,
        resolver,
        {"names": provider, "words": provider},
        {"kiwi": "test"},
        log=lambda _: None,
    )


def test_resume_is_refused_when_the_provider_changed(tmp_path, resolver):
    outcomes = _builder(_request(tmp_path), resolver, scripted({})).build()
    run_id = outcomes[-1].run_id
    again = _builder(_request(tmp_path, resume_run=run_id), resolver, scripted({})).build()
    assert again[-1].steps_done == 0  # nothing left to do
    changed = _request(tmp_path, resume_run=run_id, provider_order=["OtherHost"])
    with pytest.raises(ResumeRefused, match="settings"):
        _builder(changed, resolver, scripted({})).build()


def test_failed_steps_are_rerun_once_automatically(tmp_path, resolver):
    calls = {"step 2": 0}

    def flaky_second_step(messages):
        calls["step 2"] += 1
        return "not json" if calls["step 2"] <= 2 else answer(messages[0]["content"])

    outcomes = _builder(_request(tmp_path), resolver, scripted({2: flaky_second_step})).build()
    assert len(outcomes) == 2 and outcomes[0].failed_steps == [2]
    assert outcomes[1].copied_steps == [1] and outcomes[1].failed_steps == []
    rerun = RunStore(tmp_path / "glossary" / outcomes[1].run_id)
    assert rerun.run()["base_run"] == outcomes[0].run_id and rerun.run()["from_step"] == 2
    assert rerun.records()[0]["copied_from"] == outcomes[0].run_id
    assert (tmp_path / "glossary" / "active").read_text().strip() == outcomes[1].run_id
    assert not rerun.run()["outcome"]["degraded"]


def test_still_failing_steps_activate_a_degraded_run(tmp_path, resolver):
    outcomes = _builder(
        _request(tmp_path), resolver, scripted({2: lambda messages: "not json"})
    ).build()
    final = RunStore(tmp_path / "glossary" / outcomes[-1].run_id)
    assert final.run()["outcome"]["degraded"] and outcomes[-1].failed_steps == [2]
    assert (tmp_path / "glossary" / "active").read_text().strip() == final.run_id
    assert "DEGRADED" in final.report_path.read_text()


def test_from_step_copies_matching_records(tmp_path, resolver):
    first = _builder(_request(tmp_path, activate=False), resolver, scripted({})).build()[-1]
    request = _request(tmp_path, base_run=first.run_id, from_step=3, activate=False)
    second = _builder(request, resolver, scripted({})).build()[-1]
    assert second.copied_steps == [1, 2] and second.steps_done == 1


def test_cost_ceiling_stops_before_the_call_that_would_pass_it(tmp_path, resolver):
    def costly(messages):
        return Completion(
            answer(messages[0]["content"]),
            "m",
            "stop",
            {"input_tokens": 1000, "output_tokens": 1000, "cost_usd": 0.4},
        )

    request = _request(tmp_path, prices=Prices(100.0, 100.0), max_cost=1.0)
    outcomes = _builder(request, resolver, scripted({1: costly, 2: costly, 3: costly})).build()
    assert outcomes[-1].stopped and "cost ceiling" in outcomes[-1].stopped
    store = RunStore(tmp_path / "glossary" / outcomes[-1].run_id)
    assert len(store.records()) < 3
    assert not (tmp_path / "glossary" / "active").exists()  # a stopped run is not activated


def test_a_refused_request_stops_the_run_without_activating(tmp_path, resolver):
    def refused(messages):
        raise ProviderError("HTTP 401: no auth", retryable=False, status=401)

    outcomes = _builder(_request(tmp_path), resolver, scripted({2: refused})).build()
    assert len(outcomes) == 1 and "request refused at step 2" in outcomes[0].stopped
    assert not (tmp_path / "glossary" / "active").exists()


def test_report_and_compare_against_the_expected_file(tmp_path, resolver):
    from leveler.books.glossary.compare import compare_runs

    shop = {
        "term": "은빛고래 상회",
        "type": "name",
        "confidence": 0.9,
        "description": "A shop selling dreams.",
    }
    outcomes = _builder(
        _request(tmp_path), resolver, scripted({1: lambda m: answer(m[0]["content"], added=[shop])})
    ).build()
    run_dir = tmp_path / "glossary" / outcomes[-1].run_id
    report = (run_dir / "report.txt").read_text()
    assert "steps 3: ok 3" in report and "word readings" in report
    table = compare_runs(STRESS / "expected.json", [run_dir, run_dir], None, resolver)
    assert "## chapter 0: 1장 은빛고래 상회" in table
    assert "- 은빛고래 상회" in table and "added:name" in table
    assert "checks:" in table and "## totals" in table
    assert "reader: 애기를 ['애기'] X" in table  # nothing said: the reader shows Kiwi's 애기


def test_report_warns_about_many_added_items():
    from leveler.books.glossary.build import glossary_report_lines

    added = [
        {
            "term": f"이름{i}",
            "type": "name",
            "confidence": 0.9,
            "description": "x",
            "occurrences": [],
        }
        for i in range(9)
    ]
    names = {"accepted": {"known": [], "new": [], "added": added}}
    record = {"step": 1, "chapter": 0, "passes": {"names": names}}
    lines = glossary_report_lines([record], Glossary.fold([record]))
    assert "WARNING: step 1: 9 added names and invented terms" in lines


def test_dry_run_and_fake_run_through_the_cli(tmp_path, capsys, lexicon_path):
    from leveler.cli import main

    book = tmp_path / "story.md"
    book.write_text(STORY, encoding="utf-8")
    common = [
        str(book),
        "--lexicon",
        str(lexicon_path),
        "--data-dir",
        str(tmp_path),
        "--initial-glossary",
        str(STRESS / "glossary_before.json"),
    ]
    main(
        ["books", "glossary", *common, "--dry-run", "--price-input", "0.1", "--price-output", "0.5"]
    )
    out = capsys.readouterr().out
    assert "names pass: 3 calls" in out and "words pass: 3 calls" in out
    assert "default --max-cost" in out
    main(["books", "glossary", *common, "--provider", "fake", "--activate"])
    assert (tmp_path / "glossary" / "active").is_file()
    main(["books", "glossary-report", str(book)])
    assert "steps 3: ok 3" in capsys.readouterr().out


# --- contract: the public functions glossary-3 depends on --------------------------------


def test_contract_with_the_analysis(analyser, lexicon, monkeypatch):
    """glossary-3 uses only: split_chapters, split_blocks, Resolver.resolve and the Resolved
    fields below, names.normalise, the lexicon and KRDict existence checks, make_provider."""
    from leveler.books.blocks import split_blocks, split_chapters
    from leveler.rewrite.providers import make_provider
    from leveler.text import names, tags

    chapters = split_chapters(STORY, "")
    assert [title for title, _ in chapters][0] == "1장 은빛고래 상회"
    blocks = split_blocks(chapters[0][1], chapters[0][0])
    assert blocks[0].text.startswith("솔미는") and blocks[0].scored and not blocks[0].image
    assert names.normalise("솔미​") == "솔미"
    resolver = Resolver(analyser, lexicon, frozenset({"솔미"}))
    units = resolver.resolve("솔미는 하늘색 꿈병을 닦았다.", prefer_longest=True)
    first = units[0]
    assert (first.unit.morphs[0].start, first.unit.morphs[-1].end) == (0, 2)
    assert first.unit.category == tags.PROPER and first.unit.morphs[0].tag == "NNP"
    for unit in units:
        assert unit.match and unit.pos is not None and hasattr(unit, "rank")
        assert unit.unit.category in tags.CATEGORIES
    assert lexicon.has_lemma("하늘") and not lexicon.has_lemma("킹받다")
    assert lexicon.krdict.has_lemma("하늘") in (True, False)
    assert make_provider("fake", None).name == "fake"
    # Kiwi's typo correction stays off: the analyser builds a plain Kiwi()
    import kiwipiepy

    from leveler.text.analyser import Analyser

    made = {}

    class Recording:
        def __init__(self, *args, **kwargs):
            made["args"], made["kwargs"] = args, kwargs

    monkeypatch.setattr(kiwipiepy, "Kiwi", Recording)
    Analyser()
    assert made == {"args": (), "kwargs": {}}


# --- OpenRouter request and response -----------------------------------------------------


def test_openrouter_request_and_usage(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from leveler.rewrite.providers import make_provider

    seen = {}
    replies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["headers"] = dict(self.headers)
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status, reply = replies.pop(0)
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    url = f"http://127.0.0.1:{server.server_address[1]}/api/v1"
    provider = make_provider(
        "openrouter",
        "vendor/model-1017",
        base_url=url,
        max_tokens=8000,
        temperature=0.0,
        effort="low",
        seed=7,
        provider_order=["HostA"],
        json_output=True,
    )
    ok = {
        "id": "gen-1",
        "model": "vendor/model-1017",
        "provider": "HostA",
        "choices": [
            {
                "message": {"role": "assistant", "content": "{}", "reasoning": "hmm"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "cost": 0.0001,
            "prompt_tokens_details": {"cached_tokens": 80},
            "completion_tokens_details": {"reasoning_tokens": 30},
        },
    }
    try:
        replies.append((200, ok))
        completion = provider.complete("SYS", [{"role": "user", "content": "hi"}])
        replies.append((429, {"error": {"code": 429, "message": "rate limited"}}))
        with pytest.raises(ProviderError) as limited:
            provider.complete("SYS", [{"role": "user", "content": "hi"}])
        replies.append((200, {"error": {"code": 502, "message": "upstream"}}))
        with pytest.raises(ProviderError) as upstream:
            provider.complete("SYS", [{"role": "user", "content": "hi"}])
    finally:
        server.shutdown()
    body = seen["body"]
    assert body["provider"] == {
        "order": ["HostA"],
        "allow_fallbacks": False,
        "data_collection": "deny",
    }
    assert body["reasoning"] == {"effort": "low"} and body["usage"] == {"include": True}
    assert body["response_format"] == {"type": "json_object"} and body["seed"] == 7
    assert body["temperature"] == 0.0 and body["max_tokens"] == 8000
    assert seen["headers"]["Authorization"] == "Bearer test-key"
    assert completion.provider == "HostA" and completion.reasoning == "hmm"
    assert completion.usage == {
        "input_tokens": 100,
        "output_tokens": 50,
        "cached_input_tokens": 80,
        "reasoning_tokens": 30,
        "cost_usd": 0.0001,
    }
    assert limited.value.retryable and upstream.value.retryable


# --- fixes after the paid stress run ------------------------------------------------------


def test_a_lemma_with_a_space_is_dropped_and_the_item_kept(tmp_path, resolver, steps):
    dialect = {"word": "캅니다", "type": "real_word", "confidence": 0.8, "lemma": "라고 합니다",
               "register": "dialect", "gloss": "says (that)"}  # fmt: skip
    records, glossary, _ = run_story(
        tmp_path, resolver, steps, {}, words={2: lambda m: listed([dialect])}
    )
    item = next(i for i in words_part(records[1])["accepted"]["words"] if i["word"] == "캅니다")
    assert "lemma" not in item and item["gloss"] == "says (that)"
    assert {"key": "캅니다", "field": "lemma", "value": "라고 합니다",
            "reason": "not a single word"} in words_part(records[1])["dropped"]  # fmt: skip


def test_gloss_and_description_must_be_english(tmp_path, resolver, steps):
    from leveler.books.glossary.validate import hangul_share

    assert hangul_share("Owner of 은빛고래 상회, where 솔미 works.") < 0.5
    assert hangul_share("은빛고래 상회의 주인") == 1.0

    def korean_then_english(messages):
        message = messages[0]["content"]
        english = len(messages) > 1  # the repair
        description = "A chain of 김밥 restaurants." if english else "분식 체인점"
        return answer(
            message, {"김밥천국": {"type": "name", "confidence": 0.9, "description": description}}
        )

    records, _, _ = run_story(tmp_path, resolver, steps, {1: korean_then_english})
    attempts = names_part(records[0])["attempts"]
    assert [a["kind"] for a in attempts] == ["first", "repair"]
    assert "write description in English" in attempts[1]["request"]
    new = {i["term"]: i for i in names_part(records[0])["accepted"]["new"]}
    assert new["김밥천국"]["description"] == "A chain of 김밥 restaurants."


def test_exact_word_beats_a_shared_stem_and_compare_accepts_it(tmp_path, resolver):
    from leveler.books.glossary.compare import compare_runs

    baby = {"word": "애기를", "type": "real_word", "confidence": 0.8, "lemma": "아기",
            "register": "casual"}  # fmt: skip
    talk = {"word": "애기", "type": "real_word", "confidence": 0.85, "spelling": "얘기"}
    outcomes = _builder(
        _request(tmp_path), resolver,
        scripted({}, {1: lambda m: listed([baby, talk])}),
    ).build()  # fmt: skip
    run_dir = tmp_path / "glossary" / outcomes[-1].run_id
    record = RunStore(run_dir).records()[0]
    readings = {
        r["word"]: (item["word"], r["source"])
        for item in words_part(record)["accepted"]["words"]
        for r in item["readings"]
    }
    assert readings == {
        "애기를": ("애기를", "word"),
        "애기는": ("애기를", "stem"),
        "애기가": ("애기를", "stem"),
        "애기": ("애기", "word"),  # the exact word wins over 애기를's stem
    }
    assert any(
        d["reason"] == "another added word claims this word" for d in words_part(record)["dropped"]
    )
    table = compare_runs(STRESS / "expected.json", [run_dir], None, resolver)
    aegi = table.split("- 애기  expected")[1].split("\n- ")[0]
    assert (
        "reader: 애기를 ['아기'] ok; 애기는 ['아기'] ok; 애기가 ['아기'] ok; 애기 ['얘기'] ok"
        in aegi
    )
    assert "checks: reader ok" in aegi
    sky = table.split("- 하늘  expected")[1].split("\n- ")[0]
    assert "said: not asked or added" in sky and "checks: type ok" in sky
    totals = table.split("## totals")[1]
    assert re.search(r"checks all \d+/\d+, language \d+/\d+, story \d+/\d+, other \d+/\d+", totals)
    assert re.search(r"language secondary \d+/\d+", totals)


def test_acceptable_lemmas_and_groups_in_the_expected_file():
    from leveler.books.glossary.compare import judge

    expected = json.loads((STRESS / "expected.json").read_text(encoding="utf-8"))
    terms = {t["term"]: t for step in expected["steps"] for t in step["terms"]}
    assert all(t["group"] in ("language", "story", "other") for t in terms.values())
    assert terms["캅니다"]["group"] == "language" and terms["등불"]["group"] == "story"
    entry = Entry("하다", [{"step": 2, "type": "real_word", "lemma": "하다",
                           "register": "dialect"}], keyed_by_lemma=True)  # fmt: skip
    checks = judge(terms["캅니다"], entry, 2, [])["checks"]
    assert checks["lemma"] and checks["register"] and checks["type"]


def test_temperature_is_zero_without_reasoning_and_unsent_with_it(tmp_path):
    def request(**options):
        return GlossaryRequest(
            book_path=tmp_path / "book.md",
            glossary_dir=tmp_path,
            provider="fake",
            model="m",
            **options,
        )

    assert request().call_parameters("names")["temperature"] == 0.0
    assert request(reasoning_effort="none").effective_temperature("names") == 0.0
    assert "temperature" not in request(reasoning_effort="low").call_parameters("names")
    assert request(reasoning_effort="low").settings()["temperature"] is None
    high = request(reasoning_effort="high", temperature=0.6)
    assert high.call_parameters("names")["temperature"] == 0.6
    # the words pass defaults to the names pass's settings, each overridable
    assert high.pass_settings("words") == {"model": "m", "reasoning_effort": "high",
                                           "temperature": 0.6}  # fmt: skip
    split = request(reasoning_effort="high", words_model="w", words_reasoning_effort="none")
    assert split.pass_settings("words") == {"model": "w", "reasoning_effort": "none",
                                            "temperature": 0.0}  # fmt: skip
    assert split.settings()["passes"]["names"]["temperature"] is None


# --- the reader view and scoring language traps by it --------------------------------------


def test_reading_kind():
    from leveler.books.glossary.readings import reading_kind

    assert reading_kind(["되다"], ["되다"]) == "agrees"
    assert reading_kind(["애기"], ["아기"]) == "relemma"
    assert reading_kind(["킹", "받다"], ["킹받다"]) == "merge"
    assert reading_kind(["무겁다", "이"], ["무겁다"]) == "merge"  # Kiwi's stray 이 ("this")
    assert reading_kind([], ["오다"]) == "no_units"
    assert reading_kind(["하다"], ["하다", "없이"]) == "unmapped"
    assert reading_kind(["애기"], None) == "no_target"


def _shown(reader, word: str) -> list[list[str]]:
    """The content lemmas the reader shows for each occurrence of a whole word."""
    from leveler.books.glossary.candidates import word_spans

    return [
        [unit.lemma for unit in reader.units_between(start, end)]
        for start, end, found in word_spans(reader.step.text)
        if found == word
    ]


def test_reader_view_applies_readings_stems_merges_and_exceptions(tmp_path, resolver, steps):
    from leveler.books.glossary.reader import reader_step

    baby = {
        "word": "애기를",
        "type": "real_word",
        "confidence": 0.9,
        "lemma": "아기",
        "register": "casual",
        "exceptions": [
            {
                "quote": "무슨 애기 했는지",
                "type": "real_word",
                "confidence": 0.9,
                "lemma": "얘기",
                "spelling": "얘기",
            }
        ],
    }
    typo = {
        "word": "됬다",
        "type": "real_word",
        "confidence": 0.9,
        "lemma": "되다",
        "spelling": "됐다",
    }
    tasty = {
        "word": "존맛이었다",
        "type": "real_word",
        "confidence": 0.9,
        "lemma": "존맛",
        "register": "slang",
        "gloss": "super tasty",
    }
    king = {"word": "킹받네", "type": "real_word", "confidence": 0.9, "lemma": "킹받다",
            "register": "slang", "gloss": "infuriating"}  # fmt: skip
    _, glossary, _ = run_story(
        tmp_path, resolver, steps,
        {}, words={1: lambda m: listed([baby, typo, tasty]), 3: lambda m: listed([king])},
    )  # fmt: skip
    first = reader_step(steps[0], glossary, resolver)
    assert _shown(first, "애기를") == [["아기"]]  # relemma, the added word itself
    assert _shown(first, "애기는") == [["아기"]] and _shown(first, "애기가") == [["아기"]]  # stem
    assert _shown(first, "애기") == [["얘기"]]  # the quote exception overrides the stem
    assert _shown(first, "됬다") == [["되다"]]  # agrees: units unchanged
    tasty_unit = first.units_between(*_span(first, "존맛이었다"))
    assert [u.lemma for u in tasty_unit] == ["존맛"] and tasty_unit[0].fields["gloss"]  # merge
    third = reader_step(steps[2], glossary, resolver)
    assert [u.lemma for u in third.units_between(*_span(third, "킹받네"))] == ["킹받다"]
    # without the glossary the reader shows Kiwi's units
    bare = reader_step(steps[0], Glossary(), resolver)
    assert _shown(bare, "애기는") == [["애기"]]
    assert [u.lemma for u in bare.units_between(*_span(bare, "존맛이었다"))] == ["존", "맛"]


def _span(reader, word: str) -> tuple[int, int]:
    from leveler.books.glossary.candidates import word_spans

    return next((start, end) for start, end, found in word_spans(reader.step.text) if found == word)


def _trap_lines(table: str, term: str) -> str:
    return table.split(f"- {term}  expected")[1].split("\n- ")[0]


def test_language_traps_are_scored_by_what_the_reader_shows(tmp_path, resolver):
    from leveler.books.glossary.compare import compare_runs

    for name in ("plain", "added"):
        (tmp_path / name).mkdir()
    plain = _builder(_request(tmp_path / "plain"), resolver, scripted({})).build()
    tasty = {"word": "존맛이었다", "type": "real_word", "confidence": 0.9, "lemma": "존맛",
             "register": "slang", "gloss": "super tasty"}  # fmt: skip
    added = _builder(
        _request(tmp_path / "added"), resolver,
        scripted({}, {1: lambda m: listed([tasty])}),
    ).build()  # fmt: skip
    runs = [
        tmp_path / "plain" / "glossary" / plain[-1].run_id,
        tmp_path / "added" / "glossary" / added[-1].run_id,
    ]
    table = compare_runs(STRESS / "expected.json", runs, None, resolver)
    dwaetda = _trap_lines(table, "됬다")
    assert dwaetda.count("checks: reader ok") == 2  # Kiwi reads it right: nothing to add
    tasty_lines = _trap_lines(table, "존맛")
    checks = [line.strip() for line in tasty_lines.split("\n") if "checks:" in line]
    assert checks == ["checks: reader X", "checks: reader ok"]  # nothing said; added with gloss
    assert "존맛이었다 ['존', '맛'] X" in tasty_lines and "존맛이었다 ['존맛'] ok" in tasty_lines


# --- two passes per step: names, then words ---------------------------------------------


def test_both_passes_run_per_step_and_the_words_pass_sees_this_steps_new_names(
    tmp_path, resolver, steps
):
    shop = {"term": "은빛고래 상회", "type": "name", "confidence": 0.9,
            "description": "A shop selling dreams."}  # fmt: skip
    tasty = {"word": "존맛이었다", "confidence": 0.9, "lemma": "존맛", "register": "slang",
             "gloss": "super tasty"}  # fmt: skip
    records, glossary, provider = run_story(
        tmp_path, resolver, steps,
        {1: lambda m: answer(m[0]["content"], added=[shop])},
        words={1: lambda m: listed([tasty])},
    )  # fmt: skip
    systems = [system for system, _ in provider.calls]
    assert systems == [names_system_prompt("markers"), words_system_prompt()] * 3
    words = words_part(records[0])
    assert "은빛고래 상회" in words["names_listed"]  # added by this step's names pass
    assert "은빛고래 상회" in words["user_message"].split("\nKnown words")[0]
    assert "{" not in words["user_message"].split("Passage:\n")[1]  # no occurrence markers
    assert accepted(records[0], "words", "존맛")["readings"][0]["kind"] == "merge"
    assert glossary.entries["존맛"].keyed_by_lemma


def test_a_word_inside_a_name_is_dropped_and_logged(tmp_path, resolver, steps):
    in_name = {"word": "솔미는", "confidence": 0.9, "register": "casual"}
    records, _, _ = run_story(tmp_path, resolver, steps, {}, words={1: lambda m: listed([in_name])})
    words = words_part(records[0])
    assert words["accepted"]["words"] == []
    assert any(d["reason"] == "inside a name or invented term" for d in words["dropped"])


def test_on_the_same_span_a_name_beats_a_word_reading(tmp_path, resolver, steps):
    from leveler.books.glossary.reader import reader_step

    _, glossary, _ = run_story(tmp_path, resolver, steps, {})
    first = reader_step(steps[0], glossary, resolver)
    start, end = _span(first, "솔미는")
    block, block_start, block_end = steps[0].locate(start, end)
    glossary.readings.append(  # as an old run could hold: a word reading over a name
        {"chapter": 0, "step": 1, "block": block, "start": block_start, "end": block_end,
         "word": "솔미는", "lemma": "솔다", "source": "word"}
    )  # fmt: skip
    shown = reader_step(steps[0], glossary, resolver)
    assert [u.lemma for u in shown.units_between(start, end)] == ["솔미"]


def test_known_word_exceptions_from_the_words_pass(tmp_path, resolver):
    story = "# 1장\n\n애기를 안았다.\n\n# 2장\n\n애기가 웃었다. 무슨 애기 했어?"
    steps = book_steps(story)
    baby = {"word": "애기를", "confidence": 0.9, "lemma": "아기", "register": "casual"}
    talk = {"word": "애기", "exceptions": [{"quote": "무슨 애기 했어", "type": "real_word",
            "confidence": 0.9, "lemma": "얘기", "spelling": "얘기"}]}  # fmt: skip

    def reply(system, messages):
        if system != words_system_prompt():
            return answer(messages[0]["content"])
        first = "1장" in messages[0]["content"].split("Passage:\n")[1]
        return listed([baby]) if first else listed(known=[talk])

    store = RunStore(tmp_path / "r")
    store.create({})
    provider = FakeProvider(fn=reply)
    passes = [Pass(_task(resolver), provider, {}, {}), Pass(WordsTask(resolver), provider, {}, {})]
    run_steps(store, steps, passes, Budget(None))
    second = words_part(store.records()[1])
    assert "애기 → lemma 아기 | register casual" in second["user_message"]
    known = second["accepted"]["known"]
    assert known[0]["term"] == "아기" and known[0]["exceptions"][0]["lemma"] == "얘기"
    from leveler.books.glossary.reader import reader_step

    glossary = Glossary.fold(store.records())
    shown = reader_step(steps[1], glossary, resolver)
    assert _shown(shown, "애기가") == [["아기"]]  # the entry's reading
    assert _shown(shown, "애기") == [["얘기"]]  # the known word's exception


def test_fold_order_names_then_words_and_old_records_are_split():
    names = {
        "accepted": {
            "known": [],
            "added": [],
            "new": [
                {
                    "key": "N1",
                    "term": "애기",
                    "type": "real_word",
                    "confidence": 0.7,
                    "lemma": "아기",
                }
            ],
        }
    }
    word = {
        "term": "애기",
        "word": "애기는",
        "type": "real_word",
        "confidence": 0.9,
        "lemma": "아기",
        "register": "casual",
        "occurrences": [],
        "readings": [],
    }
    record = {"step": 1, "chapter": 0, "passes": {
        "words": {"accepted": {"words": [word], "known": []}}, "names": names}}  # fmt: skip
    entry = Glossary.fold([record]).entries["애기"]
    assert [p.get("confidence") for p in entry.patches] == [0.7, 0.9]  # names first
    old = {"step": 1, "chapter": 0, "task": "names",
           "accepted": {"known": [], "new": [], "added": [
               {"term": "솔", "type": "name", "confidence": 0.9, "description": "x",
                "occurrences": []}, word]}}  # fmt: skip
    from leveler.books.glossary.entries import glossary_passes

    parts = dict(glossary_passes(old))
    assert [i["term"] for i in parts["names"]["accepted"]["added"]] == ["솔"]
    assert parts["words"]["accepted"]["words"] == [word]


def test_resume_continues_at_the_step_whose_passes_were_not_both_done(tmp_path, resolver, steps):
    calls = []

    def refusing(system, messages):
        step = step_of(messages[0]["content"])
        calls.append((step, system == words_system_prompt()))
        if step == 2 and system == words_system_prompt():
            raise ProviderError("model gone", retryable=False)
        return scripted({})(system, messages)

    store = RunStore(tmp_path / "r")
    store.create({})

    def run(fn):
        provider = FakeProvider(fn=fn)
        passes = [Pass(_task(resolver), provider, {}, {}),
                  Pass(WordsTask(resolver, INITIAL), provider, {}, {})]  # fmt: skip
        return run_steps(store, steps, passes, Budget(None))

    stopped = run(refusing)
    assert stopped.stopped.startswith("request refused at step 2")
    assert [r["step"] for r in store.records()] == [1]  # step 2's names pass is not kept alone
    calls.clear()

    def counting(system, messages):
        calls.append((step_of(messages[0]["content"]), system == words_system_prompt()))
        return scripted({})(system, messages)

    resumed = run(counting)
    assert resumed.steps_done == 2 and [r["step"] for r in store.records()] == [1, 2, 3]
    assert calls == [(2, False), (2, True), (3, False), (3, True)]


def test_per_pass_settings_in_run_json(tmp_path, resolver):
    request = _request(
        tmp_path, reasoning_effort="high", words_model="small", words_reasoning_effort="none",
        prices=Prices(1.0, 2.0), words_prices=Prices(0.1, 0.2),
    )  # fmt: skip
    outcome = _builder(request, resolver, scripted({})).build()[-1]
    store = RunStore(tmp_path / "glossary" / outcome.run_id)
    run = store.run()
    assert run["settings"]["passes"] == {
        "names": {"model": "scripted", "reasoning_effort": "high", "temperature": None},
        "words": {"model": "small", "reasoning_effort": "none", "temperature": 0.0},
    }
    assert run["prompt"]["names"]["version"] == "glossary-4-names"
    assert run["prompt"]["words"]["version"] == "glossary-4-words"
    assert run["prices_per_million"]["words"] == {"input": 0.1, "output": 0.2}
    report = store.report_path.read_text()
    assert "pass names: calls 3" in report and "pass words: calls 3" in report
    assert "pass words: model small, reasoning none, temperature 0.0" in report


def test_both_prompts_are_byte_identical_with_the_spec():
    from leveler.books.glossary import prompt

    spec = (DATA.parent.parent / "docs" / "glossary.md").read_text(encoding="utf-8")

    def block_after(heading: str) -> str:
        section = spec.split(heading, 1)[1]
        return section.split("```\n", 1)[1].split("\n```\n", 1)[0]

    names = "### 6.1 System prompt of the names pass (`glossary-4-names`)"
    words = "### 6.7 The words pass (`glossary-4-words`)"
    assert block_after(names) == prompt._NAMES_SYSTEM_PROMPT
    assert block_after(words) == prompt._WORDS_SYSTEM_PROMPT
    assert "glossary-4-names" in names and prompt.NAMES_PROMPT_VERSION == "glossary-4-names"
    assert "every real word" not in prompt._NAMES_SYSTEM_PROMPT  # the word bullet moved
