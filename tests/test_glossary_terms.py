"""The terms pass's pieces without a model: prompt, reply parsing and checks, the running list,
occurrences (names mechanism) and the homograph flag. Invented Korean text and names only."""

import json

import pytest

from leveler.books.annotation.steps import book_steps
from leveler.books.glossary.occurrences import (
    homograph_terms,
    occurrences,
    resolver_with_terms,
    terms_in_step,
)
from leveler.books.glossary.prompt import (
    PROMPT_VERSION,
    SCHEMA,
    SYSTEM_PROMPT,
    user_message,
)
from leveler.books.glossary.reader import GlossaryRun, reader_step
from leveler.books.glossary.reply import ReplyError, check_proposals, new_terms, parse_reply
from leveler.books.glossary.terms import (
    KIND_ALIAS,
    KIND_INVENTED,
    KIND_NAME,
    KIND_TITLE,
    KIND_UPDATE,
    Proposal,
    TermList,
)
from leveler.text.lexicon.table import Entry, Lexicon
from leveler.text.resolver import Resolver

EMPTY_ANSWER = {"names": [], "invented": [], "titles": [], "aliases": [], "updates": []}


def answer(**sections) -> str:
    return json.dumps({**EMPTY_ANSWER, **sections}, ensure_ascii=False)


@pytest.fixture(scope="module")
def base(analyser):
    """A resolver whose lexicon holds only 하늘 (so 하늘 is a homograph, 도윤 is not)."""
    lexicon = Lexicon([Entry("하늘", "NOUN", 100, "test", {"test": 100}, {})])
    return Resolver(analyser, lexicon)


def one_step(text: str):
    return book_steps(f"# 장\n\n{text}\n")[0]


# --- prompt ------------------------------------------------------------------------------


def test_system_prompt_is_fixed_and_the_schema_is_strict():
    assert PROMPT_VERSION == "glossary-v0-terms-3"
    assert SYSTEM_PROMPT.startswith("You are reading a Korean novel in order")
    assert SCHEMA["required"] == ["names", "invented", "titles", "aliases", "updates"]
    assert SCHEMA["additionalProperties"] is False


def test_user_message_lists_terms_in_one_neutral_form():
    terms = TermList()
    assert user_message(terms, "본문").startswith("List so far:\n(empty)\n\nPassage:\n본문")
    terms.fold(
        [
            Proposal(KIND_NAME, "도윤", "young man who runs a night bakery"),
            Proposal(
                KIND_INVENTED, "루미나크", "small creatures that light the market", "glow moth"
            ),
            Proposal(KIND_ALIAS, "벨리니", alias_of="마르코 벨리니"),
        ],
        1,
        0,
    )
    assert user_message(terms, "본문") == (
        "List so far:\n"
        "도윤 (name): young man who runs a night bakery\n"
        "루미나크 (invented, glow moth): small creatures that light the market\n"
        "벨리니: alias of 마르코 벨리니\n\nPassage:\n본문"
    )


# --- reply parsing and checks ------------------------------------------------------------


def test_parse_reply_reads_every_section_in_answer_order():
    text = answer(
        names=[{"term": "도윤", "description": "baker"}],
        invented=[{"term": "루미나크", "gloss": "glow moth", "description": "lights"}],
        titles=[{"term": "푸른 달 서점", "description": "bookshop"}],
        aliases=[{"term": "벨리니", "of": "마르코 벨리니"}],
        updates=[{"term": "도윤", "description": "head baker"}],
    )
    assert parse_reply(text) == [
        Proposal(KIND_NAME, "도윤", "baker"),
        Proposal(KIND_INVENTED, "루미나크", "lights", "glow moth"),
        Proposal(KIND_TITLE, "푸른 달 서점", "bookshop"),
        Proposal(KIND_ALIAS, "벨리니", alias_of="마르코 벨리니"),
        Proposal(KIND_UPDATE, "도윤", "head baker"),
    ]
    assert new_terms(parse_reply(text)) == {"도윤", "루미나크", "푸른 달 서점", "벨리니"}


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '["names"]',
        json.dumps({"names": []}),  # sections missing
        answer(names=[{"term": "도윤"}]),  # field missing
        answer(names=[{"term": "도윤", "description": 3}]),
        answer(names="도윤"),
    ],
)
def test_parse_reply_rejects_anything_but_the_schema(text):
    with pytest.raises(ReplyError):
        parse_reply(text)


def test_check_drops_terms_missing_from_the_passage_and_keeps_the_rest():
    listed = TermList()
    proposals = [
        Proposal(KIND_NAME, "도윤", "baker"),
        Proposal(KIND_NAME, "나무", "not in the passage"),
        Proposal(KIND_NAME, "", "empty"),
    ]
    checked = check_proposals(proposals, listed, found=frozenset({"도윤"}))
    assert [p.term for p in checked.accepted] == ["도윤"]
    assert checked.problems == ["name 나무: not in passage", "name : empty term"]


def test_check_alias_of_must_be_listed_or_in_the_same_answer():
    listed = TermList()
    listed.fold([Proposal(KIND_NAME, "마르코 벨리니", "painter")], 1, 0)
    found = frozenset({"벨리니", "도윤", "도윤이", "별명"})
    proposals = [
        Proposal(KIND_ALIAS, "벨리니", alias_of="마르코 벨리니"),  # listed
        Proposal(KIND_NAME, "도윤", "baker"),
        Proposal(KIND_ALIAS, "도윤이", alias_of="도윤"),  # in the same answer
        Proposal(KIND_ALIAS, "별명", alias_of="아무개"),  # nowhere
    ]
    checked = check_proposals(proposals, listed, found)
    assert [p.term for p in checked.accepted] == ["벨리니", "도윤", "도윤이"]
    assert checked.problems == ["alias 별명: alias of an unlisted term (아무개)"]


def test_check_refuses_a_number_stuck_on_and_a_web_address():
    refused = ["루미나크3", "벨리니12", "lumina.com", "www.lumina", "https://lumina.example/x"]
    kept = ["루미나크", "3호실", "벨리니 3", "루미나3크", "Lumina 3", "J.R."]
    proposals = [Proposal(KIND_NAME, term, "a test term") for term in [*refused, *kept]]
    checked = check_proposals(proposals, TermList(), frozenset(refused + kept))
    assert [p.term for p in checked.accepted] == kept
    assert checked.problems == [
        "name 루미나크3: number stuck on",
        "name 벨리니12: number stuck on",
        "name lumina.com: web address",
        "name www.lumina: web address",
        "name https://lumina.example/x: web address",
    ]
    # an update of a listed term is never refused for its look, and the check comes before
    # "not in passage"
    listed = TermList()
    listed.fold([Proposal(KIND_NAME, "도윤2", "listed before the rule")], 1, 0)
    update = Proposal(KIND_UPDATE, "도윤2", "head baker")
    assert check_proposals([update], listed, frozenset()).accepted == [update]
    unfound = check_proposals([Proposal(KIND_NAME, "벨리니2", "x")], TermList(), frozenset())
    assert unfound.problems == ["name 벨리니2: number stuck on"]


def test_an_alias_of_a_refused_term_is_refused_by_the_alias_rule():
    found = frozenset({"루미나크3", "루미나크"})
    proposals = [
        Proposal(KIND_NAME, "루미나크3", "glow moth"),
        Proposal(KIND_ALIAS, "루미나크", alias_of="루미나크3"),
    ]
    checked = check_proposals(proposals, TermList(), found)
    assert checked.accepted == []
    assert checked.problems == [
        "name 루미나크3: number stuck on",
        "alias 루미나크: alias of an unlisted term (루미나크3)",
    ]


def test_check_update_must_be_listed_and_repeats_are_dropped():
    listed = TermList()
    listed.fold([Proposal(KIND_NAME, "도윤", "baker")], 1, 0)
    proposals = [
        Proposal(KIND_UPDATE, "도윤", "head baker"),
        Proposal(KIND_UPDATE, "미아", "unlisted"),
        Proposal(KIND_NAME, "도윤", "again"),  # already listed
    ]
    checked = check_proposals(proposals, listed, found=frozenset({"도윤"}))
    assert [p.kind for p in checked.accepted] == [KIND_UPDATE]
    assert checked.problems == [
        "update 미아: update of an unlisted term",
        "name 도윤: already listed",
    ]


def test_check_counts_length_and_language_but_keeps_the_items():
    long_gloss = "one two three four five six seven"
    proposals = [
        Proposal(KIND_INVENTED, "루미나크", "ok", long_gloss),
        Proposal(KIND_NAME, "도윤", " ".join(["word"] * 16)),
        Proposal(KIND_NAME, "미아", "빵집 주인"),
    ]
    checked = check_proposals(proposals, TermList(), frozenset({"루미나크", "도윤", "미아"}))
    assert len(checked.accepted) == 3 and not checked.problems
    assert checked.warnings == {"gloss_too_long": 1, "description_too_long": 1, "not_english": 1}


def test_fold_keeps_first_step_and_description_updates():
    terms = TermList()
    terms.fold([Proposal(KIND_NAME, "도윤", "baker")], 1, 0)
    terms.fold([Proposal(KIND_UPDATE, "도윤", "head baker")], 3, 1)
    entry = terms["도윤"]
    assert (entry.step, entry.chapter, entry.description) == (1, 0, "head baker")
    assert entry.updates == [(3, "head baker")]
    assert TermList.from_json(json.loads(json.dumps(terms.to_json())))["도윤"] == entry
    none = lambda text: ()  # noqa: E731
    assert terms.term_set(none, through_step=0) == frozenset()
    assert terms.term_set(none, 1) == {"도윤"}


def test_a_titles_dictionary_words_are_read_as_text_and_its_other_words_are_names():
    # A title is read word by word, so the analyser must see its dictionary words; a word the
    # dictionary lacks (a transliteration, 룰러 of 로드 룰러) is read by sounding it out: a name.
    terms = TermList()
    terms.fold(
        [
            Proposal(KIND_NAME, "도윤", "baker"),
            Proposal(KIND_TITLE, "푸른 달 서점", "bookshop"),
            Proposal(KIND_ALIAS, "푸른 달", alias_of="푸른 달 서점"),
            Proposal(KIND_ALIAS, "윤", alias_of="도윤"),
            Proposal(KIND_TITLE, "로드 룰러의 금고", "vault"),
            Proposal(KIND_ALIAS, "룰러", alias_of="로드 룰러의 금고"),
        ],
        1,
        0,
    )
    assert "푸른 달 서점" in terms.by_term

    def unmatched(text):  # as the analyser would find them: only 룰러 is in no dictionary
        return [word for word in text.replace("의", " ").split() if word == "룰러"]

    assert terms.term_set(unmatched) == {"도윤", "윤", "룰러"}


# --- occurrences -------------------------------------------------------------------------


def found(step, base, terms):
    return [(step.text[o.start : o.end], o.homograph) for o in occurrences(step, base, terms)]


def test_occurrence_starts_a_word_and_only_particles_or_endings_follow(base):
    step = one_step("도윤은 웃었다. 도윤에게 말했다. 도윤이었다. 도윤세미를 샀다. 신도윤이 왔다.")
    assert found(step, base, frozenset({"도윤"})) == [("도윤", False)] * 3


def test_a_short_term_does_not_match_inside_longer_words(base):
    step = one_step("신비로운 비가 왔다. 구비도 대비도 있다.")
    (only,) = occurrences(step, base, frozenset({"비"}))
    assert step.text[only.start : only.end + 1] == "비가"


def test_longest_term_wins_and_multi_word_terms_work(base):
    step = one_step("푸른달 서점에서 푸른달이 떴다. 푸른달 서점이 좋다.")
    terms = frozenset({"푸른달", "푸른달 서점"})
    assert found(step, base, terms) == [
        ("푸른달 서점", False),
        ("푸른달", False),
        ("푸른달 서점", False),
    ]
    # proposal check: each candidate on its own, so a name proposed together with a longer
    # term containing it (a person and their shop) is accepted
    only_long = one_step("푸른달 서점이 좋다.")
    assert terms_in_step(only_long, base, frozenset({"푸른달", "푸른달 서점"})) == {
        "푸른달",
        "푸른달 서점",
    }
    assert terms_in_step(only_long, base, frozenset({"달"})) == set()


def test_a_suffix_after_a_term_is_not_part_of_the_occurrence(base):
    step = one_step("투덜이 루미나크들이 날았다. 도윤님이 웃었다.")
    hits = occurrences(step, base, frozenset({"루미나크", "도윤"}))
    assert [(hit.term, step.text[hit.start : hit.end]) for hit in hits] == [
        ("루미나크", "루미나크"),
        ("도윤", "도윤"),
    ]


def test_homograph_flag_marks_terms_that_are_dictionary_words(base):
    step = one_step("하늘이 맑다. 하늘은 도윤을 보았다.")
    terms = frozenset({"하늘", "도윤"})
    assert found(step, base, terms) == [("하늘", True), ("하늘", True), ("도윤", False)]
    assert homograph_terms(terms, base) == {"하늘"}


# --- reader ------------------------------------------------------------------------------


def test_reader_step_marks_names_and_invented_terms_with_their_gloss(base):
    terms = TermList()
    terms.fold(
        [
            Proposal(KIND_NAME, "도윤", "baker"),
            Proposal(KIND_INVENTED, "루미나크", "lights", "glow moth"),
            Proposal(KIND_NAME, "하늘", "a boy"),
        ],
        1,
        0,
    )
    step = one_step("도윤이 루미나크를 하늘에서 보았다.")
    units = {unit.lemma: unit for unit in reader_step(step, GlossaryRun(terms), base)}
    assert (units["도윤"].kind, units["도윤"].gloss) == ("name", None)
    assert (units["루미나크"].kind, units["루미나크"].gloss) == ("invented", "glow moth")
    assert units["하늘"].homograph and units["하늘"].kind == "name"
    assert "보다" in units and units["보다"].kind == "content"


def test_reader_step_uses_only_terms_listed_up_to_the_step(base):
    terms = TermList()
    terms.fold([Proposal(KIND_NAME, "루미나크", "x", "glow moth")], 5, 0)
    step = one_step("루미나크를 보았다.")  # step 1
    units = {unit.lemma: unit for unit in reader_step(step, GlossaryRun(terms), base)}
    assert units["루미나크"].kind == "content"  # not a term yet: Kiwi's own unit


def test_resolver_with_terms_shares_the_base_corrections(base):
    resolver = resolver_with_terms(base, ["도윤"])
    assert resolver.names == {"도윤"} and resolver.corrections is base.corrections
