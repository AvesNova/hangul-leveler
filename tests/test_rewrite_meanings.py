"""The meanings step: numbering by sentence, lining replies up with word ids, one more round, the
rules the code applies to the words call's answers, and the command that writes a text's
per-word record once."""

import json
import re
import threading
from collections import Counter
from dataclasses import replace
from typing import NamedTuple

import pytest

from leveler.app.reader import TappableUnit
from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.books.word_record import (
    BY_DEFAULT,
    BY_DICTIONARY,
    BY_MODEL,
    KIND_GRAMMAR,
    KIND_INVENTED,
    KIND_NAME,
    KIND_UNKNOWN,
    KIND_WORD,
    Languages,
    record_file,
    stored_record,
)
from leveler.errors import Refusal
from leveler.preparation.outcomes import INCOMPLETE, read_outcomes
from leveler.rewrite import meanings as meanings_module
from leveler.rewrite import roles
from leveler.rewrite.meanings import (
    DEFAULT_GLOSSER,
    DEFAULT_LANGUAGES,
    GLOSSER,
    GRAMMAR,
    GRAMMAR_SYSTEM,
    PROMPT_VERSION,
    WORDS,
    WORDS_SCHEMA,
    WordAnswer,
    batches,
    candidate_description,
    missing_explanations,
    numbered_items,
    passage_text,
    recorded_units,
    units_text,
    words_schema,
    words_system,
    write_grammar,
    write_section_record,
    write_words,
)
from leveler.rewrite.providers import (
    PERMANENT,
    Completion,
    FakeProvider,
    ProviderError,
    content_text,
)
from leveler.rewrite.roles import Calls
from leveler.text import tags
from leveler.text.analyser import Candidate, Morph, Unit
from leveler.text.lexicon.krdict import WORD_CLASSES, KrdictIndex
from leveler.text.lexicon.table import Entry, Lexicon
from leveler.text.lexicon.words import DictionaryEntry, WordIndex, distinct_words, spelled
from private_repo import current_format_repo

# ---- made-up units, as the reader's analysis gives them ---------------------------------------


def dictionary_lexicon(*entries: DictionaryEntry, rows: tuple[Entry, ...] = ()) -> Lexicon:
    """A lexicon whose dictionary holds `entries` and whose word list holds `rows`."""
    levels: dict[str, dict[str, str]] = {}
    for entry in entries:
        levels.setdefault(entry.headword, {})[WORD_CLASSES[entry.word_class]] = entry.level
    return Lexicon(list(rows), krdict=KrdictIndex(levels), words=WordIndex.from_entries(entries))


def word(
    lexicon: Lexicon, start: int, end: int, dictionary_form: str, tag: str = "NNG", eojeol: int = 0
) -> TappableUnit:
    """A content unit over [start, end) of its block: one morpheme with the analyser's `tag`,
    looked up under `dictionary_form`."""
    stem = dictionary_form[:-1] if tag.startswith("V") else dictionary_form
    candidate = Candidate(dictionary_form, tags.coarse_pos(tag))
    unit = Unit((Morph(stem, tag, start, end),), tags.CONTENT, (candidate,), eojeol)
    return TappableUnit(start, end, lexicon.resolve(unit), tags.KIND_CONTENT)


def particle(
    lexicon: Lexicon, start: int, end: int, form: str, tag: str = "JKS", eojeol: int = 0
) -> TappableUnit:
    """A grammar unit over [start, end) of its block."""
    unit = Unit((Morph(form, tag, start, end),), tags.GRAMMAR, (), eojeol)
    return TappableUnit(start, end, lexicon.resolve(unit), tags.KIND_GRAMMAR)


NO_DICTIONARY = Lexicon([])
PARAGRAPHS = ["아이가 숙제를 풀었다. 엄마가 웃었다.", "끝."]
UNITS = {
    "0:0": word(NO_DICTIONARY, 0, 2, "아이"),
    "0:2": particle(NO_DICTIONARY, 2, 3, "가"),
    "0:4": word(NO_DICTIONARY, 4, 6, "숙제", eojeol=1),
    "0:8": word(NO_DICTIONARY, 8, 11, "풀다", "VV", eojeol=2),
    "0:13": word(NO_DICTIONARY, 13, 15, "엄마", eojeol=3),
    "0:17": word(NO_DICTIONARY, 17, 20, "웃다", "VV", eojeol=4),
}

# ---- a fake model that answers the units a call lists -----------------------------------------

UNIT_LINE = re.compile(r"^  (\d+)\. (\S+) \((.+)\)( \[grammar\])?$")
LETTER_LINE = re.compile(r"^       ([a-z])\) (.+)$")


class Listed(NamedTuple):
    """One numbered unit of a call's message."""

    number: int
    dictionary_form: str
    written: str
    grammar: bool
    lettered: dict[str, str]  # letter -> the description of the distinct word under it


def listed_units(messages: list[dict]) -> list[Listed]:
    """The numbered units a call lists, each with the lettered distinct words under it."""
    found: list[Listed] = []
    for line in content_text(messages[-1]["content"]).splitlines():
        if unit := UNIT_LINE.match(line):
            number, dictionary_form, written, grammar = unit.groups()
            found.append(Listed(int(number), dictionary_form, written, bool(grammar), {}))
        elif found and (letter := LETTER_LINE.match(line)):
            found[-1].lettered[letter.group(1)] = letter.group(2)
    return found


def numbers_asked(messages: list[dict]) -> list[int]:
    return [unit.number for unit in listed_units(messages)]


def letter_of(unit: Listed, description_start: str) -> str:
    """The letter of the distinct word whose description starts with `description_start`."""
    (letter,) = [
        letter for letter, text in unit.lettered.items() if text.startswith(description_start)
    ]
    return letter


def meaning_of(unit: Listed) -> str:
    return f"{unit.written} here"


def words_reply(units: list[Listed], extra=lambda unit: {}) -> str:
    """The words call's reply to `units`: a meaning for each, and what `extra` adds (an entry
    letter, a dictionary form, a kind)."""
    entries = [
        {"number": unit.number, "meaning": meaning_of(unit), **extra(unit)} for unit in units
    ]
    return json.dumps({"words": entries})


def glosser(extra=lambda unit: {}, rounds: list[list[Listed]] | None = None):
    """A fake words model that answers every listed unit (`words_reply`); `rounds` gets the
    units of each call."""

    def model(system, messages):
        units = listed_units(messages)
        if rounds is not None:
            rounds.append(units)
        return words_reply(units, extra)

    return model


def fake_calls(tmp_path, model) -> Calls:
    return Calls(
        {GLOSSER: DEFAULT_GLOSSER},
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=model),
    )


def recorded(tmp_path, lexicon, paragraphs, units, model, grammar=None):
    """The record entries of `units` after the words call answered by `model`, and the counts."""
    calls = fake_calls(tmp_path, model)
    words, counts = write_words(calls, lexicon, DEFAULT_LANGUAGES, paragraphs, units, "test")
    return recorded_units(paragraphs, units, lexicon, words, grammar or {}, counts), counts


# ---- numbering, rounds and batches -----------------------------------------------------------


def test_units_are_numbered_in_reading_order_under_their_sentences():
    items = numbered_items(PARAGRAPHS, UNITS, WORDS)
    assert [(i.number, i.word_id, i.surface, i.sentence) for i in items] == [
        (1, "0:0", "아이", 1),
        (2, "0:4", "숙제", 1),
        (3, "0:8", "풀었다", 1),
        (4, "0:13", "엄마", 2),
        (5, "0:17", "웃었다", 2),
    ]
    assert (
        passage_text(PARAGRAPHS)
        == "<passage>\n아이가 숙제를 풀었다. 엄마가 웃었다.\n\n끝.\n</passage>"
    )
    text = units_text(PARAGRAPHS, items)
    assert [[i.number for i in batch] for batch in batches(items, size=2)] == [[1, 2, 3], [4, 5]]
    assert "Sentence 2: 엄마가 웃었다.\n  4. 엄마 (엄마)\n  5. 웃다 (웃었다)" in text


def test_replies_line_up_with_word_ids_and_skipped_units_are_asked_again(tmp_path):
    asked = []

    def model(system, messages):
        numbers = numbers_asked(messages)
        asked.append(numbers)
        answered = numbers if len(asked) > 1 else numbers[:-1]  # the first reply skips one
        return json.dumps({"words": [{"number": n, "meaning": f"m{n}"} for n in answered]})

    calls = fake_calls(tmp_path, model)
    answers, counts = write_words(calls, NO_DICTIONARY, DEFAULT_LANGUAGES, PARAGRAPHS, UNITS, "t")
    assert asked == [[1, 2, 3, 4, 5], [5]]
    assert answers["0:8"] == WordAnswer("m3", None, None, None)
    assert answers["0:17"].meaning == "m5" and "0:2" not in answers
    assert counts == Counter()


def test_a_grammar_point_of_several_units_is_one_entry_for_all_its_grammar_units(tmp_path):
    units = {
        **UNITS,
        "0:10": particle(NO_DICTIONARY, 10, 11, "었", "EP", eojeol=2),
        "0:11": particle(NO_DICTIONARY, 11, 12, "다", "EF", eojeol=2),
    }
    seen = []

    def model(system, messages):
        seen.append(content_text(messages[-1]["content"]))
        number = {unit.dictionary_form: unit.number for unit in listed_units(messages)}
        explanations = [
            {"numbers": [number["가"]], "form": "이/가", "meaning": "subject marker"},
            # a construction of the verb and both endings; the word itself gets no grammar entry
            {
                "numbers": [number["풀다"], number["었"], number["다"]],
                "form": "-었다",
                "meaning": "did",
            },
        ]
        return json.dumps({"explanations": explanations})

    grammar = write_grammar(fake_calls(tmp_path, model), PARAGRAPHS, units, "test")
    assert "2. 가 (가) [grammar]" in seen[0] and "1. 아이 (아이)" in seen[0]
    assert set(grammar) == {"0:2", "0:10", "0:11"}
    assert grammar["0:10"] == grammar["0:11"]
    assert grammar["0:11"] == {"form": "-었다", "meaning": "did", "group": ["0:8", "0:10", "0:11"]}
    assert grammar["0:2"] == {"form": "이/가", "meaning": "subject marker", "group": ["0:2"]}


def test_the_commands_with_one_role_take_its_settings_like_the_loop():
    """`--role ROLE.SETTING=VALUE` on meanings, breaks and quiz-filter: the provider and model of
    every model call are settings, and a setting of a role the command does not have is refused."""
    from leveler.cli import build_parser
    from leveler.rewrite.breaks import DEFAULT_SEGMENTER, SEGMENTER
    from leveler.rewrite.roles import role_overrides, roles_with

    parser = build_parser()
    endpoint = ["--role", "{0}.provider=openrouter", "--role", "{0}.model=some/model"]
    commands = {
        GLOSSER: ["meanings", "book", "--chapter", "0"],
        SEGMENTER: ["breaks", "book"],
        "quiz_filter": ["quiz-filter", "run"],
    }
    defaults = {GLOSSER: {GLOSSER: DEFAULT_GLOSSER}, SEGMENTER: {SEGMENTER: DEFAULT_SEGMENTER}}
    for role, command in commands.items():
        role_arguments = [argument.format(role) for argument in endpoint]
        args = parser.parse_args(["rewrite", *command, "--max-cost", "1", *role_arguments])
        chosen = roles_with(
            role_overrides(args.role), *([defaults[role]] if role in defaults else [])
        )
        assert (chosen[role].provider, chosen[role].model) == ("openrouter", "some/model")
    with pytest.raises(Refusal, match="unknown role"):
        roles_with(role_overrides(["rewriter.model=m"]), {GLOSSER: DEFAULT_GLOSSER})


def test_the_words_instructions_name_the_languages_of_the_reading():
    system = words_system(Languages(book="English", reading="Korean", explaining="English"))
    assert "a learner of Korean sees" in system and "as used here, in English" in system
    assert "{" not in system  # every placeholder is filled
    assert set(WORDS_SCHEMA["properties"]) == {"words"}
    with pytest.raises(ValueError, match="no meaning examples in 'Dutch'"):
        words_system(Languages(book="Korean", reading="Korean", explaining="Dutch"))


# --- calls that do not depend on each other go out together ------------------------------------

WAIT_SECONDS = 5  # a failing test fails on an assertion after this long, it does not hang


def two_word_chunks(monkeypatch):
    """Chunks of the five words: [1, 2, 3] and [4, 5]."""
    monkeypatch.setattr(meanings_module, "batches", lambda items: batches(items, size=2))


def plain_words(tmp_path, model) -> dict[str, WordAnswer]:
    """The words call on the made-up passage, answered by `model`."""
    calls = fake_calls(tmp_path, model)
    return write_words(calls, NO_DICTIONARY, DEFAULT_LANGUAGES, PARAGRAPHS, UNITS, "test")[0]


def test_the_chunks_of_a_round_are_asked_at_once_and_merged_in_chunk_order(monkeypatch, tmp_path):
    """The first chunk's reply is held until the second chunk's reply has been given: a serial
    order would time out; the result is what the serial order gave."""
    two_word_chunks(monkeypatch)
    second_answered = threading.Event()

    def model(system, messages):
        numbers = numbers_asked(messages)
        if numbers[0] == 1:
            assert second_answered.wait(WAIT_SECONDS), "the second chunk was not asked meanwhile"
        reply = json.dumps({"words": [{"number": n, "meaning": f"m{n}"} for n in numbers]})
        if numbers[0] == 4:
            second_answered.set()
        return reply

    answers = plain_words(tmp_path, model)
    assert {word_id: answer.meaning for word_id, answer in answers.items()} == {
        "0:0": "m1",
        "0:4": "m2",
        "0:8": "m3",
        "0:13": "m4",
        "0:17": "m5",
    }


def test_the_retry_round_asks_its_chunks_at_once_too(monkeypatch, tmp_path):
    two_word_chunks(monkeypatch)
    rounds = []
    started = threading.Barrier(2, timeout=WAIT_SECONDS)

    def model(system, messages):
        numbers = numbers_asked(messages)
        rounds.append(numbers)
        if len(rounds) <= 2:  # round one: answer only the first unit of each chunk
            answered = numbers[:1]
        else:
            started.wait()  # both retry chunks must be in flight together
            answered = numbers
        return json.dumps({"words": [{"number": n, "meaning": f"m{n}"} for n in answered]})

    answers = plain_words(tmp_path, model)
    assert sorted(answer.meaning for answer in answers.values()) == [f"m{n}" for n in range(1, 6)]
    assert sorted(rounds[2:]) == [[2, 3], [5]]  # the retry asks the skipped units 2, 3 and 5


def test_the_passage_is_not_marked_for_caching(monkeypatch, tmp_path):
    two_word_chunks(monkeypatch)
    seen = []

    def model(system, messages):
        seen.append(messages)
        return json.dumps({"words": []})

    answers = plain_words(tmp_path, model)
    assert seen and all("cache_control" not in json.dumps(messages) for messages in seen)
    # a unit no reply answered has no meaning, and nothing else settled
    assert set(answers.values()) == {WordAnswer(None, None, None, None)}


def test_words_and_grammar_are_written_at_the_same_time(tmp_path):
    """The words call is held until the grammar call has started and the other way round."""
    words_started, grammar_started = threading.Event(), threading.Event()

    def model(system, messages):
        if system == words_system(DEFAULT_LANGUAGES):
            words_started.set()
            assert grammar_started.wait(WAIT_SECONDS), "grammar was not asked meanwhile"
            numbers = numbers_asked(messages)
            return json.dumps({"words": [{"number": n, "meaning": f"m{n}"} for n in numbers]})
        assert system == GRAMMAR_SYSTEM
        grammar_started.set()
        assert words_started.wait(WAIT_SECONDS), "words were not asked meanwhile"
        explanations = [{"numbers": [2], "form": "이/가", "meaning": "subject"}]
        return json.dumps({"explanations": explanations})

    record = write_section_record(
        fake_calls(tmp_path, model),
        NO_DICTIONARY,
        DEFAULT_LANGUAGES,
        "a" * 16,
        PARAGRAPHS,
        UNITS,
        "test",
    )
    assert list(record.units) == list(UNITS)  # every position, in reading order
    subject = record.units["0:2"]
    assert (subject.kind, subject.meaning) == (KIND_GRAMMAR, "subject")
    assert (subject.construction.form, subject.construction.group) == ("이/가", ("0:2",))
    meanings = [unit.meaning for unit in record.units.values() if unit.kind != KIND_GRAMMAR]
    assert meanings == ["m1", "m2", "m3", "m4", "m5"]
    assert (record.text_version, record.languages) == ("a" * 16, DEFAULT_LANGUAGES)
    assert (record.model, record.prompt_version) == (DEFAULT_GLOSSER.model, PROMPT_VERSION)
    assert record.counts["positions"] == 6 and record.counts["content_positions"] == 5
    assert record.counts["grammar_without_explanation"] == 0


def test_an_error_in_one_chunk_reaches_the_caller_after_the_others_finished(monkeypatch, tmp_path):
    two_word_chunks(monkeypatch)
    finished = []

    def model(system, messages):
        numbers = numbers_asked(messages)
        if numbers[0] == 1:
            raise ProviderError("refused", PERMANENT)
        finished.append(numbers)
        return json.dumps({"words": []})

    with pytest.raises(ProviderError, match="refused"):
        plain_words(tmp_path, model)
    assert finished == [[4, 5]]


# ---- what the code does with the words call's answers ----------------------------------------

CHILD = DictionaryEntry("30001", "아이", "명사", 1, "초급", ("child", "kid"))
# two nouns of one headword: the advanced one comes first in the dictionary
MESH = DictionaryEntry(
    "41542", "눈", "명사", 3, "고급", ("mesh",), "The gap between the threads of a net."
)
SNOW = DictionaryEntry(
    "20198",
    "눈",
    "명사",
    4,
    "초급",
    ("snow",),
    "White flakes of ice that fall from the sky in winter when it is very cold outside.",
)
WRITE = DictionaryEntry("65172", "쓰다", "동사", 1, "초급", ("write",))
WEAR = DictionaryEntry("65173", "쓰다", "동사", 2, "초급", ("wear", "put on"))
BITTER = DictionaryEntry("16488", "쓰다", "형용사", 4, "초급", ("bitter",))
WIND = DictionaryEntry("50001", "바람", "명사", 1, "초급", ("wind",))
PINWHEEL = DictionaryEntry("50002", "바람개비", "명사", 1, "중급", ("pinwheel",))
PERSON = Entry("사람", tags.NOUN, 40, "test", {"test": 40}, {})  # in the word list only
DICTIONARY = dictionary_lexicon(
    CHILD, MESH, SNOW, WRITE, WEAR, BITTER, WIND, PINWHEEL, rows=(PERSON,)
)

SNOWY = ["아이가 눈을 보았다."]


def snowy_units(snow_analysed_as: str = "눈", child_analysed_as: str = "아이") -> dict:
    """The units of `SNOWY`; the analysis can be given a wrong dictionary form."""
    return {
        "0:0": word(DICTIONARY, 0, 2, child_analysed_as),
        "0:2": particle(DICTIONARY, 2, 3, "가"),
        "0:4": word(DICTIONARY, 4, 5, snow_analysed_as, eojeol=1),
        "0:5": particle(DICTIONARY, 5, 6, "을", "JKO", eojeol=1),
        "0:7": word(DICTIONARY, 7, 10, "보다", "VV", eojeol=2),
    }


def for_written(answers: dict[str, dict]):
    """What a fake words model adds to its answer, by the unit's written form."""
    return lambda unit: answers.get(unit.written, {})


def test_the_prompt_letters_the_distinct_words_only_under_a_word_with_several():
    items = numbered_items(SNOWY, snowy_units(), WORDS, DICTIONARY)
    assert [len(item.candidates) for item in items] == [1, 2, 0]
    assert units_text(SNOWY, items) == (
        "<units>\n"
        "Sentence 1: 아이가 눈을 보았다.\n"
        "  1. 아이 (아이)\n"
        "  2. 눈 (눈)\n"
        "       a) mesh — The gap between the threads of a net.\n"
        "       b) snow — White flakes of ice that fall from the sky in winter when it is…\n"
        "  3. 보다 (보았다)\n"
        "</units>"
    )
    # without a lexicon (the grammar call) nothing is lettered
    assert "a)" not in units_text(SNOWY, numbered_items(SNOWY, snowy_units(), GRAMMAR))


def test_a_lettered_word_is_described_by_all_its_entries_and_equivalents():
    equivalents = tuple(f"sense{number}" for number in range(8))
    entries = [
        DictionaryEntry("1", "말", "명사", 1, "초급", equivalents, "What is said.", "key"),
        DictionaryEntry("2", "말", "의존 명사", 2, "초급", ("end",), "The last days.", "key"),
    ]
    (many,) = distinct_words(entries)
    assert candidate_description(many) == (
        "sense0; sense1; sense2; sense3; sense4; sense5; sense6; sense7 — What is said."
        " | end — The last days."
    )
    (child,) = distinct_words([CHILD])
    assert candidate_description(child) == "child; kid"  # no definition: the equivalents alone


def test_a_letter_settles_the_distinct_word(tmp_path):
    choose_mesh = for_written({"눈": {"entry": "a"}})
    entries, counts = recorded(tmp_path, DICTIONARY, SNOWY, snowy_units(), glosser(choose_mesh))
    mesh = entries["0:4"]
    assert DICTIONARY.words.default("눈", tags.NOUN) == SNOW.identity  # not what code gives
    assert (mesh.word, mesh.decided_by, mesh.kind) == (MESH.identity, BY_MODEL, KIND_WORD)
    assert (mesh.meaning, mesh.dictionary_form, mesh.analysed_as) == ("눈 here", "눈", None)
    assert counts["distinct_word_chosen_by_model"] == 1
    assert counts["positions_with_several_distinct_words"] == 1
    assert counts["content_positions"] == 3


@pytest.mark.parametrize(
    ("answer", "asked", "not_offered"),
    [
        ({"entry": "none"}, 1, 0),  # the dictionary has no other word of that form to offer
        ({}, 3, 0),
        ({"entry": "c"}, 3, 3),
        ({"entry": "A)"}, 3, 3),
    ],
)
def test_without_an_offered_letter_the_word_stays_the_most_basic_one_and_keeps_its_meaning(
    tmp_path, answer, asked, not_offered
):
    rounds = []
    model = glosser(for_written({"눈": answer}), rounds)
    entries, counts = recorded(tmp_path, DICTIONARY, SNOWY, snowy_units(), model)
    snow = entries["0:4"]
    assert (snow.word, snow.decided_by, snow.kind) == (SNOW.identity, BY_DEFAULT, KIND_WORD)
    assert snow.meaning == "눈 here"  # the popup still shows what the model wrote
    assert counts["distinct_word_left_at_default"] == 1
    assert counts["distinct_word_chosen_by_model"] == 0
    assert (len(rounds), counts["entry_not_offered"]) == (asked, not_offered)


@pytest.mark.parametrize("first_answer", [{}, {"entry": "c"}])
def test_a_missing_or_not_offered_letter_is_asked_again(tmp_path, first_answer):
    rounds = []

    def choose(unit):
        if unit.written != "눈":
            return {}
        return first_answer if len(rounds) == 1 else {"entry": letter_of(unit, "mesh")}

    entries, _ = recorded(tmp_path, DICTIONARY, SNOWY, snowy_units(), glosser(choose, rounds))
    assert [unit.written for unit in rounds[1]] == ["눈"]
    assert (entries["0:4"].word, entries["0:4"].decided_by) == (MESH.identity, BY_MODEL)


def test_the_reply_format_allows_only_the_letters_of_the_call():
    def entry_format(items):
        return words_schema(items)["properties"]["words"]["items"]["properties"].get("entry")

    child, snow, see = numbered_items(SNOWY, snowy_units(), WORDS, DICTIONARY)
    assert entry_format([child, snow, see]) == {"type": "string", "enum": ["a", "b", "none"]}
    assert entry_format([child, see]) is None


def test_a_word_with_one_distinct_word_is_settled_by_the_dictionary(tmp_path):
    letter_everywhere = glosser(lambda unit: {"entry": "a"})  # ignored where nothing is lettered
    entries, counts = recorded(tmp_path, DICTIONARY, SNOWY, snowy_units(), letter_everywhere)
    child = entries["0:0"]
    assert (child.word, child.decided_by, child.kind) == (CHILD.identity, BY_DICTIONARY, KIND_WORD)
    # a form no dictionary or word list explains: the word spelled so
    seen = entries["0:7"]
    assert (seen.word, seen.decided_by, seen.kind) == (spelled("보다"), BY_DICTIONARY, KIND_UNKNOWN)
    assert (seen.form, seen.end, seen.meaning) == ("보았다", 10, "보았다 here")
    # a grammar unit is no distinct word
    assert (entries["0:2"].kind, entries["0:2"].word) == (KIND_GRAMMAR, None)
    assert counts["distinct_word_chosen_by_model"] == 1  # the lettered 눈 alone


BITTER_MEDICINE = ["약이 썼다."]


def test_a_word_that_is_none_of_the_listed_ones_is_asked_again_with_every_word_of_its_form(
    tmp_path,
):
    """The analysis took the adjective for a verb: the two verbs are listed, the model finds
    neither, and the second round lists the words of every word class."""
    units = {
        "0:0": word(DICTIONARY, 0, 1, "약"),
        "0:1": particle(DICTIONARY, 1, 2, "이"),
        "0:3": word(DICTIONARY, 3, 5, "쓰다", "VV", eojeol=1),
    }
    rounds = []

    def choose(unit):
        if not unit.lettered:
            return {}
        return {"entry": letter_of(unit, "bitter") if len(unit.lettered) == 3 else "none"}

    entries, counts = recorded(
        tmp_path, DICTIONARY, BITTER_MEDICINE, units, glosser(choose, rounds)
    )
    first, second = rounds
    assert [list(unit.lettered.values()) for unit in first] == [[], ["write", "wear; put on"]]
    assert [(unit.written, list(unit.lettered.values())) for unit in second] == [
        ("썼다", ["write", "wear; put on", "bitter"])
    ]
    bitter = entries["0:3"]
    assert (bitter.word, bitter.decided_by) == (BITTER.identity, BY_MODEL)
    assert bitter.meaning == "썼다 here"  # the first round's meaning stands
    assert counts["distinct_word_chosen_by_model"] == 1


def test_a_corrected_dictionary_form_with_several_distinct_words_is_asked_again_with_letters(
    tmp_path,
):
    rounds = []

    def correct(unit):
        if unit.written != "눈":
            return {}
        if unit.lettered:  # the second round: the corrected form, lettered
            return {"entry": letter_of(unit, "mesh")}
        return {"dictionary_form": "눈"}

    units = snowy_units(snow_analysed_as="누")
    entries, counts = recorded(tmp_path, DICTIONARY, SNOWY, units, glosser(correct, rounds))
    first, second = rounds
    assert [(unit.dictionary_form, len(unit.lettered)) for unit in first] == [
        ("아이", 0),
        ("누", 0),
        ("보다", 0),
    ]
    assert [(unit.number, unit.dictionary_form, len(unit.lettered)) for unit in second] == [
        (2, "눈", 2)
    ]
    mesh = entries["0:4"]
    assert (mesh.dictionary_form, mesh.analysed_as) == ("눈", "누")
    assert (mesh.word, mesh.decided_by, mesh.kind) == (MESH.identity, BY_MODEL, KIND_WORD)
    assert counts["dictionary_form_corrected"] == 1
    assert counts["distinct_word_chosen_by_model"] == 1
    assert counts["dictionary_form_refused"] == 0


def test_a_corrected_form_whose_word_the_second_round_leaves_open_is_the_most_basic_word(tmp_path):
    correct = for_written({"눈": {"dictionary_form": "눈", "entry": "none"}})
    units = snowy_units(snow_analysed_as="누")
    entries, counts = recorded(tmp_path, DICTIONARY, SNOWY, units, glosser(correct))
    snow = entries["0:4"]
    assert (snow.dictionary_form, snow.analysed_as) == ("눈", "누")
    assert (snow.word, snow.decided_by) == (SNOW.identity, BY_DEFAULT)
    assert counts["distinct_word_left_at_default"] == 1


@pytest.mark.parametrize(
    ("given", "word_identity"),
    [("아이", CHILD.identity), ("사람", spelled("사람"))],  # in the dictionary; in the word list
)
def test_a_corrected_dictionary_form_the_lexicon_knows_is_taken(tmp_path, given, word_identity):
    rounds = []
    correct = for_written({"아이": {"dictionary_form": given}, "눈": {"entry": "b"}})
    units = snowy_units(child_analysed_as="아")
    entries, counts = recorded(tmp_path, DICTIONARY, SNOWY, units, glosser(correct, rounds))
    taken = entries["0:0"]
    assert (taken.dictionary_form, taken.analysed_as, taken.form) == (given, "아", "아이")
    assert (taken.word, taken.decided_by, taken.kind) == (word_identity, BY_MODEL, KIND_WORD)
    assert counts["dictionary_form_corrected"] == 1
    assert len(rounds) == 1  # one distinct word: nothing is left to ask


@pytest.mark.parametrize("given", ["눙", "눈 속"])  # no such word; a phrase
def test_a_corrected_dictionary_form_the_lexicon_does_not_know_is_refused_and_counted(
    tmp_path, given
):
    rounds = []
    correct = for_written({"눈": {"dictionary_form": given}})
    units = snowy_units(snow_analysed_as="누")
    entries, counts = recorded(tmp_path, DICTIONARY, SNOWY, units, glosser(correct, rounds))
    kept = entries["0:4"]
    assert (kept.dictionary_form, kept.analysed_as) == ("누", None)  # the analysis stays
    assert (kept.word, kept.decided_by, kept.kind) == (spelled("누"), BY_DICTIONARY, KIND_UNKNOWN)
    assert kept.meaning == "눈 here"
    assert counts["dictionary_form_refused"] == 1 and counts["dictionary_form_corrected"] == 0
    assert len(rounds) == 1


VISITOR = ["토리나가 아이를 보았다."]


def visitor_units() -> dict:
    return {
        "0:0": word(DICTIONARY, 0, 3, "토리나"),  # a form the dictionary does not have
        "0:3": particle(DICTIONARY, 3, 4, "가"),
        "0:5": word(DICTIONARY, 5, 7, "아이", eojeol=1),
        "0:7": particle(DICTIONARY, 7, 8, "를", "JKO", eojeol=1),
        "0:9": word(DICTIONARY, 9, 12, "보다", "VV", eojeol=2),
    }


@pytest.mark.parametrize(
    ("said", "kind", "gloss"),
    [("name", KIND_NAME, None), ("invented", KIND_INVENTED, "토리나 here")],
)
def test_a_name_or_invented_word_is_taken_for_a_form_the_dictionary_lacks(
    tmp_path, said, kind, gloss
):
    say = for_written({"토리나": {"kind": said}})
    entries, counts = recorded(tmp_path, DICTIONARY, VISITOR, visitor_units(), glosser(say))
    found = entries["0:0"]
    assert (found.kind, found.word, found.decided_by) == (kind, None, BY_MODEL)
    assert (found.meaning, found.gloss) == ("토리나 here", gloss)
    # shown and counted like a listed name: a name to tap, no distinct word of the learner
    assert found.tappable_kind == tags.KIND_NAME and found.scored_words == ()
    resolved = found.resolved(DICTIONARY)
    assert (resolved.unit.category, resolved.word) == (tags.PROPER, "")
    assert counts[f"{said}_found_by_model"] == 1
    assert counts["kind_refused_dictionary_word"] == 0


@pytest.mark.parametrize("said", ["name", "invented"])
def test_a_dictionary_word_called_a_name_stays_a_word_and_the_refusal_is_counted(tmp_path, said):
    say = for_written({"아이": {"kind": said}})
    entries, counts = recorded(tmp_path, DICTIONARY, VISITOR, visitor_units(), glosser(say))
    child = entries["0:5"]
    assert (child.kind, child.word, child.decided_by) == (KIND_WORD, CHILD.identity, BY_DICTIONARY)
    assert child.tappable_kind == tags.KIND_CONTENT and child.gloss is None
    assert counts["kind_refused_dictionary_word"] == 1
    assert counts[f"{said}_found_by_model"] == 0


PINWHEEL_TURNS = ["바람개비가 돌았다."]


def pinwheel_units() -> dict:
    """The analysis cut the written word 바람개비 in two."""
    return {
        "0:0": word(DICTIONARY, 0, 2, "바람"),
        "0:2": word(DICTIONARY, 2, 4, "개비"),
        "0:4": particle(DICTIONARY, 4, 5, "가"),
        "0:6": word(DICTIONARY, 6, 9, "돌다", "VV", eojeol=1),
    }


def test_a_part_is_joined_to_the_touching_unit_before_it(tmp_path):
    say = for_written({"개비": {"kind": "part"}})
    # a grammar point the grammar call spread over the part and the particle
    grammar = {"0:4": {"form": "이/가", "meaning": "subject marker", "group": ["0:2", "0:4"]}}
    entries, counts = recorded(
        tmp_path, DICTIONARY, PINWHEEL_TURNS, pinwheel_units(), glosser(say), grammar
    )
    assert list(entries) == ["0:0", "0:4", "0:6"]  # the part's own position is gone
    whole = entries["0:0"]
    assert (whole.form, whole.end) == ("바람개비", 4)  # one entry over both spans
    assert (whole.dictionary_form, whole.analysed_as) == ("바람개비", "바람")
    assert (whole.word, whole.decided_by, whole.kind) == (PINWHEEL.identity, BY_MODEL, KIND_WORD)
    assert whole.meaning == "바람 here"  # the head's meaning: the part gave no dictionary form
    assert whole.analysis.morphemes == (("바람", "NNG", 0, 2), ("개비", "NNG", 2, 4))
    # the grammar point names the unit the part became
    assert entries["0:4"].construction.group == ("0:0", "0:4")
    assert counts["joined_to_the_word_before"] == 1 and counts["content_positions"] == 2


def test_a_part_that_names_the_whole_words_dictionary_form_gives_its_meaning(tmp_path):
    say = for_written({"개비": {"kind": "part", "dictionary_form": "바람개비"}})
    entries, _ = recorded(tmp_path, DICTIONARY, PINWHEEL_TURNS, pinwheel_units(), glosser(say))
    whole = entries["0:0"]
    assert (whole.form, whole.dictionary_form, whole.word) == (
        "바람개비",
        "바람개비",
        PINWHEEL.identity,
    )
    assert whole.meaning == "개비 here"


def test_a_part_that_does_not_touch_the_unit_before_it_stays_a_unit_of_its_own(tmp_path):
    paragraphs = ["바람 개비가 돌았다."]
    units = {
        "0:0": word(DICTIONARY, 0, 2, "바람"),
        "0:3": word(DICTIONARY, 3, 5, "개비", eojeol=1),
        "0:5": particle(DICTIONARY, 5, 6, "가", eojeol=1),
        "0:7": word(DICTIONARY, 7, 10, "돌다", "VV", eojeol=2),
    }
    say = for_written({"바람": {"kind": "part"}, "개비": {"kind": "part"}})
    entries, counts = recorded(tmp_path, DICTIONARY, paragraphs, units, glosser(say))
    assert list(entries) == list(units)
    # the first unit of a block has no unit before it; the second does not touch the first
    assert (entries["0:0"].form, entries["0:0"].word) == ("바람", WIND.identity)
    assert (entries["0:3"].form, entries["0:3"].word) == ("개비", spelled("개비"))
    assert counts["joined_to_the_word_before"] == 0 and counts["content_positions"] == 3


# ---- one call made again: the other call's answers are kept ------------------------------------


def section_model(label: str):
    """A fake glosser for both calls: every word means "<written> <label>", every grammar
    piece is its own point explained as "<form> <label>"."""

    def model(system, messages):
        units = listed_units(messages)
        if system == GRAMMAR_SYSTEM:
            explanations = [
                {
                    "numbers": [unit.number],
                    "form": unit.dictionary_form,
                    "meaning": f"{unit.dictionary_form} {label}",
                }
                for unit in units
                if unit.grammar
            ]
            return json.dumps({"explanations": explanations})
        entries = [{"number": unit.number, "meaning": f"{unit.written} {label}"} for unit in units]
        return json.dumps({"words": entries})

    return model


def section_record(tmp_path, label, units=None, **options):
    return write_section_record(
        fake_calls(tmp_path, section_model(label)),
        DICTIONARY,
        DEFAULT_LANGUAGES,
        "a" * 16,
        SNOWY,
        units or snowy_units(),
        "test",
        **options,
    )


EMPTY = json.dumps({"words": [], "explanations": []})
UNUSABLE = {  # replies that leave every unit of a call without an answer
    "missing": EMPTY,
    "broken": '{"words": [{"number": 1, "mea',
    "cut off": Completion('{"words": [', "m", "max_tokens", {}),
}


def unusable_first(reply, rounds: int, asked: list[str]):
    """A model whose first `rounds` replies to each of the two calls are `reply`; `asked` gets
    the system prompt of every call."""

    def model(system, messages):
        asked.append(system)
        return reply if asked.count(system) <= rounds else section_model("late")(system, messages)

    return model


def record_from(calls: Calls, units: dict):
    return write_section_record(
        calls, DICTIONARY, DEFAULT_LANGUAGES, "a" * 16, SNOWY, units, "test"
    )


@pytest.mark.parametrize("reply", UNUSABLE.values(), ids=UNUSABLE)
@pytest.mark.parametrize("rounds", [1, 2])
def test_an_unusable_reply_is_asked_again_like_a_missing_answer(tmp_path, reply, rounds):
    asked: list[str] = []
    units = {k: unit for k, unit in snowy_units().items() if k != "0:4"}  # no lettered word
    record = record_from(fake_calls(tmp_path, unusable_first(reply, rounds, asked)), units)
    assert all(unit.meaning.endswith(" late") for unit in record.units.values())
    assert missing_explanations(record) is None
    assert Counter(asked) == {words_system(DEFAULT_LANGUAGES): rounds + 1,
                              GRAMMAR_SYSTEM: rounds + 1}  # fmt: skip


def test_a_name_first_answered_in_the_second_round_is_still_taken_as_a_name(tmp_path):
    rounds = []
    answer = glosser(for_written({"토리나": {"kind": "name"}}), rounds)

    def model(system, messages):
        reply = answer(system, messages)
        return reply if len(rounds) > 1 else UNUSABLE["broken"]

    entries, _ = recorded(tmp_path, DICTIONARY, VISITOR, visitor_units(), model)
    assert entries["0:0"].kind == KIND_NAME


def test_a_ceiling_reached_after_the_first_round_keeps_the_answers_there_are(tmp_path):
    def model(system, messages):
        entries = [{"number": 1, "meaning": "child"}]
        return Completion(json.dumps({"words": entries}), "m", "end_turn", {"cost_usd": 0.1})

    calls = fake_calls(tmp_path, model)
    calls.budget = SpendCeiling(0.15)  # room for one call
    answers, _ = write_words(calls, NO_DICTIONARY, DEFAULT_LANGUAGES, PARAGRAPHS, UNITS, "test")
    assert answers["0:0"].meaning == "child" and answers["0:4"].meaning is None
    assert calls.budget.spent == pytest.approx(0.1)


def test_a_form_of_address_is_not_counted_as_lacking_an_explanation(tmp_path):
    units = snowy_units()
    title = units["0:2"]
    resolved = replace(title.resolved, unit=replace(title.resolved.unit, is_title=True))
    units["0:2"] = title._replace(resolved=resolved, kind=tags.KIND_TITLE)
    record = section_record(tmp_path, "first", units)
    assert record.units["0:2"].title and record.units["0:2"].meaning is None
    assert record.counts["forms_of_address"] == 1
    assert record.counts["grammar_without_explanation"] == 0
    assert missing_explanations(record) is None


def meanings_of(record) -> dict[str, str | None]:
    return {word_id: unit.meaning for word_id, unit in record.units.items()}


def test_one_call_made_again_keeps_the_other_calls_answers(tmp_path):
    first = section_record(tmp_path, "first")
    assert meanings_of(first) == {
        "0:0": "아이 first",
        "0:2": "가 first",
        "0:4": "눈 first",
        "0:5": "을 first",
        "0:7": "보았다 first",
    }
    words_again = section_record(tmp_path, "again", kinds=[WORDS], kept=first)
    assert meanings_of(words_again) == {
        "0:0": "아이 again",
        "0:2": "가 first",
        "0:4": "눈 again",
        "0:5": "을 first",
        "0:7": "보았다 again",
    }
    assert words_again.units["0:2"].construction == first.units["0:2"].construction
    # the grammar alone: every other entry stays as the kept record has it
    grammar_again = section_record(tmp_path, "again", kinds=[GRAMMAR], kept=first)
    assert meanings_of(grammar_again) == {
        "0:0": "아이 first",
        "0:2": "가 again",
        "0:4": "눈 first",
        "0:5": "을 again",
        "0:7": "보았다 first",
    }
    assert grammar_again.units["0:0"] == first.units["0:0"]


def test_a_first_record_needs_both_calls_and_a_kept_record_of_the_same_text(tmp_path):
    with pytest.raises(ValueError, match="a first record needs both calls"):
        section_record(tmp_path, "first", kinds=[WORDS])
    with pytest.raises(ValueError, match="unknown calls"):
        section_record(tmp_path, "first", kinds=["names"])
    first = section_record(tmp_path, "first")
    other_text = replace(first, text_version="b" * 16)
    with pytest.raises(ValueError, match="the kept record is of another text"):
        section_record(tmp_path, "again", kinds=[WORDS], kept=other_text)


# ---- the command: a text's record is written once ----------------------------------------------


class MeaningsCommand:
    """`leveler rewrite meanings` on a made-up book in a private repository of its own, with a
    fake model whose answers carry `label`."""

    def __init__(self, tmp_path, lexicon_path, monkeypatch) -> None:
        self.private = current_format_repo(tmp_path / "private")
        self.book = self.private / "books" / "story" / "book.md"
        self.book.parent.mkdir(parents=True)
        self.book.write_text("# 장\n\n아이가 학교에 갔다.", encoding="utf-8")
        self.lexicon_path = lexicon_path
        self.settings = tmp_path
        self.label = "first"
        self.asked: list[str] = []  # the system prompt of every call made
        monkeypatch.setattr(
            roles,
            "make_provider",
            lambda name, model, **options: FakeProvider(model, fn=self.reply),
        )

    def reply(self, system, messages):
        self.asked.append(system)
        return section_model(self.label)(system, messages)

    def run(self, *extra: str) -> None:
        from leveler.cli import main

        arguments = ["rewrite", "meanings", "story", "--chapter", "0", "--max-cost", "1"]
        arguments += ["--private-repo", str(self.private), "--lexicon", str(self.lexicon_path)]
        arguments += ["--observations", str(self.settings / "no-observations.jsonl")]
        arguments += ["--facts", str(self.settings / "no-facts.json")]
        arguments += ["--cache-dir", str(self.settings / "cache")]
        main([*arguments, *extra])

    @property
    def file(self):
        return record_file(self.book, 0)


def test_the_meanings_command_writes_a_texts_record_once(
    tmp_path, lexicon_path, monkeypatch, capsys
):
    command = MeaningsCommand(tmp_path, lexicon_path, monkeypatch)
    command.run()
    written = capsys.readouterr().out
    record = stored_record(command.book, 0)
    assert f"chapter 0: {len(record.units)} positions -> {command.file}" in written
    assert command.file == command.book.parent / "words" / "00.json"
    assert sorted(set(command.asked)) == sorted([words_system(DEFAULT_LANGUAGES), GRAMMAR_SYSTEM])
    assert (record.model, record.prompt_version) == (DEFAULT_GLOSSER.model, PROMPT_VERSION)
    assert record.languages == DEFAULT_LANGUAGES
    by_form = {unit.form: unit for unit in record.units.values()}
    assert by_form["학교"].meaning == "학교 first" and by_form["학교"].kind == KIND_WORD
    assert by_form["에"].meaning == "에 first" and by_form["에"].kind == KIND_GRAMMAR
    assert all(unit.meaning is not None for unit in record.units.values())
    folder = command.file.parent
    assert sorted(path.name for path in folder.iterdir()) == ["00.json", "calls", "prompts"]
    assert sorted(str(path.relative_to(folder)) for path in folder.rglob("*.jsonl")) == [
        "calls/story/0/grammar.jsonl",
        "calls/story/0/words.jsonl",
    ]

    # a second run asks the model nothing and leaves the file as it is
    stored = (command.file.read_bytes(), command.file.stat().st_mtime_ns)
    calls_made = len(command.asked)
    command.label = "second"
    command.run()
    assert "chapter 0: its text has its record" in capsys.readouterr().out
    assert len(command.asked) == calls_made
    assert (command.file.read_bytes(), command.file.stat().st_mtime_ns) == stored


def test_the_meanings_command_run_again_after_a_failure_pays_for_each_batch_once(
    tmp_path, lexicon_path, monkeypatch
):
    command = MeaningsCommand(tmp_path, lexicon_path, monkeypatch)
    command.book.write_text("# 장\n\n아이가 학교에 갔다. 엄마가 웃었다.", encoding="utf-8")
    monkeypatch.setattr(meanings_module, "batches", lambda items: batches(items, size=2))
    broken = [True]
    paid: list[tuple[str, str]] = []  # (system prompt, units) of every call answered

    def reply(system, messages):
        units = content_text(messages[-1]["content"]).split("<units>")[1]
        if broken[0] and system != GRAMMAR_SYSTEM and "Sentence 2" in units:
            raise ProviderError("overloaded", PERMANENT)
        paid.append((system, units))
        return section_model("first")(system, messages)

    monkeypatch.setattr(command, "reply", reply)
    with pytest.raises(ProviderError, match="overloaded"):
        command.run()  # two batches of words, the second fails
    before = len(paid)
    assert before and not command.file.exists()

    broken[0] = False
    command.run()
    assert len(paid) == before + 1 and len(set(paid)) == len(paid)
    assert all(unit.meaning is not None for unit in stored_record(command.book, 0).units.values())

    command.run("--remake")  # new answers on purpose: every batch is asked again
    assert len(paid) == 2 * (before + 1)


@pytest.mark.parametrize("reply", UNUSABLE.values(), ids=UNUSABLE)
def test_explanations_missing_after_three_rounds_are_noted_and_the_record_is_kept(
    tmp_path, lexicon_path, monkeypatch, capsys, reply
):
    command = MeaningsCommand(tmp_path, lexicon_path, monkeypatch)
    info = {"source_book": "source", "run": "reading", "sections": [{"id": "ch00-s01-x"}]}
    (command.book.parent / "rewrite.json").write_text(json.dumps(info), encoding="utf-8")
    asked: list[str] = []
    monkeypatch.setattr(command, "reply", unusable_first(reply, 99, asked))
    command.run()
    assert Counter(asked) == {words_system(DEFAULT_LANGUAGES): 3, GRAMMAR_SYSTEM: 3}
    record = stored_record(command.book, 0)
    assert record.model == DEFAULT_GLOSSER.model
    assert all(unit.meaning is None for unit in record.units.values())
    (line,) = read_outcomes(command.private, "source")
    assert (line["part"], line["section"], line["outcome"]) == ("record", "ch00-s01-x", INCOMPLETE)
    assert (
        line["reason"] == missing_explanations(record) and line["reason"] in capsys.readouterr().err
    )


def test_the_meanings_command_remakes_a_record_only_when_told_and_says_what_changed(
    tmp_path, lexicon_path, monkeypatch, capsys
):
    command = MeaningsCommand(tmp_path, lexicon_path, monkeypatch)
    command.run()
    first = stored_record(command.book, 0)
    calls_made = len(command.asked)
    capsys.readouterr()

    command.label = "remade"
    command.run("--remake")
    printed = capsys.readouterr().out
    assert len(command.asked) > calls_made  # the model is asked again
    remade = stored_record(command.book, 0)
    assert remade.text_version == first.text_version and list(remade.units) == list(first.units)
    for word_id, unit in remade.units.items():
        before = first.units[word_id].meaning
        assert unit.meaning == before.replace("first", "remade")
        assert f"  {word_id} {unit.form}: meaning {before!r} -> {unit.meaning!r}" in printed
    assert f"  {len(remade.units)} changes to the record of chapter 0" in printed
    # the remade record replaced the first: no other text's record was set aside
    assert not (command.file.parent / "replaced").exists()

    # one call alone: the other call's answers are kept
    calls_made = len(command.asked)
    command.label = "grammar only"
    command.run("--remake", "--kind", "grammar")
    printed = capsys.readouterr().out
    assert set(command.asked[calls_made:]) == {GRAMMAR_SYSTEM}
    grammar_only = stored_record(command.book, 0)
    changed = [
        word_id
        for word_id, unit in grammar_only.units.items()
        if unit.meaning != remade.units[word_id].meaning
    ]
    assert changed == [
        word_id for word_id, unit in remade.units.items() if unit.kind == KIND_GRAMMAR
    ]
    assert f"  {len(changed)} changes to the record of chapter 0" in printed
