"""Meanings in context: numbering by sentence, lining replies up with word ids, one retry."""

import json
import threading
from types import SimpleNamespace

import pytest

from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.rewrite import meanings as meanings_module
from leveler.rewrite.meanings import (
    DEFAULT_GLOSSER,
    GLOSSER,
    GRAMMAR_SYSTEM,
    WORDS,
    WORDS_SYSTEM,
    batches,
    numbered_items,
    passage_text,
    units_text,
    write_both,
    write_grammar,
    write_meanings,
)
from leveler.rewrite.providers import FakeProvider, ProviderError, content_text
from leveler.rewrite.roles import Calls
from leveler.text import tags

PARAGRAPHS = ["아이가 숙제를 풀었다. 엄마가 웃었다.", "끝."]


def unit(start, end, lemma, kind=tags.KIND_CONTENT):
    return SimpleNamespace(start=start, end=end, kind=kind, resolved=SimpleNamespace(lemma=lemma))


UNITS = {
    "0:0": unit(0, 2, "아이"),
    "0:2": unit(2, 3, "가", tags.KIND_GRAMMAR),
    "0:4": unit(4, 6, "숙제"),
    "0:8": unit(8, 11, "풀다"),
    "0:13": unit(13, 15, "엄마"),
    "0:17": unit(17, 20, "웃다"),
}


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
        text = content_text(messages[-1]["content"])
        numbers = [int(line.split(".")[0]) for line in text.splitlines() if line.startswith("  ")]
        asked.append(numbers)
        answered = numbers if len(asked) > 1 else numbers[:-1]  # the first reply skips one
        return json.dumps({"meanings": [{"number": n, "meaning": f"m{n}"} for n in answered]})

    calls = Calls(
        {GLOSSER: DEFAULT_GLOSSER},
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=model),
    )
    meanings = write_meanings(calls, PARAGRAPHS, UNITS, "test")
    assert asked == [[1, 2, 3, 4, 5], [5]]
    assert meanings["0:8"] == {"lemma": "풀다", "surface": "풀었다", "meaning": "m3"}
    assert meanings["0:17"]["meaning"] == "m5" and "0:2" not in meanings


def test_a_grammar_point_of_several_units_is_one_entry_for_all_its_grammar_units(tmp_path):
    units = {
        **UNITS,
        "0:10": unit(10, 11, "었", tags.KIND_GRAMMAR),
        "0:11": unit(11, 12, "다", tags.KIND_GRAMMAR),
    }
    seen = []

    def model(system, messages):
        text = content_text(messages[-1]["content"])
        seen.append(text)
        lines = [line for line in text.splitlines() if line.startswith("  ")]
        number = {line.split(". ")[1].split(" ")[0]: int(line.split(".")[0]) for line in lines}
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

    calls = Calls(
        {GLOSSER: DEFAULT_GLOSSER},
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=model),
    )
    grammar = write_grammar(calls, PARAGRAPHS, units, "test")
    assert "2. 가 (가) [grammar]" in seen[0] and "1. 아이 (아이)" in seen[0]
    assert set(grammar) == {"0:2", "0:10", "0:11"}
    shared = ("form", "meaning", "group")
    assert [grammar["0:10"][key] for key in shared] == [grammar["0:11"][key] for key in shared]
    assert grammar["0:11"]["group"] == ["0:8", "0:10", "0:11"]
    assert grammar["0:2"]["group"] == ["0:2"] and grammar["0:2"]["form"] == "이/가"


def test_the_commands_with_one_role_take_its_settings_like_the_loop():
    """`--role ROLE.SETTING=VALUE` on meanings, breaks and quiz-filter: the provider and model of
    every model call are settings, and a setting of a role the command does not have is refused."""
    import pytest

    from leveler.cli import build_parser
    from leveler.rewrite.breaks import DEFAULT_SEGMENTER, SEGMENTER
    from leveler.rewrite.cli import _role_overrides
    from leveler.rewrite.roles import roles_with

    parser = build_parser()
    endpoint = ["--role", "{0}.provider=openrouter", "--role", "{0}.model=some/model"]
    commands = {
        GLOSSER: ["meanings", "book", "--chapter", "0", "--kind", "words"],
        SEGMENTER: ["breaks", "book"],
        "quiz_filter": ["quiz-filter", "run"],
    }
    defaults = {GLOSSER: {GLOSSER: DEFAULT_GLOSSER}, SEGMENTER: {SEGMENTER: DEFAULT_SEGMENTER}}
    for role, command in commands.items():
        role_arguments = [argument.format(role) for argument in endpoint]
        args = parser.parse_args(["rewrite", *command, "--max-cost", "1", *role_arguments])
        roles = roles_with(
            _role_overrides(args.role), *([defaults[role]] if role in defaults else [])
        )
        assert (roles[role].provider, roles[role].model) == ("openrouter", "some/model")
    with pytest.raises(SystemExit, match="unknown role"):
        roles_with(_role_overrides(["rewriter.model=m"]), {GLOSSER: DEFAULT_GLOSSER})


# --- calls that do not depend on each other go out together ------------------------------------

WAIT_SECONDS = 5  # a failing test fails on an assertion after this long, it does not hang


def fake_calls(tmp_path, model):
    return Calls(
        {GLOSSER: DEFAULT_GLOSSER},
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=model),
    )


def numbers_asked(messages):
    text = content_text(messages[-1]["content"])
    return [int(line.split(".")[0]) for line in text.splitlines() if line.startswith("  ")]


def two_word_chunks(monkeypatch):
    """Chunks of the five words: [1, 2, 3] and [4, 5]."""
    monkeypatch.setattr(meanings_module, "batches", lambda items: batches(items, size=2))


def test_the_chunks_of_a_round_are_asked_at_once_and_merged_in_chunk_order(monkeypatch, tmp_path):
    """The first chunk's reply is held until the second chunk's reply has been given: a serial
    order would time out; the result is what the serial order gave."""
    two_word_chunks(monkeypatch)
    second_answered = threading.Event()

    def model(system, messages):
        numbers = numbers_asked(messages)
        if numbers[0] == 1:
            assert second_answered.wait(WAIT_SECONDS), "the second chunk was not asked meanwhile"
        reply = json.dumps({"meanings": [{"number": n, "meaning": f"m{n}"} for n in numbers]})
        if numbers[0] == 4:
            second_answered.set()
        return reply

    meanings = write_meanings(fake_calls(tmp_path, model), PARAGRAPHS, UNITS, "test")
    assert {word_id: entry["meaning"] for word_id, entry in meanings.items()} == {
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
        return json.dumps({"meanings": [{"number": n, "meaning": f"m{n}"} for n in answered]})

    meanings = write_meanings(fake_calls(tmp_path, model), PARAGRAPHS, UNITS, "test")
    assert sorted(entry["meaning"] for entry in meanings.values()) == [f"m{n}" for n in range(1, 6)]
    assert sorted(rounds[2:]) == [[2, 3], [5]]  # the retry asks the skipped units 2, 3 and 5


def test_the_passage_is_not_marked_for_caching(monkeypatch, tmp_path):
    two_word_chunks(monkeypatch)
    seen = []

    def model(system, messages):
        seen.append(messages)
        return json.dumps({"meanings": []})

    write_meanings(fake_calls(tmp_path, model), PARAGRAPHS, UNITS, "test")
    assert seen and all("cache_control" not in json.dumps(messages) for messages in seen)


def test_words_and_grammar_are_written_at_the_same_time(tmp_path):
    """The words call is held until the grammar call has started and the other way round."""
    words_started, grammar_started = threading.Event(), threading.Event()

    def model(system, messages):
        if system == WORDS_SYSTEM:
            words_started.set()
            assert grammar_started.wait(WAIT_SECONDS), "grammar was not asked meanwhile"
            numbers = numbers_asked(messages)
            return json.dumps({"meanings": [{"number": n, "meaning": f"m{n}"} for n in numbers]})
        assert system == GRAMMAR_SYSTEM
        grammar_started.set()
        assert words_started.wait(WAIT_SECONDS), "words were not asked meanwhile"
        explanations = [{"numbers": [2], "form": "이/가", "meaning": "subject"}]
        return json.dumps({"explanations": explanations})

    results = write_both(
        fake_calls(tmp_path, model), PARAGRAPHS, UNITS, "test", ["grammar", "words"]
    )
    assert list(results) == ["grammar", "words"]
    assert set(results["grammar"]) == {"0:2"} and results["grammar"]["0:2"]["meaning"] == "subject"
    assert len(results["words"]) == 5


def test_an_error_in_one_chunk_reaches_the_caller_after_the_others_finished(monkeypatch, tmp_path):
    two_word_chunks(monkeypatch)
    finished = []

    def model(system, messages):
        numbers = numbers_asked(messages)
        if numbers[0] == 1:
            raise ProviderError("refused", retryable=False)
        finished.append(numbers)
        return json.dumps({"meanings": []})

    with pytest.raises(ProviderError, match="refused"):
        write_meanings(fake_calls(tmp_path, model), PARAGRAPHS, UNITS, "test")
    assert finished == [[4, 5]]
