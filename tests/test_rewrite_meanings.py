"""Meanings in context: numbering by sentence, lining replies up with word ids, one retry."""

import json
from types import SimpleNamespace

from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.rewrite.meanings import (
    DEFAULT_GLOSSER,
    GLOSSER,
    WORDS,
    batches,
    numbered_items,
    passage_text,
    units_text,
    write_meanings,
)
from leveler.rewrite.providers import FakeProvider, content_text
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
    meanings = write_meanings(calls, PARAGRAPHS, UNITS, WORDS, "test")
    assert asked == [[1, 2, 3, 4, 5], [5]]
    assert meanings["0:8"] == {"lemma": "풀다", "surface": "풀었다", "meaning": "m3"}
    assert meanings["0:17"]["meaning"] == "m5" and "0:2" not in meanings
