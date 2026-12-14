"""The fixed loop of single-purpose tools (rewrite/cycle.py), with a scripted model."""

import json
import random

import numpy as np

from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.rewrite.cycle import (
    CHECK_SYSTEM,
    FIX_SYSTEM,
    NATURALISE_SYSTEM,
    REPLACE_SYSTEM,
    Bench,
    CycleSettings,
    cycle_retelling,
    rated_lines,
    replace_passages,
    sentences,
    unchanged_share,
)
from leveler.rewrite.difficulty import Difficulty, WordTap
from leveler.rewrite.providers import FakeProvider
from leveler.rewrite.roles import Calls, roles_with

SOURCE = ["난해한 낱말이 있었다. 쉬운 말도 있었다.", "“난해한 말이야.” 그가 말했다."]
EASY = ["어려운 낱말이 있었다. 쉬운 말도 있었다.", "“어려운 말이야.” 그가 말했다."]
NATURAL = ["어려운 낱말이 있었다. 쉬운 말도 있었다.", "“어려운 말이야.” 민수가 말했다."]


class Scorer:
    """Every use of 난해한 is one expected tap; nothing else costs anything."""

    def difficulty(self, paragraphs, met_before=()):
        words, taps, starts = [], [], []
        for number, paragraph in enumerate(paragraphs):
            starts.append(len(taps))
            for eojeol in paragraph.split():
                tap = 1.0 if "난해한" in eojeol else 0.0
                words.append(WordTap(number, len(taps), eojeol, eojeol.strip("“”."), tap, tap))
                taps.append(tap)
        return Difficulty(list(paragraphs), starts, np.array(taps), words)


def _bench(tmp_path, model, prose=False, max_cycles=4, fixer="whole"):
    calls = Calls(
        roles_with({}),
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, fn=model),
    )
    settings = CycleSettings(prose=prose, max_cycles=max_cycles, fixer=fixer)
    return Bench(
        calls,
        Scorer(),
        "the reader",
        ("민수",),
        frozenset(),
        "s1",
        SOURCE,
        settings,
        random.Random(1),
    )


def _model(differences_by_check, simplified=EASY):
    """A model that simplifies, naturalises and fixes as scripted; the nth fact check reports
    `differences_by_check[n]` (the last one from then on)."""
    seen = {"checks": 0, "kinds": []}

    def model(system: str, messages: list[dict]) -> str:
        text = messages[-1]["content"]
        if system == CHECK_SYSTEM:
            seen["kinds"].append("check")
            index = min(seen["checks"], len(differences_by_check) - 1)
            seen["checks"] += 1
            return json.dumps({"differences": differences_by_check[index], "note": ""})
        if system.startswith(NATURALISE_SYSTEM[:40]):
            seen["kinds"].append("naturalise")
            assert "<original>" not in text and "<text>" in text
            return json.dumps({"paragraphs": NATURAL})
        if system.startswith(FIX_SYSTEM[:40]):
            seen["kinds"].append("fix")
            assert "<errors>" in text and "the original: " in text
            return json.dumps({"paragraphs": NATURAL})
        seen["kinds"].append("simplify")
        if "Reply in JSON" in system:
            lines = [line for paragraph in simplified for line in sentences(paragraph)]
            return json.dumps(
                {"lines": [{"line": n, "text": line} for n, line in enumerate(lines, 1)]}
            )
        return "\n\n".join(simplified)

    return model, seen


def test_lines_are_rated_by_their_taps_outside_the_keep_words():
    lines = [sentences(paragraph) for paragraph in SOURCE]
    view = rated_lines(Scorer(), lines, frozenset(), numbers=True)
    assert view.splitlines()[0] == "1 MUCH TOO HARD: 난해한 낱말이 있었다."
    assert view.splitlines()[1] == "2 EASY: 쉬운 말도 있었다."
    assert "\n\n3 MUCH TOO HARD: “난해한 말이야.”\n4 EASY: 그가 말했다." in view
    kept = rated_lines(Scorer(), lines, frozenset({"난해한"}), numbers=False)
    assert kept.splitlines()[0] == "EASY: 난해한 낱말이 있었다."


def test_a_closing_quote_stays_with_its_sentence():
    assert sentences(SOURCE[1]) == ["“난해한 말이야.”", "그가 말했다."]


def test_one_cycle_is_enough_when_the_section_is_in_range_and_no_fact_is_wrong(tmp_path):
    model, seen = _model([[]])
    result = cycle_retelling(_bench(tmp_path, model))
    assert seen["kinds"] == ["simplify", "naturalise", "check"]
    assert (result.cycles, result.stopped, result.paragraphs) == (1, "in range", NATURAL)
    assert [step["kind"] for step in result.steps] == ["original", "simplify", "naturalise"]
    assert [step["rate"] for step in result.steps] == [20.0, 0.0, 0.0]
    assert result.steps[2]["unchanged_share"] == 0.8
    assert result.steps[2]["pronouns_per_100_eojeol"] == 0.0


def test_a_serious_difference_is_fixed_and_checked_again(tmp_path):
    wrong = {"kind": "person", "where": "changed", "paragraph": 2, "a": "he", "b": "she"}
    detail = {"kind": "detail", "where": "only_in_a", "paragraph": 1, "a": "x", "b": "nothing"}
    model, seen = _model([[wrong, detail], [detail]])
    result = cycle_retelling(_bench(tmp_path, model))
    assert seen["kinds"] == ["simplify", "naturalise", "check", "fix", "check"]
    assert result.stopped == "in range" and result.cycles == 1
    first, second = result.checks
    assert [d["serious"] for d in first["differences"]] == [True, False]
    assert (first["after"], second["after"]) == ("naturalise", "fix")
    sides = {"a": "left out", "b": "added"}
    assert first["differences"][1]["retelling"] == sides[first["original"]]


def test_cycles_go_on_to_the_cap_while_a_serious_difference_stays_open(tmp_path):
    wrong = {"kind": "meaning", "where": "changed", "paragraph": 1, "a": "x", "b": "y"}
    model, seen = _model([[wrong]])
    result = cycle_retelling(_bench(tmp_path, model, max_cycles=2))
    assert (result.cycles, result.stopped) == (2, "cap")
    assert seen["kinds"] == ["simplify", "naturalise", "check", "fix", "check"] * 2


def test_a_prose_reply_is_read_as_paragraphs_and_a_missing_line_stays(tmp_path):
    model, _ = _model([[]])
    result = cycle_retelling(_bench(tmp_path, model, prose=True))
    assert result.steps[1]["paragraphs"] == EASY

    def partial(system: str, messages: list[dict]) -> str:
        if "Reply in JSON: `lines`" in system:
            return json.dumps({"lines": [{"line": 1, "text": "어려운 낱말이 있었다."}]})
        return model(system, messages)

    result = cycle_retelling(_bench(tmp_path, partial))
    assert result.steps[1]["paragraphs"] == [EASY[0], SOURCE[1]]


def test_unchanged_share_counts_whole_sentences_by_eojeol():
    assert unchanged_share(SOURCE, SOURCE) == 1.0
    assert unchanged_share(SOURCE, EASY) == 0.5


def test_a_replacement_is_placed_where_its_quote_is_found_once():
    text = ["가 나 다. 가 라.", "마 바."]
    fixed, unplaced = replace_passages(
        text,
        [
            {"old": "나  다", "new": "사"},
            {"old": "가", "new": "x"},
            {"old": "없는", "new": "x"},
            {"old": "마 바.", "new": ""},
        ],
    )
    assert fixed == ["가 사. 가 라."]
    assert [item["old"] for item in unplaced] == ["가", "없는"]


def test_the_replacing_fixer_asks_once_more_for_a_passage_it_could_not_place(tmp_path):
    wrong = {"kind": "person", "where": "changed", "paragraph": 2, "a": "he", "b": "she"}
    base, seen = _model([[wrong], []])
    asked = []

    def model(system: str, messages: list[dict]) -> str:
        if not system.startswith(REPLACE_SYSTEM[:40]):
            return base(system, messages)
        asked.append(messages[-1]["content"])
        old = "민수가 말했다." if len(asked) == 2 else "민수가  말했 다."
        return json.dumps({"replacements": [{"old": old, "new": "민수가 물었다."}]})

    result = cycle_retelling(_bench(tmp_path, model, fixer="replace"))
    assert len(asked) == 2 and "could not be replaced" in asked[1]
    assert result.paragraphs == [NATURAL[0], "“어려운 말이야.” 민수가 물었다."]
    assert result.steps[-1]["kind"] == "fix" and result.steps[-1]["unchanged_share"] == 0.8
    assert result.checks[0]["replacements_not_placed"] == []
