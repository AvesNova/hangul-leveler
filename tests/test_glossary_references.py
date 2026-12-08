"""Reference labels (docs/glossary.md section 13.3): decisions of isolated runs, agreement,
the adjudication sheet and its import, and scoring candidates against the labels, on small
synthetic runs of the stress story made with the fake provider."""

import json
import re

import pytest

from leveler.books.glossary.adjudication import (
    agreement,
    import_sheet,
    interpret,
    make_sheet,
    read_jsonl,
    steps_of_base,
)
from leveler.books.glossary.build import GlossaryBuilder
from leveler.books.glossary.compare import load_run
from leveler.books.glossary.decisions import build_decisions
from leveler.books.glossary.scoring import mcnemar, score_runs
from leveler.rewrite.providers import FakeProvider
from leveler.text.resolver import Resolver
from test_glossary import _request, answer, listed, scripted

SHOP = {"term": "은빛고래 상회", "type": "name", "confidence": 0.9,
        "description": "A shop selling dreams."}  # fmt: skip
TASTY = {"word": "존맛이었다", "confidence": 0.9, "lemma": "존맛", "register": "slang",
         "gloss": "super tasty"}  # fmt: skip
NAME = {"type": "name", "confidence": 0.9, "description": "A snack-bar chain."}
INVENTED = {"type": "invented_term", "confidence": 0.9, "gloss": "squeak",
            "description": "A sound dreams make."}  # fmt: skip
REAL = {"type": "real_word", "confidence": 0.9}


def configured(new=None, added=(), words=()):
    """A scripted model for step 1: `new` term -> fields, names it adds, words it lists."""

    def names(messages):
        return answer(messages[0]["content"], overrides=new or {}, added=list(added))

    return scripted({1: names}, {1: lambda messages: listed(list(words))})


REFERENCES = {  # model -> its step-1 answers
    "anthropic/opus": configured(
        {"김밥천국": NAME, "뽀득뽀득": REAL, "상회": REAL}, [SHOP], [TASTY]
    ),
    "openai/sol": configured({"김밥천국": NAME, "뽀득뽀득": INVENTED, "상회": REAL}, [SHOP]),
    "google/gemini": configured({"김밥천국": REAL, "뽀득뽀득": NAME, "상회": REAL}),
}


@pytest.fixture(scope="module")
def resolver(analyser, lexicon):
    return Resolver(analyser, lexicon)


@pytest.fixture(scope="module")
def world(tmp_path_factory, resolver):
    """A base run, three references and two candidates (two repeats each), all isolated."""
    root = tmp_path_factory.mktemp("references")

    def build(fn, **changes):
        provider = FakeProvider("scripted", fn=fn)
        builder = GlossaryBuilder(
            _request(root, activate=False, **changes),
            resolver,
            {"names": provider, "words": provider},
            {"kiwi": "test"},
            sleep=lambda seconds: None,
            log=lambda line: None,
        )
        return builder.build()[-1].run_id

    base = build(scripted({}))
    references = [build(fn, isolated_from=base, model=m) for m, fn in REFERENCES.items()]
    luna = configured({"김밥천국": NAME, "뽀득뽀득": INVENTED, "상회": REAL}, [SHOP])
    flash = configured({"김밥천국": REAL, "뽀득뽀득": NAME, "상회": NAME})
    candidates = {
        "luna": [build(luna, isolated_from=base, model="openai/luna") for _ in range(2)],
        "flash": [build(flash, isolated_from=base, model="deepseek/flash") for _ in range(2)],
    }
    return {"root": root, "dir": root / "glossary", "base": base, "references": references,
            "candidates": candidates}  # fmt: skip


def _decisions(world, resolver, run_ids):
    runs = [load_run(world["dir"] / run_id) for run_id in run_ids]
    steps, _ = steps_of_base(world["dir"], world["base"])
    return {d.id: d for d in build_decisions(runs, steps, resolver)}


def test_decisions_of_each_kind(world, resolver):
    opus, sol, gemini = world["references"]
    decisions = _decisions(world, resolver, world["references"])
    answers = lambda decision_id: [decisions[decision_id].answers[r] for r in (opus, sol, gemini)]  # noqa: E731
    assert answers("new|1|김밥천국") == ["name", "name", "real_word: 김밥천국"]
    assert answers("new|1|뽀득뽀득") == ["real_word: 뽀득뽀득", "invented_term", "name"]
    assert answers("known|1|솔미") == ["same", "same", "same"]
    assert answers("added|1|은빛고래 상회") == ["name", "name", "not added"]
    occurrence = next(d for d in decisions if d.startswith("occurrence|1|상회|0:"))
    assert answers(occurrence) == ["part of 은빛고래 상회", "part of 은빛고래 상회", "real_word"]
    assert answers("occurrence|1|솔미|0:0-2") == ["name"] * 3
    reading = next(
        d for d in decisions.values() if d.kind == "reading" and d.subject == "존맛이었다"
    )
    assert reading.answers[opus] == "존맛"  # the reader shows content units only
    assert reading.answers[sol] == reading.answers[gemini] == reading.detail["kiwi"]
    assert "【존맛이었다】" in reading.context
    covered = next(d for d in decisions.values() if d.kind == "reading" and d.subject == "은빛고래")
    assert covered.answers[opus] == "name 은빛고래 상회"  # the name holds the word
    assert covered.answers[gemini] != "name 은빛고래 상회"
    assert decisions["new|1|김밥천국"].context.startswith("두 사람은 길 건너 【김밥천국】")


def test_agreement_classes():
    assert agreement(["a", "a", "a"]) == ("3-0", "a")
    assert agreement(["a", "b", "a"]) == ("2-1", "a")
    assert agreement(["a", "b", "c"]) == ("split", None)
    assert agreement(["a", "a", None]) == ("2-1", "a")  # a missing answer is not agreement
    assert agreement(["a", None, None]) == ("split", None)


@pytest.fixture(scope="module")
def sheet(world, resolver):
    directory, lines = make_sheet(
        world["dir"], world["base"], world["references"], world["candidates"]["luna"],
        resolver, seed=3, checks=5,
    )  # fmt: skip
    return directory, lines


def test_the_sheet_has_every_disagreement_and_hidden_checks(world, sheet):
    directory, lines = sheet
    items = read_jsonl(directory / "items.jsonl")
    decisions = read_jsonl(directory / "decisions.jsonl")
    disagreements = {d["id"] for d in decisions if d["class"] != "3-0" and not d["follows_term"]}
    assert disagreements <= {item["decision"] for item in items}
    following = {d["id"] for d in decisions if d["follows_term"]}
    assert "occurrence|1|김밥천국|11:11-15" in following  # decided with new|1|김밥천국
    assert not following & {item["decision"] for item in items}
    checks = [item for item in items if item["check"]]
    assert len(checks) == 5 and all(item["class"] == "3-0" for item in checks)
    assert all(len(item["options"]) >= 2 for item in items)
    text = (directory / "sheet.md").read_text()
    assert "check" not in text.split("## Passage")[1]  # checks are not marked on the sheet
    for name in (*REFERENCES, *world["references"]):
        assert name not in text  # options are anonymous
    assert "**invented term**" in text and "answer: \n" in text
    kimbap = next(item for item in items if item["decision"] == "new|1|김밥천국")
    assert sorted(kimbap["options"].values()) == ["name", "real_word: 김밥천국"]
    assert kimbap["other"] == "C" and "【김밥천국】" in kimbap["context"]
    assert any(line.startswith("new ") for line in lines) and "sheet:" in lines[-1]
    quality = read_jsonl(directory / "quality.jsonl")
    assert {q["field"] for q in quality} == {"gloss", "description"}
    assert "rating (wrong / usable / good):" in (directory / "quality.md").read_text()


ITEM = {"options": {"A": "name", "B": "real_word: 김밥천국"}, "other": "C"}


NAME_ANSWER = {"answer": "name"}
REAL_ANSWER = {"answer": "real_word: 김밥천국"}
OTHER_ANSWER = {"other": "이야기"}


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("A", NAME_ANSWER),
        ("a", NAME_ANSWER),
        ("(b)", REAL_ANSWER),
        ("B 맞아요", REAL_ANSWER),
        ("b. 맞아요", REAL_ANSWER),
        ("other: 이야기", OTHER_ANSWER),
        ("C: 이야기", OTHER_ANSWER),
        ("C 이야기", OTHER_ANSWER),
        ("이야기", OTHER_ANSWER),
        ("", None),
    ],
)
def test_messy_answers_are_read(raw, expected):
    assert interpret(raw, ITEM) == expected


@pytest.mark.parametrize("raw", ["D", "C", "other:", "xyz"])
def test_unreadable_answers_are_refused(raw):
    with pytest.raises(ValueError):
        interpret(raw, ITEM)


def _fill(directory, answers):
    """Write answers (item id -> text) into sheet.md."""
    lines, current = [], None
    for line in (directory / "sheet.md").read_text().splitlines():
        if line.startswith("### Q"):
            current = line.split()[1]
        if line.startswith("answer:") and current in answers:
            line = f"answer: {answers[current]}"
        lines.append(line)
    (directory / "sheet.md").write_text("\n".join(lines))


def test_import_and_scoring(world, resolver, tmp_path, sheet):
    import shutil

    directory = tmp_path / "sheet"
    shutil.copytree(sheet[0], directory)
    items = {item["decision"]: item for item in read_jsonl(directory / "items.jsonl")}
    kimbap, sound = items["new|1|김밥천국"], items["new|1|뽀득뽀득"]
    shop = items["added|1|은빛고래 상회"]
    letter = {v: k for k, v in kimbap["options"].items()}["name"]
    sound_letter = {v: k for k, v in sound["options"].items()}["invented_term"]
    shop_letter = {v: k for k, v in shop["options"].items()}["not added"]
    junk = next(
        i["id"] for i in items.values() if i["id"] not in (kimbap["id"], sound["id"], shop["id"])
    )
    _fill(directory, {kimbap["id"]: f"{letter.lower()} 맞아요", sound["id"]: sound_letter,
                      shop["id"]: shop_letter, junk: "zz top"})  # fmt: skip
    report = import_sheet(directory, date="2026-12-09")
    verdicts = read_jsonl(directory / "verdicts.jsonl")
    assert {v["decision"] for v in verdicts} >= {kimbap["decision"], sound["decision"]}
    assert all(v["by"] == "native speaker" and v["date"] == "2026-12-09" for v in verdicts)
    assert f"NOT READ {junk}: can't read 'zz top'" in "\n".join(report)
    candidates = world["candidates"]
    table = score_runs(world["dir"], directory, candidates["luna"] + candidates["flash"], resolver)
    rows = {line.split(" | ")[0]: line.split(" | ") for line in table.splitlines() if " | " in line}
    luna = next(row for name, row in rows.items() if name.startswith("openai/luna"))
    flash = next(row for name, row in rows.items() if name.startswith("deepseek/flash"))
    header = rows["configuration"]
    new = header.index("new")
    # luna matches the verdicts (김밥천국 name, 뽀득뽀득 invented) and 3-0 (상회 real word)
    assert luna[new] == "100.0% ± 0.0%" and luna[1] == "2"
    new_decisions = [d for d in read_jsonl(directory / "decisions.jsonl") if d["kind"] == "new"]
    wrong = 3  # 김밥천국 and 뽀득뽀득 against her verdicts, 상회 against the 3-0 label
    assert flash[new] == f"{1 - wrong / len(new_decisions):.1%} ± 0.0%"
    added = header.index("added")
    assert luna[added] != "100.0% ± 0.0%"  # she said the shop is not added; luna added it
    # 3 verdicts, and the occurrences and words decided with their term: 김밥천국, 뽀득뽀득,
    # and the shop's occurrences and the words inside it
    verdict_labels = int(re.search(r"labelled by verdict (\d+)", table).group(1))
    assert verdict_labels > 7
    assert "provisional 2-1" in table
    assert "McNemar" in table and "p = " in table  # two configurations: compared by default
    assert "sibling of" in table and "openai/luna" in table.split("Sibling rule")[1]
    # 김밥천국 (majority name, she said name) and the shop (majority added, she said not)
    assert "2-1: the references' majority matched her verdict in 1 of 2 (50%)" in table


def test_mcnemar_exact():
    assert mcnemar([True] * 5, [True] * 5) == (0, 0, 1.0)
    first = [True] * 10 + [False] * 0
    second = [False] * 10
    only_first, only_second, p_value = mcnemar(first, second)
    assert (only_first, only_second) == (10, 0) and p_value == pytest.approx(2 / 1024)
    _, _, p_value = mcnemar([True, False, True], [False, True, True])
    assert p_value == 1.0


def test_the_cli_commands(world, resolver, lexicon_path, capsys, tmp_path):
    from leveler.cli import main

    book = world["root"] / "story.md"
    common = ["--lexicon", str(lexicon_path), "--data-dir", str(tmp_path)]
    main(["books", "glossary-adjudicate", str(book), "--base", world["base"],
          "--references", *world["references"], "--checks", "2", *common])  # fmt: skip
    out = capsys.readouterr().out
    assert "3-0" in out and "sheet:" in out
    sheet_dir = sorted((world["dir"] / "adjudication").iterdir())[-1]
    main(["books", "glossary-adjudication-import", str(sheet_dir)])
    assert "0 verdicts stored" in capsys.readouterr().out
    runs = world["candidates"]["luna"]
    main(["books", "glossary-score", str(book), "--sheet", str(sheet_dir), "--runs", *runs,
          *common])  # fmt: skip
    assert "openai/luna" in capsys.readouterr().out
    json.loads((sheet_dir / "meta.json").read_text())
