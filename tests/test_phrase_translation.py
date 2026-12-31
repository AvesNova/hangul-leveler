"""The English of card phrases: what is asked and in which order, what of a reply counts, what is
paid for, the store, and the back of a card. Made-up entries and a scripted provider only."""

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from call_logs import logged_calls
from leveler.app import phrase_translation, word_sets
from leveler.app.phrase_english import PHRASE_ENGLISH_FILE, PhraseEnglish, PhraseEnglishError
from leveler.app.phrase_prompt import PHRASE_PROMPT, PHRASE_PROMPT_VERSION, PHRASE_REPLY_SCHEMA
from leveler.app.phrase_translation import (
    CALLS_FOLDER,
    PhraseToTranslate,
    PhraseTranslation,
    checked_reply,
    mixed,
    phrase_line,
)
from leveler.app.study_replay import replay_block
from leveler.app.word_fronts import WordFronts
from leveler.cli import main
from leveler.preparation.locks import working_on
from leveler.rewrite.providers import (
    FREE,
    AnthropicProvider,
    Completion,
    FakeProvider,
    ProviderError,
)
from leveler.rewrite.roles import DEFAULT_ROLES, PHRASE_TRANSLATOR, call_params
from leveler.stored import append_jsonl, read_jsonl
from leveler.study.fronts import PHRASE, Phrase, Sense
from test_fronts import easy, two_senses  # noqa: F401
from test_study_blocks import lines, session  # noqa: F401
from test_study_numbers import CHILD, COME, LAUGH, reader  # noqa: F401
from test_word_record import EYE, SNOW

SETTINGS = DEFAULT_ROLES[PHRASE_TRANSLATOR]
WORDS = {EYE, SNOW, LAUGH, COME}  # five phrases in all
COST = 0.001  # of each scripted reply
PLENTY = 1.0


def reply(numbers_and_english, **more) -> Completion:
    items = [{"n": number, "english": english} for number, english in numbers_and_english]
    text = json.dumps({"items": items})
    return Completion(text, "fake", "end_turn", {"cost_usd": COST}, "msg-1", **more)


def lines_asked(messages) -> dict[int, str]:
    rows = (line.split(" | ", 1) for line in messages[0]["content"].split("\n"))
    return {int(number): line for number, line in rows}


def english_of(line: str) -> str:
    return f"English of {line.rsplit(' | ', 1)[-1]}".rstrip(".")


def whole(_system, messages) -> Completion:
    return reply((n, english_of(line)) for n, line in lines_asked(messages).items())


class Translator:
    """Runs of the command on one reader, each as a process of its own."""

    def __init__(self, reader):  # noqa: F811
        self.reader = reader
        self.provider = FakeProvider(fn=whole)
        self.store = reader.settings.private_repo / PHRASE_ENGLISH_FILE

    def translation(self, label="run", settings=SETTINGS) -> PhraseTranslation:
        return PhraseTranslation(
            WordFronts(self.reader), settings, label, lambda _settings: self.provider
        )

    def run(self, words=WORDS, max_cost=PLENTY, **options):
        translation = self.translation(**options)
        return translation.run(translation.work(words), max_cost)

    @property
    def rows(self) -> list[dict]:
        return read_jsonl(self.store)

    @property
    def paid(self) -> int:
        return len(self.provider.calls)


@pytest.fixture
def translator(reader) -> Translator:  # noqa: F811
    return Translator(reader)


@pytest.fixture
def two_a_call(monkeypatch):
    monkeypatch.setattr(phrase_translation, "PHRASES_PER_CALL", 2)


# ---- what is asked -----------------------------------------------------------------------------


def test_a_line_is_the_headword_the_meaning_the_definition_and_the_phrase(translator):
    translator.run()
    ((system, messages),) = translator.provider.calls
    assert system == PHRASE_PROMPT
    asked = lines_asked(messages)
    assert list(asked) == [1, 2, 3, 4, 5]
    entry = translator.reader.dictionary.entries("웃다")["105"].senses[1]
    assert f"웃다 | {entry.equivalent} | {entry.definition} | 웃는 아이." in asked.values()


def test_a_cell_that_would_break_the_line_apart_raises(translator):
    fronts = WordFronts(translator.reader)
    phrase = replace(fronts.phrases(LAUGH)[0], text="웃는 | 아이.")
    with pytest.raises(ValueError, match="separator"):
        phrase_line(fronts, LAUGH, phrase)


def test_the_phrases_of_a_word_are_spread_and_the_order_is_always_the_same():
    def of(word, count):
        phrase = Phrase("a b", 0, 1, (), Sense("1", 1, "a"))
        return [PhraseToTranslate(word, phrase, f"{word} {n}") for n in range(count)]

    by_word = {f"w{number}": of(f"w{number}", 1 + number % 7) for number in range(40)}
    order = mixed(by_word)
    assert sorted(p.line for p in order) == sorted(p.line for ps in by_word.values() for p in ps)
    assert mixed(dict(reversed(by_word.items()))) == order
    assert not any(a.word == b.word for a, b in zip(order, order[1:], strict=False))


def test_the_request_says_that_the_model_thinks_and_caches_the_prompt():
    params = call_params(SETTINGS, PHRASE_REPLY_SCHEMA)
    provider = AnthropicProvider(SETTINGS.model, client=object())
    request = provider.request(PHRASE_PROMPT, [{"role": "user", "content": "1 | a"}], **params)
    assert request["thinking"]["type"] == "adaptive"
    assert request["output_config"]["effort"] == "high" and request["max_tokens"] == 32_000
    assert request["system"][0]["cache_control"] == {"type": "ephemeral"}


# ---- what of a reply counts --------------------------------------------------------------------


def test_a_reply_is_whole_when_every_number_came_back_once_with_a_text():
    def checked(*pairs):
        return checked_reply(reply(pairs).text, {1, 2})

    assert checked((2, " b "), (1, "a")) == {1: "a", 2: "b"}
    assert checked((1, "a")) is None
    assert checked((1, "a"), (2, " ")) is None
    assert checked((1, "a"), (2, None)) is None
    assert checked((1, "a"), (2, "b"), (2, "c")) is None
    assert checked((1, "a"), (1, "a")) is None
    assert checked((1, "a"), (3, "c")) is None
    assert checked((1, "a"), (2, "b"), (3, "c")) is None
    for text in ("", "[]", '{"items": 1}', '{"items": [{"n": 1}]}', '{"items": [{"n": 1, "eng'):
        assert checked_reply(text, {1}) is None


def skips_a_line(_system, messages) -> Completion:
    """The second line is left out and the rest numbered without a gap: from there on each number
    has the English of the next line."""
    asked = list(lines_asked(messages).values())
    return reply(enumerate(map(english_of, asked[:1] + asked[2:]), start=1))


def test_a_reply_that_is_not_whole_is_asked_for_once_more_and_named(translator, two_a_call):
    translator.provider = FakeProvider(
        fn=lambda *call: skips_a_line(*call) if translator.paid == 2 else whole(*call)
    )
    translation, told = translator.translation(), []
    outcome = translation.run(translation.work(WORDS), PLENTY, told.append)
    assert translator.paid == outcome.replies == 4 and not outcome.unanswered
    assert outcome.spent == pytest.approx(4 * COST)
    assert all(row["english"] == english_of(row["phrase"]) for row in translator.rows)
    (again,) = outcome.second_asks
    assert (again.call, again.phrases, again.whole) == (2, 2, True)
    assert sum(row["request"] == again.request for row in translator.rows) == 2
    assert [line for line in told if "second ask" in line] == [str(again)]


def test_of_replies_that_skip_a_line_and_renumber_nothing_is_stored(translator):
    translator.provider = FakeProvider(fn=skips_a_line)
    outcome = translator.run()
    assert translator.paid == 2 and len(outcome.unanswered) == 5 and not translator.rows
    assert [again.whole for again in outcome.second_asks] == [False]
    # nor from the log; a later run asks them all again
    translator.provider = FakeProvider(fn=whole)
    outcome = translator.run()
    assert outcome.from_log == 0 and translator.paid == 1 and not outcome.unanswered
    assert len(translator.rows) == 5
    assert all(row["english"] == english_of(row["phrase"]) for row in translator.rows)


def test_a_second_ask_the_ceiling_stops_is_named_too(translator):
    translator.provider = FakeProvider(fn=skips_a_line)
    translation = translator.translation()
    work = translation.work(WORDS)
    outcome = translation.run(work, translation.most_a_call_can_cost(work) + COST / 2)
    assert translator.paid == 1 and outcome.not_asked == 5 and "ceiling" in outcome.stopped
    assert [again.whole for again in outcome.second_asks] == [None]


def test_brackets_and_full_stops_are_counted_and_stay(translator):
    odd = {1: "(one)", 2: "two."}
    translator.provider = FakeProvider(
        fn=lambda _, messages: reply((n, odd.get(n, "a")) for n in lines_asked(messages))
    )
    outcome = translator.run()
    assert (outcome.with_bracket, outcome.with_full_stop) == (1, 1)
    assert [row["english"] for row in translator.rows] == ["(one)", "two.", "a", "a", "a"]


def test_a_reply_cut_off_at_the_limit_is_asked_for_once_more(translator):
    cut = Completion('{"items": [{"n": 1, "engl', "fake", "max_tokens", {"cost_usd": COST})
    translator.provider = FakeProvider(
        fn=lambda *call: whole(*call) if translator.paid == 2 else cut
    )
    assert not translator.run().unanswered and translator.paid == 2


# ---- what is paid for --------------------------------------------------------------------------


def test_no_call_is_made_that_could_pass_the_ceiling(translator, two_a_call):
    translation = translator.translation()
    work = translation.work(WORDS)
    most = translation.most_a_call_can_cost(work)
    assert most > SETTINGS.max_tokens * 0.5 / 1e6  # a whole reply of thinking
    outcome = translation.run(work, most * 0.99)
    assert translator.paid == 0 and outcome.not_asked == 5 and "ceiling" in outcome.stopped
    outcome = translation.run(work, most + 1.5 * COST)  # room for the second call, not the third
    assert translator.paid == 2 and outcome.not_asked == 1 and "ceiling" in outcome.stopped
    assert len(translator.rows) == 4


def test_no_answer_on_disk_is_paid_for_again(translator, two_a_call):
    translator.run({EYE, SNOW, LAUGH})
    before = translator.paid
    outcome = translator.run()  # more words: other calls than those in the log
    assert translator.paid == before + 1 and len(translator.rows) == 5
    # the store is lost, as after a mistake in writing it: everything comes from the log
    rows = translator.rows
    translator.store.unlink()
    outcome = translator.run(label="another-day")
    assert translator.paid == before + 1 and outcome.spent == 0 and outcome.from_log == 5
    assert sorted(map(json.dumps, translator.rows)) == sorted(map(json.dumps, rows))
    assert translator.run().english == []


def test_a_fault_after_the_reply_costs_no_second_call(translator, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(phrase_translation, "checked_reply", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            translator.run()
    assert translator.paid == 1 and not translator.rows
    assert translator.run().from_log == 5 and translator.paid == 1


def test_answers_of_other_settings_are_not_taken_from_the_log(translator):
    translator.run()
    translator.store.unlink()
    translator.run(settings=replace(SETTINGS, effort="medium"))
    assert translator.paid == 2
    assert {row["effort"] for row in translator.rows} == {"medium"}


def test_answers_of_another_prompt_are_not_taken_from_the_log(translator, monkeypatch):
    translator.run()
    translator.store.unlink()
    prompt = PHRASE_PROMPT + " Be brief."
    version = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    monkeypatch.setattr(phrase_translation, "PHRASE_PROMPT", prompt)
    monkeypatch.setattr(phrase_translation, "PHRASE_PROMPT_VERSION", version)
    assert translator.run().from_log == 0 and translator.paid == 2
    assert {row["prompt"] for row in translator.rows} == {version}


def test_a_request_that_fails_ends_the_run_and_keeps_what_there_is(translator, two_a_call):
    def fail_at_the_second(*call):
        if translator.paid == 2:
            raise ProviderError("overloaded", FREE)
        return whole(*call)

    translator.provider = FakeProvider(fn=fail_at_the_second)
    outcome = translator.run()
    assert "overloaded" in outcome.stopped and outcome.not_asked == 3
    assert len(translator.rows) == 2


# ---- the store ---------------------------------------------------------------------------------


def test_a_row_says_what_it_is_of_and_what_wrote_it(translator):
    translator.run({LAUGH}, label="a-day")
    (record,) = logged_calls(translator.reader.settings.private_repo / CALLS_FOLDER)
    row = next(row for row in translator.rows if row["phrase"] == "웃는 아이.")
    assert row == {
        "word": LAUGH, "entry": "105", "sense": 1, "phrase": "웃는 아이.",
        "english": "English of 웃는 아이", "model": "fake", "effort": "high",
        "prompt": PHRASE_PROMPT_VERSION, "time": record["time"], "log": "a-day",
        "request": record["request"],
    }  # fmt: skip


def test_a_row_has_the_sense_of_its_phrase(two_senses, translator):  # noqa: F811
    translator.run({LAUGH})
    senses = {"웃는 아이.": 1, "아이가 웃다.": 2, "웃는 눈이다.": 2}
    assert {row["phrase"]: row["sense"] for row in translator.rows} == senses
    fronts = WordFronts(translator.reader)
    for text, number in senses.items():
        front = {"kind": PHRASE, "text": text, "sense": {"entry": "105", "number": number}}
        assert fronts.back(LAUGH, front, "")["phrase_english"] == english_of(text)


def test_a_malformed_or_second_row_raises_at_every_look(translator):
    translator.run({LAUGH})
    good, content = translator.rows[0], translator.store.read_bytes()
    sense = Sense("105", 1, "laugh")
    bad_rows = [
        good, [], {**good, "phrase": "b", "english": " "}, {**good, "phrase": "b", "sense": "1"},
        {**good, "phrase": "b", "more": 1}, {k: v for k, v in good.items() if k != "model"},
    ]  # fmt: skip
    for bad in bad_rows:
        translator.store.write_bytes(content)
        store = PhraseEnglish(translator.reader.settings.private_repo)
        assert store.of(LAUGH, sense, good["phrase"]) == good["english"]
        with pytest.raises(PhraseEnglishError):
            store.add(bad)
        assert translator.store.read_bytes() == content
        append_jsonl(translator.store, bad)
        for _ in range(2):
            with pytest.raises(PhraseEnglishError):
                store.of(LAUGH, sense, good["phrase"])


# ---- the back of a card ------------------------------------------------------------------------


def test_the_back_has_the_english_of_its_phrase_once_there_is_one(easy):  # noqa: F811
    easy.blocks.settings.change({"phrase_front_share": 1.0})

    def backs(block):
        """(the phrase, its logged English, the English sent) of the cards for laughing."""
        cards = [i for i in block.items if i.word == LAUGH and i.with_reveal]
        assert cards and all(i.shown["front"]["kind"] == PHRASE for i in cards)
        return [
            (
                i.shown["front"]["text"],
                i.shown["back"]["phrase_english"],
                easy.blocks.shown_item(i).to_dict()["follow_up"]["phrase_english"],
            )
            for i in cards
        ]

    before = easy.play(4)
    assert {english for _, *both in backs(before) for english in both} == {None}
    Translator(easy.reader).run({LAUGH})  # the server goes on running
    easy.now = easy.due(LAUGH)
    after = easy.play(2)
    assert all(
        (logged, sent) == (english_of(text), english_of(text))
        for text, logged, sent in backs(after)
    )
    tests = [line for line in lines(easy, "item_shown") if line["action"] == "test"]
    assert tests and all(line["back"] is None for line in tests)
    for block in (before, after):  # the English plays no part in what is drawn
        assert all(choice.same for choice in replay_block(easy.reader, block.id))
    # an item logged before backs had the field was shown without
    old = next(item for item in before.items if item.with_reveal)
    del old.shown["back"]["phrase_english"]
    assert easy.blocks.shown_item(old).phrase_english is None


def test_a_bare_front_and_a_phrase_of_another_sense_have_no_english(translator):
    translator.run({LAUGH})
    fronts = WordFronts(translator.reader)
    front = {"kind": PHRASE, "text": "웃는 아이.", "sense": {"entry": "105", "number": 1}}
    assert fronts.back(LAUGH, front, "")["phrase_english"] == "English of 웃는 아이"
    bare = fronts.back(LAUGH, {**front, "kind": "bare", "text": "웃다"}, "")
    assert bare["phrase_english"] is None
    assert fronts.phrase_english.of(LAUGH, Sense("105", 2, "sneer"), "웃는 아이.") is None
    assert fronts.phrase_english.of(CHILD, Sense("105", 1, "laugh"), "웃는 아이.") is None


# ---- the sets of words and the command ---------------------------------------------------------


def test_the_sets_of_words(easy):  # noqa: F811
    easy.play(4)
    reader = easy.reader  # noqa: F811
    cards = word_sets.words_with_a_card(reader)
    assert cards == set(easy.blocks.state.cards) and LAUGH in cards
    assert cards <= word_sets.words_with_a_seen_answer(reader, easy.now)
    frequent = [word_sets.most_frequent_words(reader, count) for count in (1, 2, 3)]
    assert [len(words) for words in frequent] == [1, 2, 3]
    assert frequent[0] < frequent[1] < frequent[2]
    assert {CHILD, COME} <= word_sets.words_of_book(reader, "other")
    assert LAUGH in word_sets.words_of_book(reader, "story-rewrite")


@pytest.fixture
def command(translator, monkeypatch, capsys):
    """`leveler study translate-phrases` on the made-up reader; returns what it printed."""
    monkeypatch.setattr("leveler.app.cli.AppSettings", lambda: translator.reader.settings)
    monkeypatch.setattr("leveler.rewrite.roles.make_provider", lambda *_, **__: translator.provider)

    def run(*arguments):
        main(["study", "translate-phrases", *arguments])
        return capsys.readouterr().out

    return run


def test_the_dry_run_counts_and_pays_and_writes_nothing(translator, command):
    said = command("--book", "story", "--dry-run")
    assert "phrases already translated: 0" in said and "in 1 calls" in said
    private = translator.reader.settings.private_repo
    assert translator.paid == 0 and not translator.store.exists()
    assert not (private / CALLS_FOLDER).exists()


def test_the_command_translates_and_says_what_it_did(translator, command):
    said = command("--book", "story", "--max-cost", "1")
    count = len(translator.rows)
    assert count and f"stored: the English of {count} phrases" in said
    assert f"${COST:.4f} spent" in said
    assert f"phrases already translated: {count}" in command("--book", "story", "--dry-run")
    assert {row["log"] for row in translator.rows} == {datetime.now(UTC).date().isoformat()}


def test_the_model_is_set_in_the_file_of_step_settings_or_for_one_command(translator, command):
    path = translator.reader.settings.private_repo / "reader" / "step_settings.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"phrase_translator.max_tokens": 9000}), encoding="utf-8")
    command("--book", "story", "--max-cost", "1", "--role", "phrase_translator.effort=max")
    (params,) = translator.provider.params
    assert (params["max_tokens"], params["effort"], params["thinking"]) == (9000, "max", True)


@pytest.mark.parametrize(
    "arguments",
    [
        ("--cards",),  # neither a ceiling nor a dry run
        ("--cards", "--max-cost", "nan"),
        ("--cards", "--max-cost", "0"),
        ("--most-frequent", "-1", "--dry-run"),
        ("--max-cost", "1"),  # no words
        ("--book", "no-such-book", "--max-cost", "1"),
        ("--book", "story", "--max-cost", "0.001"),  # less than a call can cost
    ],
)
def test_what_the_command_refuses(translator, command, arguments):
    with pytest.raises(SystemExit) as refused:
        command(*arguments)
    assert refused.value.code and translator.paid == 0


def test_one_process_at_a_time_translates(translator, command):
    with working_on(
        translator.reader.settings.private_repo, "glosses", "phrase-english", []
    ) as held:
        assert held
        with pytest.raises(SystemExit, match="another process"):
            command("--book", "story", "--max-cost", "1")
    assert translator.paid == 0
