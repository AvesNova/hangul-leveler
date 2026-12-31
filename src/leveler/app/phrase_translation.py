"""Writes the English of the phrases a card front can show, for a set of words
(`leveler study translate-phrases`): those of the words that have none yet
(`app/phrase_english.py`), whether or not the reader knows their other words today.

A call has `PHRASES_PER_CALL` lines, each `number | headword | meaning | definition | phrase`, and
the reply gives the English by number. Only a whole reply counts: every number that was asked came
back exactly once, with a text that is not empty, and nothing else did. Of any other reply no answer
is used, also not those that look good: a model that skips a line and numbers the rest without a gap
gives each later phrase its neighbour's English. The same call is then made once more; after a
second reply that is not whole its phrases are reported and stay without English, and a later run
asks them again.

No whole reply on disk is paid for again. `paid.paid_call` writes the request and the raw reply to
`glosses/phrase_english/calls/` before anything here looks at them, and what is stored is worked out
from that log alone (`LoggedAnswers`): a run first takes from it every answer the store does not
have, by the line that was asked, whatever call the line was in and whatever stopped the run that
paid for it. Only answers made with the same prompt and the same settings count. Two things are paid
for again: a call whose reply was not whole is asked again; and a request that failed after it may
have been billed, or whose process was killed while it was under way, left nothing on disk, so the
next run asks it again (at most one call each time)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from leveler.app.phrase_prompt import PHRASE_PROMPT, PHRASE_PROMPT_VERSION, PHRASE_REPLY_SCHEMA
from leveler.app.word_fronts import WordFronts
from leveler.books.glossary.calls import Budget, CostCeilingReached
from leveler.rewrite.paid import CALLS_DIRECTORY, calls_path, request_digest
from leveler.rewrite.providers import POSSIBLY_PAID, Provider, ProviderError, cost_usd
from leveler.rewrite.roles import PHRASE_TRANSLATOR, Calls, ReplyCutOff, RoleSettings
from leveler.stored import FoldedLog, read_jsonl
from leveler.study.fronts import Phrase

CALLS_FOLDER = "glosses/phrase_english"  # of the private repository
PHRASES_PER_CALL = 150  # as accurate as 50 a call in the test, and cheaper
SEPARATOR = " | "

# Measured with Haiku 5.5 at high effort on 400 phrases, 150 a call: for the estimate only.
INPUT_TOKENS_PER_PHRASE, OUTPUT_TOKENS_PER_PHRASE = 46, 82
PROMPT_TOKENS = 1_429  # read from the cache by every call but the first


@dataclass(frozen=True)
class PhraseToTranslate:
    word: str
    phrase: Phrase
    line: str  # what the model is asked, without its number


def phrase_line(fronts: WordFronts, word: str, phrase: Phrase) -> str:
    """`headword | meaning | definition | phrase`. Raises ValueError for a text that would break
    the line apart."""
    spelling, sense = fronts.spelling(word), phrase.sense
    entry = fronts.reader.dictionary.entries(spelling)[sense.entry]
    cells = (spelling, sense.meaning, entry.senses[sense.number].definition, phrase.text)
    if any("|" in cell or "\n" in cell for cell in cells):
        raise ValueError(f"a cell of {word} holds a separator: {cells}")
    return SEPARATOR.join(cells)


def mixed(by_word: Mapping[str, Sequence[PhraseToTranslate]]) -> list[PhraseToTranslate]:
    """All the phrases, those of each word spread evenly over the whole, from a starting place that
    follows from the word: the same input gives the same order."""
    placed = []
    for word, phrases in by_word.items():
        start = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16) / 16**8
        for number, phrase in enumerate(phrases):
            placed.append(((number + start) / len(phrases), word, number, phrase))
    return [phrase for *_, phrase in sorted(placed, key=lambda place: place[:3])]


def checked_reply(text: str, asked: Collection[int]) -> dict[int, str] | None:
    """The English of each number asked; None for a reply that is not whole (module docstring)."""
    try:
        pairs = [(item["n"], item["english"].strip()) for item in json.loads(text)["items"]]
        english = dict(pairs)
    except (ValueError, KeyError, TypeError, AttributeError):  # not the JSON asked for
        return None
    whole = len(pairs) == len(asked) and english.keys() == set(asked) and all(english.values())
    return english if whole else None


@dataclass(frozen=True)
class Answer:
    english: str
    call: dict  # the record of the call that gave it (`paid.paid_call`)


class LoggedAnswers:
    """The answers in the call log to the lines asked with one prompt and one set of settings."""

    def __init__(self, settings: dict) -> None:
        self.settings = settings
        self.by_line: dict[str, Answer] = {}

    def take(self, record: dict) -> None:
        if record["system"] != PHRASE_PROMPT_VERSION or record["settings"] != self.settings:
            return
        lines = {}
        for asked in record["messages"][0]["content"].split("\n"):
            number, _, line = asked.partition(SEPARATOR)
            lines[int(number)] = line
        for number, english in (checked_reply(record["reply"], lines.keys()) or {}).items():
            self.by_line.setdefault(lines[number], Answer(english, record))


@dataclass(frozen=True)
class Work:
    """What is to be done for a set of words. A phrase counts once for each word it is of."""

    words: int
    words_with_phrases: int
    translated: int
    answered: list[PhraseToTranslate]  # in the call log and not in the store: they cost nothing
    calls: list[list[PhraseToTranslate]]

    @property
    def to_translate(self) -> int:
        return sum(len(call) for call in self.calls)


@dataclass
class SecondAsk:
    """A call whose first reply was not whole."""

    call: int  # its number in the run, from 1
    phrases: int
    request: str  # its digest, as the rows of the store and the call log have it
    whole: bool | None = None  # whether the second reply was; None: there was none

    def __str__(self) -> str:
        reply = {True: "was whole", False: "was not whole either", None: "never came"}[self.whole]
        return (
            f"call {self.call} ({self.phrases} phrases, request {self.request}) needed a second "
            f"ask, whose reply {reply}"
        )


@dataclass
class Outcome:
    english: list[str] = field(default_factory=list)  # of the rows stored
    from_log: int = 0  # how many of them were paid for by an earlier run
    unanswered: list[PhraseToTranslate] = field(default_factory=list)  # asked, without an answer
    not_asked: int = 0
    replies: int = 0
    second_asks: list[SecondAsk] = field(default_factory=list)
    spent: float = 0.0
    stopped: str | None = None  # why the run ended before its last call

    @property
    def with_bracket(self) -> int:
        return sum(any(mark in english for mark in "()[]") for english in self.english)

    @property
    def with_full_stop(self) -> int:
        return sum(english.endswith(".") for english in self.english)


class PhraseTranslation:
    """`label` names the file of the call log this run writes to."""

    def __init__(
        self,
        fronts: WordFronts,
        settings: RoleSettings,
        label: str,
        provider_factory: Callable[[RoleSettings], Provider] | None = None,
    ) -> None:
        self.fronts, self.settings, self.label = fronts, settings, label
        self.provider_factory = provider_factory
        self.directory = fronts.reader.settings.private_repo / CALLS_FOLDER
        path = calls_path(self.directory, label)
        self.log = FoldedLog(path, lambda: self._answers_of_other_files(path), LoggedAnswers.take)

    def _answers_of_other_files(self, own: Path) -> LoggedAnswers:
        answers = LoggedAnswers(asdict(self.settings))
        for path in sorted((self.directory / CALLS_DIRECTORY).rglob("*.jsonl")):
            if path != own:
                for record in read_jsonl(path):
                    answers.take(record)
        return answers

    def work(self, words: Iterable[str]) -> Work:
        words = sorted(set(words))
        answers = self.log.current().by_line
        answered, left = [], {}
        translated = with_phrases = 0
        for word in words:
            phrases = self.fronts.phrases(word)
            with_phrases += bool(phrases)
            for phrase in phrases:
                if self.fronts.phrase_english.of(word, phrase.sense, phrase.text) is not None:
                    translated += 1
                    continue
                asked = PhraseToTranslate(word, phrase, phrase_line(self.fronts, word, phrase))
                if asked.line in answers:
                    answered.append(asked)
                else:
                    left.setdefault(word, []).append(asked)
        order = mixed(left)
        calls = [order[at : at + PHRASES_PER_CALL] for at in range(0, len(order), PHRASES_PER_CALL)]
        return Work(len(words), with_phrases, translated, answered, calls)

    def estimated_cost(self, work: Work) -> float:
        """US dollars by the tokens measured in the test."""
        return sum(
            cost_usd(
                self.settings.model,
                {
                    "input_tokens": len(call) * INPUT_TOKENS_PER_PHRASE,
                    "output_tokens": len(call) * OUTPUT_TOKENS_PER_PHRASE,
                    "cache_read_input_tokens": PROMPT_TOKENS,
                },
            )
            for call in work.calls
        )

    def most_a_call_can_cost(self, work: Work) -> float:
        """US dollars of the dearest call: a token for every byte sent and 1,000 more, all written
        to the cache, and a reply up to the limit. Raises NoListedPrice for a model without a
        price: no ceiling would hold before its first call."""
        fixed = len((PHRASE_PROMPT + json.dumps(PHRASE_REPLY_SCHEMA)).encode()) + 1_000
        longest = max((len(_message(call).encode()) for call in work.calls), default=0)
        usage = {
            "cache_creation_input_tokens": fixed + longest,
            "output_tokens": self.settings.max_tokens,
        }
        return cost_usd(self.settings.model, usage)

    def run(
        self, work: Work, max_cost: float, tell: Callable[[str], None] = lambda line: None
    ) -> Outcome:
        """Make the calls of `work`, one after another, and store each one's answers before the
        next. No call is made that could take the run's spending over `max_cost`; that, and a
        request that failed, end the run with what it has. Only one process at a time may run."""
        budget = Budget(max_cost, largest_call=self.most_a_call_can_cost(work))
        calls = Calls(
            {PHRASE_TRANSLATOR: self.settings}, self.directory, budget, self.provider_factory
        )
        outcome = Outcome()
        self._store(work.answered, outcome)
        outcome.from_log = len(outcome.english)
        asked = 0
        for number, call in enumerate(work.calls, start=1):
            before = len(outcome.english)
            try:
                self._ask(calls, number, call, outcome)
            except (CostCeilingReached, ProviderError) as error:
                outcome.stopped = str(error)
                if isinstance(error, ProviderError):
                    outcome.stopped = f"a request failed ({error.kind}): {error}"
                    if error.kind == POSSIBLY_PAID:
                        outcome.stopped += (
                            f"; it may have cost up to ${budget.largest_call:.4f}, "
                            "which is not in the sum"
                        )
                break
            self._store(call, outcome)
            asked += len(call)
            if outcome.second_asks and outcome.second_asks[-1].call == number:
                tell(str(outcome.second_asks[-1]))
            tell(
                f"call {number} of {len(work.calls)}: {len(outcome.english) - before} of "
                f"{len(call)} phrases translated, ${budget.spent:.4f} spent"
            )
        outcome.spent, outcome.not_asked = budget.spent, work.to_translate - asked
        return outcome

    def _ask(
        self, calls: Calls, number: int, call: list[PhraseToTranslate], outcome: Outcome
    ) -> None:
        """Make call `number` of the run, and once more when its reply is not whole."""
        if self._reply_is_whole(calls, call, outcome):
            return
        messages = _messages(call)
        request = request_digest(
            asdict(self.settings), PHRASE_PROMPT, messages, PHRASE_REPLY_SCHEMA
        )
        again = SecondAsk(number, len(call), request)
        outcome.second_asks.append(again)
        again.whole = self._reply_is_whole(calls, call, outcome)

    def _reply_is_whole(
        self, calls: Calls, call: list[PhraseToTranslate], outcome: Outcome
    ) -> bool:
        """Ask once; whether the log has the answers now."""
        try:
            calls.text(
                PHRASE_TRANSLATOR,
                PHRASE_PROMPT,
                _messages(call),
                self.label,
                PHRASE_REPLY_SCHEMA,
            )
        except ReplyCutOff:
            pass  # in the log, and not whole
        outcome.replies += 1
        answers = self.log.current().by_line
        return all(asked.line in answers for asked in call)

    def _store(self, phrases: Iterable[PhraseToTranslate], outcome: Outcome) -> None:
        """Add the logged answers to `phrases` to the store."""
        answers = self.log.current().by_line
        for asked in phrases:
            answer = answers.get(asked.line)
            if answer is None:
                outcome.unanswered.append(asked)
                continue
            call, sense = answer.call, asked.phrase.sense
            self.fronts.phrase_english.add(
                {
                    "word": asked.word,
                    "entry": sense.entry,
                    "sense": sense.number,
                    "phrase": asked.phrase.text,
                    "english": answer.english,
                    "model": call["model"],
                    "effort": call["settings"]["effort"],
                    "prompt": call["system"],
                    "time": call["time"],
                    "log": call["section"],
                    "request": call["request"],
                }
            )
            outcome.english.append(answer.english)


def _message(call: Sequence[PhraseToTranslate]) -> str:
    return "\n".join(f"{n}{SEPARATOR}{asked.line}" for n, asked in enumerate(call, start=1))


def _messages(call: Sequence[PhraseToTranslate]) -> list[dict]:
    return [{"role": "user", "content": _message(call)}]
