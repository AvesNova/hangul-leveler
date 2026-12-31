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

The calls go out in rounds, each one batch at half price (`rewrite/paid_batch.py`): all the calls
that are left, or as many as the ceiling allows when each costs the most a call can. The next round
has the rest, sized by what was really spent, and the second asks of the round before. A model
setting whose provider has no batches is refused: there is one way of sending.

No whole reply is paid for again. `PaidBatches` writes the raw replies to
`glosses/phrase_english/calls/` before anything here looks at them, and what is stored is worked out
from that log alone (`LoggedAnswers`): a run first takes from it every answer the store does not
have, by the line that was asked, whatever call the line was in and whatever stopped the run that
paid for it. Only answers made with the same prompt and the same settings count. A run that is
stopped leaves its batch, and the next one collects it before it asks anything, for the words it was
sent for: its cost counts against the ceiling of the run that collects it. Paid for again is a call
whose reply was not whole."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from leveler.app.phrase_prompt import PHRASE_PROMPT, PHRASE_PROMPT_VERSION, PHRASE_REPLY_SCHEMA
from leveler.app.word_fronts import WordFronts
from leveler.books.glossary.calls import Budget, CostCeilingReached
from leveler.rewrite.paid import CALLS_DIRECTORY, calls_path, request_digest
from leveler.rewrite.paid_batch import BatchResultsGone, Collected, PaidBatches
from leveler.rewrite.providers import (
    BATCH_MAX_BYTES,
    BATCH_MAX_REQUESTS,
    Provider,
    ProviderError,
    cost_usd,
)
from leveler.rewrite.roles import PHRASE_TRANSLATOR, RoleSettings, provider_for
from leveler.stored import FoldedLog, read_jsonl
from leveler.study.fronts import Phrase

CALLS_FOLDER = "glosses/phrase_english"  # of the private repository
PHRASES_PER_CALL = 150  # as accurate as 50 a call in the test, and cheaper
SEPARATOR = " | "

# Measured with Haiku 5.5 at high effort on 400 phrases, 150 a call: for the estimate only.
INPUT_TOKENS_PER_PHRASE, OUTPUT_TOKENS_PER_PHRASE = 46, 82
PROMPT_TOKENS = 1_429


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
        lines = _lines_asked(record["messages"])
        for number, english in (checked_reply(record["reply"], lines.keys()) or {}).items():
            self.by_line.setdefault(lines[number], Answer(english, record))


@dataclass(frozen=True)
class Work:
    """What is to be done for a set of words. A phrase counts once for each word it is of."""

    words: int
    words_with_phrases: int
    translated: int
    answered: list[PhraseToTranslate]  # in the call log and not in the store: they cost nothing
    under_way: int  # in a batch that was sent, or may have been, and is not collected
    calls: list[list[PhraseToTranslate]]

    @property
    def to_translate(self) -> int:
        return sum(len(call) for call in self.calls)


@dataclass(frozen=True)
class Call:
    number: int  # in the run, from 1
    phrases: list[PhraseToTranslate]
    request: str  # its digest
    again: SecondAsk | None = None  # set when this is its second ask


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
    under_way: int = 0  # in the batch the run left behind
    replies: int = 0
    failures: list[str] = field(default_factory=list)  # why a request got no reply, one each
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
        provider_factory: Callable[[RoleSettings], Provider] = provider_for,
        tell: Callable[[str], None] = lambda line: None,
    ) -> None:
        self.fronts, self.settings, self.label = fronts, settings, label
        self.tell = tell
        self.directory = fronts.reader.settings.private_repo / CALLS_FOLDER
        self.batches = PaidBatches(self.directory, provider_factory, tell)
        self.log = self._read_log()

    def _read_log(self) -> FoldedLog[LoggedAnswers]:
        """The answers in the call log; only what is added to this run's own file is seen later."""
        path = calls_path(self.directory, self.label)
        return FoldedLog(path, lambda: self._answers_of_other_files(path), LoggedAnswers.take)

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
        sent = self._lines_under_way()
        answered, left = [], {}
        translated = with_phrases = under_way = 0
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
                elif asked.line in sent:
                    under_way += 1
                else:
                    left.setdefault(word, []).append(asked)
        order = mixed(left)
        calls = [order[at : at + PHRASES_PER_CALL] for at in range(0, len(order), PHRASES_PER_CALL)]
        return Work(len(words), with_phrases, translated, answered, under_way, calls)

    def _lines_under_way(self) -> set[str]:
        batch = self.batches.open
        if batch is None or batch.system != PHRASE_PROMPT_VERSION:
            return set()
        if batch.settings != asdict(self.settings):
            return set()
        return {line for asked in batch.calls.values() for line in _lines_asked(asked).values()}

    def estimated_cost(self, work: Work) -> float:
        """US dollars by the tokens measured in the test, at the batch price. The calls of a batch
        run side by side and may each write the prompt to the cache: it is counted as written."""
        return sum(
            cost_usd(
                self.settings.model,
                {
                    "input_tokens": len(call) * INPUT_TOKENS_PER_PHRASE,
                    "output_tokens": len(call) * OUTPUT_TOKENS_PER_PHRASE,
                    "cache_creation_input_tokens": PROMPT_TOKENS,
                },
                batch=True,
            )
            for call in work.calls
        )

    def _largest_call_bytes(self, work: Work) -> int:
        fixed = len((PHRASE_PROMPT + json.dumps(PHRASE_REPLY_SCHEMA)).encode()) + 1_000
        return fixed + max((len(_message(call).encode()) for call in work.calls), default=0)

    def most_a_call_can_cost(self, work: Work) -> float:
        """US dollars of the dearest call at the batch price: a token for every byte sent and 1,000
        more, all written to the cache, and a reply up to the limit. Raises NoListedPrice for a
        model without a price: no ceiling would hold."""
        usage = {
            "cache_creation_input_tokens": self._largest_call_bytes(work),
            "output_tokens": self.settings.max_tokens,
        }
        return cost_usd(self.settings.model, usage, batch=True)

    def description(self, work: Work) -> str:
        """What there is to do and what it can cost, for the owner."""
        lines = [
            f"words: {work.words}, of which {work.words_with_phrases} have a phrase",
            f"phrases already translated: {work.translated}",
        ]
        if work.answered:
            count = len(work.answered)
            lines.append(f"phrases answered in the call log and not stored yet: {count} (free)")
        if batch := self.batches.open:
            lines.append(
                f"phrases in a batch that is not collected: {work.under_way} (batch "
                f"{batch.batch or 'of unknown id'}, {len(batch.calls)} calls, sent {batch.time}). "
                "The next run collects it first, and its cost counts against that run's ceiling"
            )
        lines.append(f"phrases to translate: {work.to_translate}, in {len(work.calls)} calls")
        if not work.calls:
            return "\n".join(lines)
        most = self.most_a_call_can_cost(work)
        together = len(work.calls) * most
        lines += [
            f"expected cost at the batch price: ${self.estimated_cost(work):.3f} with "
            f"{self.settings.model} (tokens as measured with Haiku 5.5 at high effort; second "
            "asks not counted)",
            f"the most it can cost: ${most:.4f} a call, ${together:.4f} for all calls once",
            "ceiling needed to send all calls in one batch: "
            f"--max-cost {math.ceil(together * 100) / 100:.2f}",
        ]
        return "\n".join(lines)

    def run(self, words: Iterable[str], max_cost: float) -> Outcome:
        """Collect the batch an earlier run left, then send the calls for `words` in rounds and
        store each round's answers before the next. No batch is sent that could take the run's
        spending over `max_cost`; that, and a failure of the batch as a whole, end the run with
        what it has. Only one process at a time may run."""
        budget, outcome = Budget(max_cost), Outcome()
        try:
            if collected := self.batches.collect():
                self._charge(collected, budget, outcome)
                self.tell(
                    f"batch {collected.batch} of an earlier run: {len(collected.costs)} replies, "
                    f"${collected.cost:.4f}"
                )
        except (BatchResultsGone, ProviderError) as error:
            outcome.stopped = self._why_stopped(error)
        self.log = self._read_log()  # the batch's replies are in the file of the run that sent it
        work = self.work(words)
        self.tell(self.description(work))
        self._store(work.answered, outcome)
        outcome.from_log = len(outcome.english)
        waiting = [
            Call(number, phrases, self._request(phrases))
            for number, phrases in enumerate(work.calls, start=1)
        ]
        budget.largest_call = max(budget.largest_call, self.most_a_call_can_cost(work))
        in_one_batch = min(BATCH_MAX_REQUESTS, BATCH_MAX_BYTES // self._largest_call_bytes(work))
        while waiting and not outcome.stopped:
            try:
                size = min(budget.calls_that_fit(len(waiting)), in_one_batch)
                collected = self._send(waiting[:size], size * budget.largest_call)
            except (BatchResultsGone, CostCeilingReached, ProviderError) as error:
                outcome.stopped = self._why_stopped(error)
                break
            self._charge(collected, budget, outcome)
            again = self._take_replies(waiting[:size], collected, outcome)
            waiting = again + waiting[size:]
            self.tell(
                f"{len(outcome.english)} phrases stored, ${budget.spent:.4f} spent, "
                f"{len(waiting)} calls left, of which {len(again)} are second asks"
            )
        outcome.spent = budget.spent
        left = sum(len(call.phrases) for call in waiting)
        outcome.under_way = self.work(words).under_way
        # those of the round whose batch this run leaves behind were asked
        outcome.not_asked = left - (outcome.under_way - work.under_way)
        return outcome

    def _request(self, phrases: list[PhraseToTranslate]) -> str:
        settings = asdict(self.settings)
        return request_digest(settings, PHRASE_PROMPT, _messages(phrases), PHRASE_REPLY_SCHEMA)

    def _send(self, calls: list[Call], most: float) -> Collected:
        """One round: its batch, sent and collected."""
        self.batches.submit(
            self.label,
            PHRASE_TRANSLATOR,
            self.settings,
            PHRASE_PROMPT,
            [_messages(call.phrases) for call in calls],
            PHRASE_REPLY_SCHEMA,
            most,
        )
        collected = self.batches.collect()
        if collected is None:
            raise RuntimeError("the batch just sent is not there to be collected")
        return collected

    def _charge(self, collected: Collected, budget: Budget, outcome: Outcome) -> None:
        for cost in collected.costs.values():
            budget.charge(cost)
        outcome.replies += len(collected.costs)
        outcome.failures += collected.failures.values()

    def _take_replies(
        self, calls: list[Call], collected: Collected, outcome: Outcome
    ) -> list[Call]:
        """Store what the round's whole replies answer; the calls to ask once more."""
        answers = self.log.current().by_line
        second_asks = []
        for call in calls:
            replied = call.request in collected.costs
            whole = replied and all(asked.line in answers for asked in call.phrases)
            if call.again and replied:
                call.again.whole = whole
                self.tell(str(call.again))
            if replied and not whole and not call.again:
                again = SecondAsk(call.number, len(call.phrases), call.request)
                outcome.second_asks.append(again)
                second_asks.append(replace(call, again=again))
            else:
                self._store(call.phrases, outcome)
        return second_asks

    def _why_stopped(self, error: Exception) -> str:
        if not isinstance(error, ProviderError):
            return str(error)
        why = f"a request failed ({error.kind}): {error}"
        batch = self.batches.open
        if batch is None:
            return f"{why}; no batch was sent"
        if batch.batch is None:
            return (
                f"{why}; a batch of {len(batch.calls)} calls may have been created all the same, "
                "and its cost is not in the sum. The next run looks for it before it sends anything"
            )
        return f"{why}; batch {batch.batch} is paid for, and the next run collects it"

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


def _lines_asked(messages: list[dict]) -> dict[int, str]:
    """The lines of a call by their numbers, from its messages."""
    lines = {}
    for asked in messages[0]["content"].split("\n"):
        number, _, line = asked.partition(SEPARATOR)
        lines[int(number)] = line
    return lines
