"""Made-up lines of a study log, and the numbers of a few made-up words, for the block tests."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np

from leveler.learner.observations import FOUR_BUTTON_SCALE
from leveler.scheduling.card_memory import CardMemory, card_grade, scheduled
from leveler.scheduling.fsrs7 import Grade, initial_state
from leveler.scheduling.knowledge_start import KnowledgeStart
from leveler.study.answer_times import FIRST_GUESS
from leveler.study.recall_correction import RecallCorrection
from leveler.study.review_load import NewCardForecast, first_week
from leveler.study.settings import StudySettings
from leveler.study.state import EVIDENCE_HERE, StudyState
from leveler.study.value import ActionValue
from leveler.study.word_memory import Step, WordEvent

ZONE = "Asia/Seoul"
NOW = datetime(2026, 12, 1, 1, 0, tzinfo=UTC)  # 10:00 in Seoul
PLAIN_START = KnowledgeStart(0.0, 0.0, 0.0, 0.0)  # FSRS's own first states
PASS, FAIL = "known", "unknown"
NO_CORRECTION = RecallCorrection()


def due_card(due: datetime, state=None, days: float = 10.0) -> CardMemory:
    """A memory reviewed last `days` before it is due."""
    state = state or initial_state(Grade.GOOD)
    return CardMemory(state, due - timedelta(days=days), days, days, due)


class StudyLog:
    """Writes lines the way `StudyBlocks` does, folding them as it goes."""

    def __init__(self) -> None:
        self.lines: list[dict] = []
        self.state = StudyState()
        # of each chosen word, and what each card answer did to its memory, by its id: the tests say
        # them, where the app works them out from the events (`word_memory.py`)
        self.schedule: dict[str, CardMemory] = {}
        self.steps: dict[str, Step] = {}

    def write(self, kind: str, at: datetime, **fields) -> dict:
        line = {"id": f"line-{len(self.lines)}", "kind": kind, "time": at.isoformat(), **fields}
        self.state.apply(line)
        self.lines.append(line)
        return line

    def start(self, name: str = "b", at=NOW, minutes: float = 15.0, seed: int = 1, **settings):
        self.write(
            "block_start", at, block=name, book="book", place=[0, 0], chosen_seconds=60 * minutes,
            time_zone=ZONE, seed=str(seed), settings=StudySettings(**settings).to_dict(),
        )  # fmt: skip
        return self.state.blocks[name]

    def show(self, word, action="test", at=NOW, block="b", reason=None, held=None, forecast=None,
             by_random_part=False) -> str:  # fmt: skip
        """`held`: how the coin of a test fell; None: it carried none."""
        item = f"item-{len(self.lines)}"
        coin = None if held is None else {"chance": 0.1, "draw": 0.0, "held": held, "days": 21.0}
        self.write(
            "item_shown", at, block=block, item=item, action=action, word=word,
            part_of_speech="NOUN", gloss=f"meaning of {word}", with_reveal=action != "test",
            reason=reason, hold_back=coin, forecast=forecast, by_random_part=by_random_part,
        )  # fmt: skip
        return item

    def answer(self, item, answer=PASS, at=NOW, seconds=6.0, memory=None, recall=None,
               dropped=False) -> dict:  # fmt: skip
        """`memory`: of the word after a card answer; `recall`: forecast just before it."""
        shown = self.state.items[item]
        second_tap = "known" if answer in ("guess", PASS) else FAIL
        fields = {}
        if shown.action != "test":
            grade = card_grade(answer, second_tap)
            memory = memory or scheduled(initial_state(grade), at, 0.8, 0.5)
            fields = {"grade": grade.name, "dropped": dropped}
            event = WordEvent(shown.word, f"line-{len(self.lines)}", at, grade, "card")
            self.steps[event.id] = Step(event, recall, memory.state, memory.last_review)
            self.schedule[shown.word] = memory
        screen = {
            "screen": "answer", "shown_at": at.isoformat(), "answered_at": at.isoformat(),
            "duration_ms": 1000 * seconds, "choice": answer,
        }  # fmt: skip
        return self.write(
            "answer", at, block=shown.block, item=item, word=shown.word, action=shown.action,
            answer_scale=FOUR_BUTTON_SCALE, answer=answer,
            self_grade=second_tap if shown.with_reveal else None, evidence_in=EVIDENCE_HERE,
            session_started_at=at.isoformat(), time_zone=ZONE, screens=[screen], **fields,
        )  # fmt: skip

    def test(self, word, answer=PASS, at=NOW, **shown) -> None:
        self.answer(self.show(word, at=at, **shown), answer, at)

    def card(self, word, memory: CardMemory, first=NOW - timedelta(days=30), block="old") -> None:
        """A card started at `first` whose memory now is `memory`."""
        if block not in self.state.blocks:
            self.start(block, first)
        self.answer(self.show(word, "teach", first, block), PASS, first, memory=memory)

    def end(self, block="b", at=NOW, reason="time_up") -> None:
        items = len(self.state.blocks[block].items)
        self.write("block_end", at, block=block, reason=reason, items=items)


def numbers_of(words, log: StudyLog, at=NOW, chance=0.4, gain=None, value=None, rates=None,
               remembered=()):  # fmt: skip
    """What `next_item` reads of `WordNumbers`. `gain`: of a test or a teaching of each word;
    `value`: per second, of a review of each word that has a card. `remembered`: words that have a
    memory and are not chosen."""
    count = len(words)
    chance = np.broadcast_to(np.asarray(chance, dtype=float), count).copy()
    gain = np.asarray(gain if gain is not None else np.linspace(2, 1, count), dtype=float)
    seconds = FIRST_GUESS
    new_card = NewCardForecast.of(PLAIN_START, seconds, 21, 0.8, NO_CORRECTION)
    even = np.full(count, 0.5)
    failed, passed = (first_week(new_card.after(result, even)) for result in (False, True))
    per_second = np.asarray(value if value is not None else np.ones(count), dtype=float)
    return SimpleNamespace(
        at=at,
        words=tuple(words),
        rows={word: row for row, word in enumerate(words)},
        chance_known=chance,
        has_memory=np.array([word in log.state.cards or word in remembered for word in words]),
        chosen=np.array([word in log.state.cards for word in words]),
        memories={**log.state.cards, **dict.fromkeys(remembered)},
        schedule=log.schedule,
        value_once_failed=gain / failed,
        test=ActionValue(gain, seconds.test + (1 - chance) * failed),
        teaching=ActionValue(gain, (1 - chance) * failed + chance * passed),
        review=ActionValue(per_second * 10, np.full(count, 10.0)),
        general_rate=np.asarray(rates if rates is not None else np.ones(count), dtype=float),
        seconds=seconds,
        read_without_lookup=even,
        new_card_seconds=new_card.seconds(even, chance),
        typical_new_card_seconds=new_card.seconds(np.array([0.5]), np.zeros(1))[0],
        correction=NO_CORRECTION,
    )
