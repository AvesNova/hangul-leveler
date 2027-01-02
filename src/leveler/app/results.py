"""The numbers and charts of the results page.

Three parts, all as of the moment of the request. `Activity` counts what the reader did.
`Vocabulary` adds up the chance known of words, which is the study blocks' own
(`StudyNumbers.chance_known`): the recall now of a word whose memory counts, the learner model's
chance of any other, with the parameters fitted last (`Reader.last_learner`). The page never fits
and never waits for a fit. The charts of progress (`progress.py`) show the same over the days.

Words are counted by meaning: each distinct word (`text/lexicon/words.py`) once, with its one
chance, also when several share a spelling. The words are those of the dictionary list and every
word outside it that has a memory (one without an entry, or of a rarer spelling). The list is every
word of KRDict whose spelling is among the `MAX_RANK` most frequent, of every class that stands as a
word of its own in writing (`krdict.WORD_CLASSES`, which the word index is made of). Particles,
endings and affixes, which are written attached to a word and learned as grammar, and the entries
that have no word class are no words of the index. The curve by frequency rank and the level are
over the list alone. The frequency list counts spellings, so the words of one spelling sit at one
rank, a rare one at that of a frequent one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from threading import Lock

import numpy as np

from leveler.app import charts, progress
from leveler.app.chart_theme import ANSWER_STYLES, SCALE_LABELS, answer_label, short_number
from leveler.app.reader import Reader, revision
from leveler.app.study_numbers import StudyNumbers
from leveler.learner.current_strength import StrengthLearner
from leveler.learner.event_replay import observed_word
from leveler.learner.features import WordFeatureSource
from leveler.learner.item_bank import MAX_RANK
from leveler.learner.observations import Observation, read_observations
from leveler.learner.quiz_design import RANK_BANDS, band_of
from leveler.learner.reading_evidence import PageView
from leveler.study.reading_pace import counted_seconds
from leveler.study.state import ACTION_TEST, StudyState
from leveler.study.study_day import study_day
from leveler.study.word_memory import WordMemory

CURVE_BINS = 40  # equal-width bins of ln rank
LEAST_WORDS_OF_LEVEL = 5  # a bin with fewer words does not decide the level
# The eojeol of one page of `Activity.pages_read`, a rough measure. The page is that of a novel in
# the reader's own language, which is what they are used to; that is English for now: 300 English
# words, a common rule of thumb for a novel's page, at about 1.3 English words to an eojeol of
# Korean text with the same content. It is not a page of a Korean novel, and not a page of the
# phone reader.
EOJEOL_PER_PAGE = 230
# the charts that need the learner model: one that the page's body only announces, because it is
# worked out when it is drawn, and those of `Vocabulary`
WORDS_KNOWN_CHART = "words_known"
VOCABULARY_CHARTS = ("known_by_band", "chance_known", "bands")
JITTER = 0.015  # vertical, only to separate dots that would overlap


@dataclass(frozen=True)
class Activity:
    """Plain counts over the whole logs. Days are study days (`study_day.py`)."""

    eojeol_read: int  # eojeol of text read for the first time
    reading_days: int  # days on which some were
    reading_seconds: float  # every page view, each up to a longest time (`counted_seconds`)
    # the typical pace of the last days that have one, the last point of the chart
    # (`progress.pace_by_day`), so not `eojeol_read` by `reading_seconds`; None without a point
    eojeol_per_minute: float | None
    cards: int  # words that have a card now
    card_answers: int  # a word's first card and every later showing of it
    tests: int  # words shown in the blocks without their meaning
    card_days: int  # days with an answer in a block
    card_seconds: float  # of those card answers and tests, each up to a longest time
    quiz_answers: int  # of the vocabulary quiz; an answer that the study log also holds is not here
    made_up_answers: int  # those of them on made-up words

    @property
    def pages_read(self) -> int:
        """`eojeol_read` in pages of an English novel (`EOJEOL_PER_PAGE`), to the nearest page."""
        return round(self.eojeol_read / EOJEOL_PER_PAGE)


def activity(
    views: Sequence[PageView], state: StudyState, quiz: Sequence[Observation], time_zone: str
) -> Activity:
    """`views`: `page_views` of the reading log; `quiz`: the answers in the quiz log."""
    read = [view for view in views if view.first_reading]
    answers = state.answered()
    in_blocks = state.answer_ids()
    quiz = [answer for answer in quiz if answer.id not in in_blocks]
    pace = progress.pace_by_day(views, time_zone)
    return Activity(
        eojeol_read=sum(view.counted_groups for view in read),
        reading_days=len({study_day(view.completed_at, time_zone) for view in read}),
        reading_seconds=sum(map(counted_seconds, views)),
        eojeol_per_minute=pace[-1]["pace"] if pace else None,
        cards=len(state.cards),
        card_answers=sum(item.action != ACTION_TEST for item in answers),
        tests=sum(item.action == ACTION_TEST for item in answers),
        card_days=len({item.study_day for item in answers}),
        card_seconds=sum(item.counted_seconds for item in answers),
        quiz_answers=len(quiz),
        made_up_answers=sum(not answer.is_real_word for answer in quiz),
    )


@dataclass(frozen=True)
class Vocabulary:
    words_known: float  # the sum of the chance known over the words counted
    words_counted: int  # the dictionary list and the remembered words outside it
    level: int
    chart_specs: dict[str, dict]


def activity_charts(
    views: Sequence[PageView], state: StudyState, time_zone: str, now: datetime
) -> dict[str, dict]:
    """The specifications of the charts of reading and of the blocks that have anything to show."""
    today = study_day(now, time_zone)
    eojeol = progress.eojeol_by_day(views, time_zone, today)
    minutes = progress.reading_minutes_by_day(views, time_zone, today)
    pace = progress.pace_by_day(views, time_zone)
    lengths = progress.views_by_length(views)
    card_minutes = progress.card_minutes_by_day(state, today)
    calibration = progress.test_calibration(state)
    found = {}
    if eojeol:
        found["eojeol_read"] = charts.day_bars_chart(eojeol, "eojeol", "eojeol read")
    if minutes:
        found["minutes_read"] = charts.day_bars_chart(minutes, "minutes", "minutes read")
    if pace:
        found["pace"] = charts.day_line_chart(pace, "pace", "eojeol per minute", from_zero=True)
    if lengths:
        found["view_lengths"] = charts.view_lengths_chart(lengths)
    if card_minutes:
        found["card_minutes"] = charts.day_bars_chart(
            card_minutes, "minutes", "minutes on cards and tests"
        )
    if calibration:
        found["test_calibration"] = charts.test_calibration_chart(calibration)
    return found


def dictionary_words(source: WordFeatureSource) -> dict[str, int]:
    """The page's list (module docstring) in order of frequency rank: each distinct word with the
    rank of its spelling, which every word of a spelling shares."""
    words = {}
    for spelling, of_spelling in source.lexicon.words.by_headword.items():
        rank = source.frequency_rank(spelling)
        if rank is not None and rank <= MAX_RANK:
            words.update(dict.fromkeys((word.identity for word in of_spelling), rank))
    return dict(sorted(words.items(), key=lambda item: (item[1], item[0])))


def words_counted(dictionary: Mapping[str, int], remembered: Iterable[str]) -> tuple[str, ...]:
    """The list's words, then the words with a memory that are not among them; each once."""
    return (*dictionary, *sorted(set(remembered) - dictionary.keys()))


def vocabulary(
    dictionary: Mapping[str, int],
    counted: Sequence[str],
    chances: Mapping[str, float],
    latest: Sequence[WordAnswer],
) -> Vocabulary:
    """`counted`: `words_counted`; `chances`: the chance known of each of them and of each word with
    a `latest` answer."""
    ranks = np.array(list(dictionary.values()), dtype=int)
    curve = chance_by_rank(ranks, np.array([chances[word] for word in dictionary]))
    return Vocabulary(
        words_known=float(sum(chances[word] for word in counted)),
        words_counted=len(counted),
        level=level_rank(curve),
        chart_specs={
            "chance_known": charts.chance_known_chart(curve, answered_rows(latest, chances)),
            "known_by_band": charts.words_by_band_chart(known_by_band(dictionary, chances)),
            "bands": charts.band_counts_chart(band_rows(latest)),
        },
    )


class ResultsPage:
    """The page's two parts from one reader's logs and learner model. Recall fades, so the
    chances are added up at every request; what does not depend on the moment is kept until
    something it is made from changes."""

    def __init__(self, reader: Reader, numbers: StudyNumbers) -> None:
        self.reader = reader
        self.numbers = numbers
        self._lock = Lock()  # the charts ask for the same vocabulary at once: one works it out
        self._quiz_answers = lru_cache(maxsize=1)(self._read_quiz_answers)
        self._dictionary = lru_cache(maxsize=1)(dictionary_words)
        self._latest = lru_cache(maxsize=1)(self._latest_answers)

    def activity(self, time_zone: str) -> Activity:
        now, logs = datetime.now(UTC), self.numbers.logs
        quiz = self._quiz_answers(revision(self.reader.settings.observations))
        return activity(logs.page_views(now), logs.cards(now).state, quiz, time_zone)

    def activity_charts(self, time_zone: str) -> dict[str, dict]:
        now, logs = datetime.now(UTC), self.numbers.logs
        return activity_charts(logs.page_views(now), logs.cards(now).state, time_zone, now)

    def words_known_chart(self, time_zone: str, now: datetime | None = None) -> dict | None:
        """The words known by study day; None without a learner model or any evidence."""
        learner = self.reader.last_learner
        if learner is None:
            return None
        now, logs = now or datetime.now(UTC), self.numbers.logs
        memories = logs.memories(now).memories  # once: a line may come into the logs meanwhile
        _, counted, chances, _ = self._words(learner, memories, now, time_zone)
        rows = progress.words_known_by_day(
            {word: chances[word] for word in counted},
            learner,
            [*logs.quiz(now).evidence, *logs.cards(now).evidence, *logs.reading(now).evidence],
            memories,
            now,
            time_zone,
        )
        return (
            charts.day_line_chart(rows, "words", "words known", from_zero=False) if rows else None
        )

    def chart(self, name: str, time_zone: str) -> dict | None:
        """The specification of one chart of the page; None when it has nothing to show."""
        if name == WORDS_KNOWN_CHART:
            return self.words_known_chart(time_zone)
        if name in VOCABULARY_CHARTS:
            found = self.vocabulary(time_zone)
            return None if found is None else found.chart_specs[name]
        return self.activity_charts(time_zone).get(name)

    def vocabulary(self, time_zone: str, now: datetime | None = None) -> Vocabulary | None:
        """As of `now` (default: this moment). None without a learner model: none fitted yet, or no
        evidence to fit one on."""
        learner = self.reader.last_learner
        if learner is None:
            return None
        now = now or datetime.now(UTC)
        memories = self.numbers.logs.memories(now).memories
        return vocabulary(*self._words(learner, memories, now, time_zone))

    def _words(
        self,
        learner: StrengthLearner,
        memories: Mapping[str, WordMemory],
        now: datetime,
        time_zone: str,
    ) -> tuple[dict[str, int], tuple[str, ...], dict[str, float], list[WordAnswer]]:
        """The page's list, the words its total counts, the chance known of each of them and of each
        word with an answer, and the latest answers. The total and every chart are made from it."""
        quiz_revision = revision(self.reader.settings.observations)
        with self._lock:
            dictionary = self._dictionary(learner.source)
            latest = self._latest(learner.source, quiz_revision, self.reader.block_answers())
            counted = words_counted(dictionary, memories)
            words = tuple(dict.fromkeys([*counted, *(answer.word for answer in latest)]))
            chances = self.numbers.chance_known(words, now, time_zone, learner)
        return dictionary, counted, dict(zip(words, chances.tolist(), strict=True)), latest

    def _read_quiz_answers(self, _revision: int | None) -> list[Observation]:
        path = self.reader.settings.observations
        return read_observations(path) if path.is_file() else []

    def _latest_answers(
        self,
        source: WordFeatureSource,
        quiz_revision: int | None,
        block_answers: tuple[Observation, ...],
    ) -> list[WordAnswer]:
        return latest_answers([*self._quiz_answers(quiz_revision), *block_answers], source)


def chance_by_rank(ranks: np.ndarray, chances: np.ndarray) -> list[dict]:
    """The mean chance known in equal-width bins of ln rank, with the bin's middle rank and its
    number of words."""
    edges = np.exp(np.linspace(0, np.log(MAX_RANK + 1), CURVE_BINS + 1))
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (ranks >= low) & (ranks < high)
        if in_bin.any():
            rows.append(
                {
                    "rank": round(float(np.sqrt(low * high)), 1),
                    "chance": round(float(chances[in_bin].mean()), 4),
                    "words": int(in_bin.sum()),
                }
            )
    return rows


def level_rank(curve: list[dict]) -> int:
    """The frequency rank where the chance known passes one half: the middle of the first bin of
    `chance_by_rank` below it, so it moves in steps of a third; `MAX_RANK` if there is none."""
    for row in curve:
        if row["words"] >= LEAST_WORDS_OF_LEVEL and row["chance"] < 0.5:
            return round(row["rank"])
    return MAX_RANK


@dataclass(frozen=True)
class WordAnswer:
    """A word's latest answer, on the scale it was given on."""

    word: str  # the distinct word
    spelling: str
    frequency_rank: int
    scale: str
    answer: str


def latest_answers(answers: Sequence[Observation], source: WordFeatureSource) -> list[WordAnswer]:
    """The latest answer to each distinct word that has a rank."""
    latest = {}
    for answer in sorted(answers, key=lambda answer: datetime.fromisoformat(answer.time)):
        if not answer.is_real_word:
            continue
        word = observed_word(answer, source.lexicon.words)
        rank = source.rank_of_word(word)
        if rank is not None:
            latest[word] = WordAnswer(word, answer.word, rank, answer.answer_scale, answer.answer)
    return list(latest.values())


def answered_rows(latest: Sequence[WordAnswer], chances: Mapping[str, float]) -> list[dict]:
    """One dot per answered word at its chance known, with a small seeded vertical jitter, labelled
    with its latest answer on that answer's own scale."""
    jitter = np.random.default_rng(0).uniform(-JITTER, JITTER, len(latest))
    rows = []
    for answer, shift in zip(latest, jitter, strict=True):
        chance = chances[answer.word]
        label, rank = answer_label(answer.scale, answer.answer), answer.frequency_rank
        details = (answer.spelling, f"rank {rank:,}", label, f"chance known {chance:.2f}")
        rows.append(
            {
                "word": answer.word,
                "rank": rank,
                "scale": SCALE_LABELS[answer.scale],
                "answer": label,
                "height": round(float(np.clip(chance + shift, 0, 1)), 3),
                "details": " · ".join(details),
            }
        )
    return rows


def band_label(band: int) -> str:
    """Short axis label of a rank band, e.g. "1k-5k"."""
    low, high = RANK_BANDS[band]
    return f"{short_number(low - 1) if low > 1 else 1}\u2013{short_number(high)}"


def known_by_band(dictionary: Mapping[str, int], chances: Mapping[str, float]) -> list[dict]:
    """Rows band, words: the sum of the chance known over the list's words of each rank band."""
    known = [0.0] * len(RANK_BANDS)
    for word, rank in dictionary.items():
        known[band_of(rank)] += chances[word]
    return [
        {"band": band_label(band), "words": round(float(words), 1)}
        for band, words in enumerate(known)
    ]


def band_rows(latest: Sequence[WordAnswer]) -> list[dict]:
    """Per rank band, how many words have each answer as their latest: one count per answer
    of each scale that has answers (an answer on three buttons is never counted with one on
    four)."""
    counts = {key: np.zeros(len(RANK_BANDS), dtype=int) for key in ANSWER_STYLES}
    for answer in latest:
        band = band_of(answer.frequency_rank)
        if band >= 0:
            counts[answer.scale, answer.answer][band] += 1
    scales_present = {answer.scale for answer in latest}
    return [
        {
            "band": band_label(band),
            "scale": SCALE_LABELS[scale],
            "answer": answer_label(scale, answer),
            "answer_order": order,
            "count": int(counts[scale, answer][band]),
        }
        for band in range(len(RANK_BANDS))
        for order, (scale, answer) in enumerate(ANSWER_STYLES)
        if scale in scales_present
    ]
