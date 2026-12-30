"""The answers of the vocabulary quiz that ended in the word's meaning, as sights of the word."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from leveler.learner.event_replay import answer_was_seen, observed_word
from leveler.learner.observations import (
    FOUR_BUTTON_SCALE,
    MATCH_GRADES,
    Observation,
    quiz_window,
    unaided_self_grade,
)
from leveler.scheduling.card_memory import card_grade
from leveler.scheduling.fsrs7 import Grade
from leveler.study.word_memory import FROM_QUIZ, WordEvent
from leveler.text.lexicon.words import WordIndex


def quiz_grade(observation: Observation) -> Grade:
    """The grade of an answer before the meaning was shown, by the rule of a card (`card_grade`).
    The three buttons of earlier quizzes: "know" is Good unless the reveal showed a miss, the rest
    is Again. The rating after an old multiple-choice question was helped by its options and is not
    used."""
    second = unaided_self_grade(observation)
    if observation.answer_scale == FOUR_BUTTON_SCALE:
        return card_grade(observation.answer, second or "known")
    missed = second == MATCH_GRADES[0]
    return Grade.GOOD if observation.answer == "know" and not missed else Grade.AGAIN


def quiz_sights(answers: Iterable[Observation], words: WordIndex) -> Iterator[WordEvent]:
    """The sights among `answers` (their corrections applied), each at the time it was finished."""
    for answer in answers:
        if answer.is_real_word and answer_was_seen(answer):
            _, finished = quiz_window(answer)
            word = observed_word(answer, words)
            yield WordEvent(word, answer.id, finished, quiz_grade(answer), FROM_QUIZ)
