"""The end-of-session summary: counts, the words to look at again and the words starred to learn
later, from the observation log."""

from __future__ import annotations

from dataclasses import dataclass

from leveler.app.chart_theme import answer_label
from leveler.learner.item_bank import Item
from leveler.learner.observations import Observation, read_log
from leveler.learner.occasions import ANSWER_CLASS_OF, ANSWER_CLASSES
from leveler.learner.quiz_session import QUIZ_SOURCE


@dataclass(frozen=True)
class ReviewWord:
    """A word the learner should look at: `reason` says why; `meaning` is None if unknown.
    `flagged`: the learner marked the item as odd."""

    word: str
    reason: str
    meaning: str | None
    flagged: bool = False


@dataclass(frozen=True)
class SessionLog:
    """One session's records: its observations in the order asked (corrections applied), and the
    ids of those the learner flagged or starred to learn later."""

    observations: list[Observation]
    flagged_ids: frozenset[str]
    learn_later_ids: frozenset[str]


@dataclass(frozen=True)
class SessionSummary:
    answered: int
    answer_counts: dict[str, int]  # answer label -> real words answered so
    made_up_shown: int
    choices_asked: int  # multiple-choice questions asked
    choices_right: int
    review: list[ReviewWord]
    starred: list[ReviewWord]  # words starred to learn later (reason is empty)


def summarise_session(session: SessionLog, meanings: dict[str, str]) -> SessionSummary:
    """Summary of one session. `meanings` maps a word to its gloss. Flagged words are listed for
    review (marked) whatever the answer was; starred words get a list of their own."""
    counts = {answer_label(answer): 0 for answer in ANSWER_CLASSES}
    review, starred, made_up_shown, choices = [], [], 0, []
    for observation in session.observations:
        flagged = observation.id in session.flagged_ids
        reason, meaning = None, _meaning(observation, meanings)
        if not observation.is_real_word:
            made_up_shown += 1
            meaning = f"made up from {observation.base_word}" if observation.base_word else None
            if ANSWER_CLASS_OF[observation.answer] == "know":
                reason = "made-up word, answered know"
        else:
            counts[answer_label(ANSWER_CLASS_OF[observation.answer])] += 1
            choice = observation.follow_up.multiple_choice
            if choice:
                choices.append(choice.correct)
            if ANSWER_CLASS_OF[observation.answer] == "dont_know":
                reason = "new"
            elif choice and not choice.correct:
                reason = "multiple choice missed"
            elif observation.follow_up.self_grade == "miss":
                reason = "meaning missed"
            elif observation.follow_up.self_grade == "unrecognized":
                reason = "meaning not recognized"
        if reason or flagged:
            review.append(ReviewWord(observation.word, reason or "flagged", meaning, flagged))
        if observation.id in session.learn_later_ids:
            starred.append(ReviewWord(observation.word, "", meaning))
    return SessionSummary(
        len(session.observations) - made_up_shown,
        counts,
        made_up_shown,
        len(choices),
        sum(choices),
        review,
        starred,
    )


def session_log(log_path, session_id: str) -> SessionLog:
    """The records of one quiz session."""
    source = f"{QUIZ_SOURCE}/{session_id}"
    log = read_log(log_path)
    observations = [o for o in log.observations if o.source == source]
    return SessionLog(observations, frozenset(log.flagged_ids()), frozenset(log.learn_later_ids()))


def meanings_of(items: list[Item]) -> dict[str, str]:
    return {item.word: item.gloss for item in items if item.gloss}


def _meaning(observation: Observation, meanings: dict[str, str]) -> str | None:
    choice = observation.follow_up.multiple_choice
    if choice:
        return choice.correct_option
    return meanings.get(observation.word)
