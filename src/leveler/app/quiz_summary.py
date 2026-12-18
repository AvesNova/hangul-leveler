"""The end-of-session summary: counts, the words to look at again and the words starred to learn
later, from the observation log."""

from __future__ import annotations

from dataclasses import dataclass

from leveler.app.chart_theme import ANSWER_STYLES, answer_label
from leveler.learner.item_bank import Item
from leveler.learner.observations import FOUR_BUTTON_SCALE, Observation, read_log
from leveler.learner.quiz_session import QUIZ_SOURCE

# First taps that claim the word's meaning (either scale): on a made-up word, worth a look.
CLAIMS_OF_KNOWLEDGE = ("known", "guess", "know")
# Why a real word is listed for review on the three buttons (sessions from before), by its
# first tap or, failing that, by its self-grade.
THREE_BUTTON_REVIEW_REASONS = {
    "new": "new",
    "miss": "meaning missed",
    "unrecognized": "meaning not recognized",
}


def review_reason(observation: Observation) -> str | None:
    """Why a real word's answer puts it on the list to look at again (None: it does not). Four
    buttons: the first tap was unknown, or the tap after the meaning was."""
    second = observation.follow_up.self_grade
    if observation.answer_scale == FOUR_BUTTON_SCALE:
        if observation.answer == "unknown":
            return "unknown"
        return "unknown after the meaning" if second == "unknown" else None
    reasons = THREE_BUTTON_REVIEW_REASONS
    return reasons.get(observation.answer) or reasons.get(second)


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
    # answer label -> real words answered so; the session's own scale, most knowledge first
    answer_counts: dict[str, int]
    made_up_shown: int
    review: list[ReviewWord]
    starred: list[ReviewWord]  # words starred to learn later (reason is empty)


def summarise_session(session: SessionLog, meanings: dict[str, str]) -> SessionSummary:
    """Summary of one session. `meanings` maps a word to its gloss. Flagged words are listed for
    review (marked) whatever the answer was; starred words get a list of their own.

    The counts are per answer of the scale the session was answered on: a session of today on
    the four buttons, one from before on the three (shown as what it was, never recounted on
    the other scale). A word is listed for review when its first tap claimed the least (unknown;
    "new" on three buttons) or its tap after the meaning was negative."""
    scales = {observation.answer_scale for observation in session.observations}
    if len(scales) > 1:
        raise ValueError(f"a session was answered on more than one scale: {sorted(scales)}")
    scale = scales.pop() if scales else FOUR_BUTTON_SCALE
    labels = {answer: answer_label(s, answer) for s, answer in ANSWER_STYLES if s == scale}
    counts = dict.fromkeys(labels.values(), 0)
    review, starred, made_up_shown = [], [], 0
    for observation in session.observations:
        flagged = observation.id in session.flagged_ids
        reason, meaning = None, meanings.get(observation.word)
        if not observation.is_real_word:
            made_up_shown += 1
            meaning = f"made up from {observation.base_word}" if observation.base_word else None
            if observation.answer in CLAIMS_OF_KNOWLEDGE:
                reason = f"made-up word, answered {observation.answer}"
        else:
            counts[labels[observation.answer]] += 1
            reason = review_reason(observation)
        if reason or flagged:
            review.append(ReviewWord(observation.word, reason or "flagged", meaning, flagged))
        if observation.id in session.learn_later_ids:
            starred.append(ReviewWord(observation.word, "", meaning))
    return SessionSummary(
        len(session.observations) - made_up_shown,
        counts,
        made_up_shown,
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
