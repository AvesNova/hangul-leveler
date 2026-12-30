"""The answers of the study blocks that the learner model learns from: every test, and a word's
first card. The model reads them from the study log, as the vocabulary answers they are. A card's
later answers stay with the scheduler. An answer counts as corrected later, for the word the item
stands for now (`card_repair`), on the buttons it was given on."""

from __future__ import annotations

from collections.abc import Sequence

from leveler.learner.observations import (
    KIND_VOCABULARY_ANSWER,
    PATH_SELF_TEST,
    PURPOSE_GENERAL,
    FollowUp,
    Observation,
)
from leveler.learner.screen_times import ScreenTimes
from leveler.study.state import EVIDENCE_HERE, KIND_ANSWER, StudyState
from leveler.text.lexicon.words import WordIndex

OBSERVATION_SOURCE = "study-block"


def evidence_answers(
    lines: Sequence[dict], words: WordIndex, apply_corrections: bool = True
) -> tuple[Observation, ...]:
    """The evidence in the log's `lines`, in their order. Without `apply_corrections`, the taps as
    first pressed."""
    state = StudyState.from_lines(lines)
    found = []
    for line in lines:
        if line["kind"] != KIND_ANSWER or line["evidence_in"] != EVIDENCE_HERE:
            continue
        item = state.items[line["item"]]
        answer, second_tap = line["answer"], line["self_grade"]
        if apply_corrections:
            answer, second_tap = item.answer, item.self_grade
        times = ScreenTimes.from_dict(line)
        found.append(
            Observation(
                id=line["id"],
                time=line["time"],
                source=f"{OBSERVATION_SOURCE}/{line['block']}",
                kind=KIND_VOCABULARY_ANSWER,
                word=words.headword(item.word),
                part_of_speech=None,
                is_real_word=True,
                answer_scale=line["answer_scale"],
                answer=answer,
                response_ms=times.screens[0].duration_ms,
                purpose=PURPOSE_GENERAL,
                selection=None,
                follow_up=FollowUp.none(None)
                if second_tap is None
                else FollowUp(PATH_SELF_TEST, None, None, None, second_tap),
                screen_times=times,
                distinct_word=item.word,
            )
        )
    return tuple(found)
