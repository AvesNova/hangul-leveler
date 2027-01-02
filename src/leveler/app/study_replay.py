"""Makes the choices of a logged block again from its seed, and says whether they come out the same.

For each item of the block the state is folded from the log's lines before it, the numbers are asked
as of its time, with the settings of the block and the learner fit it was chosen with
(`LearnerFits`), and the same functions decide (`study/next_item.py`) and draw the front
(`study/fronts.py`). Four things can make a choice come out differently although the code is right,
and the replay names them: the fit is not kept any more; the texts ahead have changed (a section was
written since); the evidence about words is not what it was (a page read before the choice whose
record reached the server after it, or a change since of the rule for what a page read says about
its words, `learner/reading_evidence.py`); or the dictionary tables or the lexicon have changed,
which say what words there are, which have homonyms and which phrases a front is drawn from. Any
other change of the code, or of the numbers a card's memory starts from, shows as a difference with
none of them. So may a block logged before a memory counted only from its first pass
(`study/chance_known.py`): new work is ranked, and the phrases of its fronts are chosen, by other
chances known than it had.

A block from before a word kept its front for the study day is refused: its fronts were drawn by
another rule, which this code does not have.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from leveler.app.learner_fits import LearnerFits
from leveler.app.reader import Reader
from leveler.app.study_numbers import StudyNumbers
from leveler.app.word_fronts import WordFronts
from leveler.stored import read_jsonl
from leveler.study.fronts import SPAN_STUDY_DAY
from leveler.study.next_item import END, ENDS_BY_RULE, next_item
from leveler.study.state import KIND_BLOCK_END, KIND_ITEM_SHOWN, StudyState


@dataclass(frozen=True)
class ReplayedChoice:
    number: int
    # (action, word, reason, chance, the rule's chance, how the coin fell, the front), or
    # ("end", None, reason, None, None, None, None)
    logged: tuple
    replayed: tuple
    fit_kept: bool
    same_texts: bool
    same_evidence: bool
    same_tables: bool

    @property
    def same(self) -> bool:
        return self.logged == self.replayed


def drawn(front: dict) -> dict:
    """What the draw of a front decided: without the chances known it was decided from, which are
    logged for the reader of the log, like an item's forecast."""
    return {**front, "other_words": [other["word"] for other in front["other_words"]]}


def replay_block(
    reader: Reader, block_id: str, numbers: StudyNumbers | None = None
) -> list[ReplayedChoice]:
    """The choices of the block, in order, and its end unless the reader ended it. Raises
    KeyError for a block that is not in the log, and ValueError for one whose choices were made by
    other rules: carried over from the earlier log, or older than the rule for fronts."""
    numbers, fronts = numbers or StudyNumbers(reader), WordFronts(reader)
    fits = LearnerFits(reader.settings.cache_dir)
    at_hand = reader.learner_at_hand()
    learners = {}
    state = StudyState()
    choices = []
    last_model = None
    for line in read_jsonl(reader.study_log):
        by_rule = line["kind"] == KIND_BLOCK_END and line["reason"] in ENDS_BY_RULE
        if line.get("block") == block_id and (line["kind"] == KIND_ITEM_SHOWN or by_rule):
            block = state.blocks[block_id]
            now = datetime.fromisoformat(line["time"])
            last_model = line.get("model", last_model)
            if last_model is None:
                raise ValueError(f"block {block_id} was carried over: its choices name no model")
            if not by_rule and line["front"]["span"] != SPAN_STUDY_DAY:
                raise ValueError(
                    f"block {block_id} is older than the rule that the bare word is drawn like any "
                    "phrase and a word keeps its front for the study day"
                )
            fingerprint = last_model["fit"]
            if fingerprint not in learners:
                learners[fingerprint] = fits.load(fingerprint, at_hand.source)
            fitted = learners[fingerprint]
            moment = numbers.at(block.book, now, block.time_zone, block.settings, fitted or at_hand)
            asked = fronts.can_be_asked(moment, block.settings)
            made = next_item(state, block, moment, asked, now, block.settings)
            front = None
            if made.word is not None:
                front = drawn(
                    fronts.front(made.word, made.action, state, block, moment, block.settings)
                )
            logged = (END, None, line["reason"], None, None, None, None)
            if not by_rule:
                names = ("action", "word", "reason", "chance", "rule_chance", "hold_back")
                logged = (*(line[name] for name in names), drawn(line["front"]))
            choices.append(
                ReplayedChoice(
                    len(block.items) + 1,
                    logged,
                    (
                        made.action or made.kind,
                        made.word,
                        made.reason,
                        made.chance,
                        made.rule_chance,
                        made.hold_back,
                        front,
                    ),
                    fitted is not None,
                    moment.texts == last_model["texts"],
                    by_rule or moment.learner.fingerprint == last_model["learner"],
                    fronts.tables() == last_model["tables"],
                )
            )
        state.apply(line)
    if block_id not in state.blocks:
        raise KeyError(block_id)
    return choices
