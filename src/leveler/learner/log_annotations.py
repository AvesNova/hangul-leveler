"""Records in the observation log that comment on an answer instead of being one.

All are appended after the answer they concern; the answer's own line is never edited.

  flag        the learner marked an item as odd ("this made-up word looks like a real loanword").
              The latest flag line of an item decides whether it is flagged now. Flags are not
              evidence about what the learner knows and never enter a model fit.
  learn_later the learner starred a word to learn later ("wanted" true) or took the star off
              again. The latest line of an item decides. Like flags, never enters a model fit.
  correction  the learner changed a response after giving it (a misclick). The
              original tap stays in the log, since misclicks are data; the reader applies the
              corrections so that models see the corrected value.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from leveler.learner.screen_times import check_local_time

KIND_FLAG = "flag"
KIND_CORRECTION = "correction"
KIND_LEARN_LATER = "learn_later"

FIELD_ANSWER = "answer"
FIELD_SELF_GRADE = "self_grade"
CORRECTABLE_FIELDS = (FIELD_ANSWER, FIELD_SELF_GRADE)
# Old logs hold corrections of the multiple-choice pick (no longer asked or corrected); they must
# still parse and apply (observations.apply_correction).
OLD_FIELD_MULTIPLE_CHOICE = "multiple_choice"


@dataclass(frozen=True)
class FlagRecord:
    """The learner (un)flagged an item.

    id           unique within the log
    time         when the learner did it, on the phone's local clock (with its UTC offset)
    target       id of the observation the flag is about
    word         the item's word, so the line reads on its own
    screen       the screen showing when the flag button was tapped
    flagged      True when the flag was set, False when it was taken off again
    note         the learner's short comment, or None
    """

    id: str
    time: str
    source: str
    target: str
    word: str
    screen: str
    flagged: bool
    note: str | None
    kind: str = KIND_FLAG

    def __post_init__(self) -> None:
        if not self.id or not self.target:
            raise ValueError("a flag needs an id and a target")
        if self.kind != KIND_FLAG:
            raise ValueError(f"not a flag: kind {self.kind!r}")
        check_local_time(self.time)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LearnLaterRecord:
    """The learner (un)starred a word as one to learn later.

    id        unique within the log
    time      when the learner did it, on the phone's local clock (with its UTC offset)
    target    id of the observation the star is about
    word      the item's word, so the line reads on its own
    wanted    True when the star was set, False when it was taken off again
    """

    id: str
    time: str
    source: str
    target: str
    word: str
    wanted: bool
    kind: str = KIND_LEARN_LATER

    def __post_init__(self) -> None:
        if not self.id or not self.target:
            raise ValueError("a learn-later line needs an id and a target")
        if self.kind != KIND_LEARN_LATER:
            raise ValueError(f"not a learn-later line: kind {self.kind!r}")
        check_local_time(self.time)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CorrectionRecord:
    """The learner changed one field of an answer.

    time       when the learner changed it, on the phone's local clock (with its UTC offset)
    target     id of the observation changed
    field      the response field being corrected
    old, new   the values before and after (the first change's `old` is the original tap)
    """

    id: str
    time: str
    source: str
    target: str
    field: str
    old: str | None
    new: str | None
    kind: str = KIND_CORRECTION

    def __post_init__(self) -> None:
        if not self.id or not self.target:
            raise ValueError("a correction needs an id and a target")
        if self.kind != KIND_CORRECTION:
            raise ValueError(f"not a correction: kind {self.kind!r}")
        if self.field not in (*CORRECTABLE_FIELDS, OLD_FIELD_MULTIPLE_CHOICE):
            raise ValueError(f"cannot correct field {self.field!r}")
        check_local_time(self.time)

    def to_dict(self) -> dict:
        return asdict(self)
