"""What stands on the front of a test or a card: the bare word, or a dictionary phrase that uses it.

A phrase qualifies when the reader probably knows each of its other words. What a front is drawn
from, for a word that has none in this study day yet:

    no homonyms, a phrase qualifies     the phrases that qualify and the bare word
    no homonyms, none qualifies         the bare word
    homonyms, a phrase qualifies        the phrases: the bare spelling does not say which word is
                                        asked
    homonyms, none qualifies            the bare word all the same, and the log says so

The bare word is one front like any other. The last few different fronts of the word are left out
while others are left (`fronts_not_repeated`), and each of the rest is as likely. So a word with at
most one front more than that comes to show them in turn. The draw has a stream of random numbers of
its own (`next_item.generator`), so it changes no other choice of the block and can be made again
from the log.

A word keeps its front for the rest of the study day (`study_day.py`). All items of a block belong
to the day the block started in, so a block that runs past the end of a day changes no front.

A card starts with the word's first-listed sense, the one its back always shows: when a phrase of
that sense qualifies, the front of a card's first showing is drawn from those phrases and the bare
word alone. This goes before the front the word had earlier in the study day, as a test: the kind of
front stays, and so does a phrase of the first sense, but a phrase of another sense is replaced. So
a front changes at most once in a day, from the test to the card. Tests and later showings draw over
all senses, for a wider range of evidence.

A front as the log holds it (`Front.to_dict`):

    kind            "bare" or "phrase"
    text, marked    what is shown, and the characters [from, to) of the word in a phrase
    sense           {"entry", "number"} of the dictionary: the one the phrase illustrates, for a
                    bare word the first listed; null for a word the dictionary does not have
    why             which of the four cases above it was; "both_kinds": the first
    chance          that this very front was drawn, when it was drawn; for one that replaced the
                    front of a test, given that it is a phrase
    chance_bare     that the draw which decided the kind of front came out bare; a phrase had the
                    rest. 0 or 1 when one kind alone was left to draw from
    homonyms        whether the word shares its spelling with another word
    qualifying, drawn_from    how many phrases qualified, and how many were left to draw from
    other_words     of a phrase: each other word with its chance known at the draw
    first_sense_rule    whether the card starts with a phrase of the first-listed sense by the rule
                    above: "applied", also when such a phrase was kept; or the first reason of these
                    why not: "not_first_showing"; "bare": the front is the bare word;
                    "no_phrase_of_first_sense": none of that sense qualifies
    span            how long a word kept its front when this item was shown: "study_day", or "block"
                    in items from before data format 19. Those were also drawn by another rule: the
                    bare word with chance one half whenever a phrase qualified, and only phrases
                    were left out for having been shown lately
    first_in_span   false when the word had a front before in this span, kept or replaced
    changed_in_span true when it differs from the front the word had last in this span
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from leveler.study.settings import StudySettings
from leveler.study.state import Block, StudyState
from leveler.study.study_day import study_day

BARE, PHRASE = "bare", "phrase"

WHY_BOTH_KINDS = "both_kinds"
WHY_NO_PHRASE = "no_phrase"
WHY_HOMONYMS = "homonyms"
WHY_HOMONYMS_WITHOUT_PHRASE = "homonyms_without_phrase"

FIRST_SENSE_APPLIED = "applied"
FIRST_SENSE_NOT_FIRST_SHOWING = "not_first_showing"
FIRST_SENSE_BARE = "bare"
FIRST_SENSE_WITHOUT_PHRASE = "no_phrase_of_first_sense"

SPAN_STUDY_DAY = "study_day"

FEWEST_EOJEOL, MOST_EOJEOL = 2, 3  # of a phrase on a front


@dataclass(frozen=True)
class Sense:
    """One numbered sense of a dictionary entry, with its meaning in the explaining language."""

    entry: str
    number: int
    meaning: str

    def key(self) -> dict:
        return {"entry": self.entry, "number": self.number}


@dataclass(frozen=True)
class Phrase:
    """A dictionary phrase in which its headword was found (`text/phrase_target.py`)."""

    text: str
    start: int
    end: int
    other_words: tuple[str, ...]
    sense: Sense


@dataclass(frozen=True)
class Front:
    kind: str
    text: str
    marked: list[int] | None
    sense: dict | None
    why: str
    chance: float
    chance_bare: float
    homonyms: bool
    qualifying: int
    drawn_from: int
    other_words: list[dict]
    first_sense_rule: str
    span: str = SPAN_STUDY_DAY
    first_in_span: bool = True
    changed_in_span: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def qualifies(phrase: Phrase, chance_known: Callable[[str], float], least: float) -> bool:
    """Whether the reader probably knows every other word of the phrase."""
    return all(chance_known(word) >= least for word in phrase.other_words)


def front_of_study_day(state: StudyState, block: Block, word: str) -> dict | None:
    """The front the word had last in the study day of `block`, as logged; None when it was not
    shown in it. A block's items belong to the day the block started in."""
    last = next((item for item in reversed(state.items.values()) if item.word == word), None)
    if last is None:
        return None
    started = (state.blocks[last.block].started, block.started)
    last_day, today = (study_day(at, block.time_zone) for at in started)
    return last.shown["front"] if last_day == today else None


def kept_front(front: dict, first_sense_rule: str) -> dict:
    """A front of earlier in the study day, as it is logged when the word is shown with it again."""
    return {
        **front,
        "first_sense_rule": first_sense_rule,
        "span": SPAN_STUDY_DAY,
        "first_in_span": False,
        "changed_in_span": False,
    }


def last_fronts(state: StudyState, word: str, most: int) -> list[str]:
    """The texts of the last different fronts shown for the word, up to `most`, the latest first."""
    shown: dict[str, None] = {}
    for item in reversed(state.items.values()):
        if len(shown) >= most:
            break
        front = item.shown["front"] if item.word == word else None
        if front is not None:
            shown.setdefault(front["text"])
    return list(shown)


def draw_front(
    spelling: str,
    first_sense: Sense | None,
    phrases: Sequence[Phrase],
    homonyms: bool,
    shown_last: Sequence[str],
    first_showing: bool,
    chance_known: Callable[[str], float],
    settings: StudySettings,
    draws: np.random.Generator,
) -> Front:
    """The front of a word that has none in its study day yet (module docstring). `phrases`: all
    that the word can have; `shown_last`: the fronts shown for it lately, the latest first;
    `first_showing`: the word's card starts with this item."""
    fit = [p for p in phrases if qualifies(p, chance_known, settings.phrase_words_known)]
    if fit:
        why = WHY_HOMONYMS if homonyms else WHY_BOTH_KINDS
    else:
        why = WHY_HOMONYMS_WITHOUT_PHRASE if homonyms else WHY_NO_PHRASE
    of_first_sense = [p for p in fit if first_showing and p.sense == first_sense]
    # what can stand on the front, by its text; None: the bare word
    candidates: dict[str, Phrase | None] = {p.text: p for p in of_first_sense or fit}
    if why != WHY_HOMONYMS:
        candidates.setdefault(spelling, None)
    left = _without_the_latest(list(candidates), shown_last)
    phrases_left = sum(candidates[text] is not None for text in left)
    chance = 1 / len(left)
    chance_bare = chance * (len(left) - phrases_left)
    phrase = candidates[left[int(draws.integers(len(left)))]]
    if not first_showing:
        rule = FIRST_SENSE_NOT_FIRST_SHOWING
    elif phrase is None:
        rule = FIRST_SENSE_BARE
    else:
        rule = FIRST_SENSE_APPLIED if of_first_sense else FIRST_SENSE_WITHOUT_PHRASE
    how = (why, chance, chance_bare, homonyms, len(fit), phrases_left)
    if phrase is None:
        sense = first_sense.key() if first_sense else None
        return Front(BARE, spelling, None, sense, *how, [], rule)
    return _phrase_front(phrase, how, rule, chance_known)


def first_card_front(
    earlier: dict,
    first_sense: Sense | None,
    phrases: Sequence[Phrase],
    shown_last: Sequence[str],
    chance_known: Callable[[str], float],
    settings: StudySettings,
    draws: np.random.Generator,
) -> dict:
    """The front, as logged, of a card that starts in a study day in which the word had the front
    `earlier` as a test. The kind is not drawn again: a bare word stays bare, and a phrase of
    another sense than the first gives way to a phrase of the first, when one qualifies."""
    if earlier["kind"] == BARE:
        return kept_front(earlier, FIRST_SENSE_BARE)
    if earlier["sense"] == first_sense.key():
        return kept_front(earlier, FIRST_SENSE_APPLIED)
    fit = [p for p in phrases if qualifies(p, chance_known, settings.phrase_words_known)]
    of_first_sense = {p.text: p for p in fit if p.sense == first_sense}
    if not of_first_sense:
        return kept_front(earlier, FIRST_SENSE_WITHOUT_PHRASE)
    left = _without_the_latest(list(of_first_sense), shown_last)
    phrase = of_first_sense[left[int(draws.integers(len(left)))]]
    of_earlier = (earlier["chance_bare"], earlier["homonyms"])
    how = (earlier["why"], 1 / len(left), *of_earlier, len(fit), len(left))
    front = _phrase_front(phrase, how, FIRST_SENSE_APPLIED, chance_known)
    return {**front.to_dict(), "first_in_span": False, "changed_in_span": True}


def _phrase_front(
    phrase: Phrase, how: tuple, first_sense_rule: str, chance_known: Callable[[str], float]
) -> Front:
    """`how`: the fields of `Front` from `why` to `drawn_from`."""
    others = [{"word": w, "chance_known": chance_known(w)} for w in phrase.other_words]
    marked = [phrase.start, phrase.end]
    sense = phrase.sense.key()
    return Front(PHRASE, phrase.text, marked, sense, *how, others, first_sense_rule)


def _without_the_latest(texts: list[str], shown_last: Sequence[str]) -> list[str]:
    """`texts` without as many of the latest shown as leaves at least one."""
    for count in range(len(shown_last), 0, -1):
        left = [text for text in texts if text not in shown_last[:count]]
        if left:
            return left
    return texts
