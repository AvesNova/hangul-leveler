"""What stands on the front of a test or a card: the bare word, or a dictionary phrase that uses it.

A phrase qualifies when the reader probably knows each of its other words. The draw, for a word that
has no front in this block yet:

    no homonyms, a phrase qualifies     a phrase with chance `phrase_front_share`, else bare
    no homonyms, none qualifies         bare
    homonyms, a phrase qualifies        a phrase: the bare spelling does not say which word is asked
    homonyms, none qualifies            bare all the same, and the log says so

The phrase is drawn evenly among those that qualify, without the last few different phrases shown
for the word while others are left. A word keeps its front for the rest of the block. The draw has a
stream of random numbers of its own (`next_item.generator`), so it changes no other choice of the
block and can be made again from the log.

A card starts with the word's first-listed sense, the one its back always shows: when a phrase of
that sense qualifies, the phrase of a card's first showing is drawn from those alone. This goes
before the front the word had earlier in the block, as a test: the kind of front stays, and so does
a phrase of the first sense, but a phrase of another sense is replaced. So a front changes at most
once in a block, from the test to the card. Tests and later showings draw over all senses, for a
wider range of evidence.

A front as the log holds it (`Front.to_dict`):

    kind            "bare" or "phrase"
    text, marked    what is shown, and the characters [from, to) of the word in a phrase
    sense           {"entry", "number"} of the dictionary: the one the phrase illustrates, for a
                    bare word the first listed; null for a word the dictionary does not have
    why             which of the four cases above it was
    chance          that this very front was drawn, when it was drawn; for one that replaced the
                    front of a test, given that it is a phrase
    homonyms        whether the word shares its spelling with another word
    qualifying, drawn_from    how many phrases qualified, and how many were left to draw from
    other_words     of a phrase: each other word with its chance known at the draw
    first_in_block  false when the word had a front before in this block, kept or replaced
    changed_in_block    true when it differs from the front the word had last in this block
    first_sense_rule    whether the card starts with a phrase of the first-listed sense by the rule
                    above: "applied", also when such a phrase was kept; or the first reason of these
                    why not: "not_first_showing"; "bare": the front is the bare word;
                    "no_phrase_of_first_sense": none of that sense qualifies
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from leveler.study.settings import StudySettings
from leveler.study.state import Block, StudyState

BARE, PHRASE = "bare", "phrase"

WHY_COIN = "coin"  # both kinds could come
WHY_NO_PHRASE = "no_phrase"
WHY_HOMONYMS = "homonyms"
WHY_HOMONYMS_WITHOUT_PHRASE = "homonyms_without_phrase"

FIRST_SENSE_APPLIED = "applied"
FIRST_SENSE_NOT_FIRST_SHOWING = "not_first_showing"
FIRST_SENSE_BARE = "bare"
FIRST_SENSE_WITHOUT_PHRASE = "no_phrase_of_first_sense"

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
    homonyms: bool
    qualifying: int
    drawn_from: int
    other_words: list[dict]
    first_sense_rule: str
    first_in_block: bool = True
    changed_in_block: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def qualifies(phrase: Phrase, chance_known: Callable[[str], float], least: float) -> bool:
    """Whether the reader probably knows every other word of the phrase."""
    return all(chance_known(word) >= least for word in phrase.other_words)


def front_in_block(block: Block, word: str) -> dict | None:
    """The front the word had last in this block, as logged; None when it was not shown yet."""
    fronts = (item.shown["front"] for item in reversed(block.items) if item.word == word)
    return next(fronts, None)


def kept_front(front: dict, first_sense_rule: str) -> dict:
    """A front of earlier in the block, as it is logged when the word is shown with it again."""
    return {
        **front,
        "first_in_block": False,
        "changed_in_block": False,
        "first_sense_rule": first_sense_rule,
    }


def last_phrases(state: StudyState, word: str, most: int) -> list[str]:
    """The last different phrases shown for the word, up to `most`, the latest first."""
    shown: dict[str, None] = {}
    for item in reversed(state.items.values()):
        if len(shown) >= most:
            break
        front = item.shown["front"] if item.word == word else None
        if front is not None and front["kind"] == PHRASE:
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
    """The front of a word that has none in its block yet (module docstring). `phrases`: all that
    the word can have; `shown_last`: those shown for it lately, the latest first; `first_showing`:
    the word's card starts with this item."""
    fit = [p for p in phrases if qualifies(p, chance_known, settings.phrase_words_known)]
    share = 1.0 if homonyms else settings.phrase_front_share
    if not fit:
        why, share = WHY_HOMONYMS_WITHOUT_PHRASE if homonyms else WHY_NO_PHRASE, 0.0
    else:
        why = WHY_HOMONYMS if homonyms else WHY_COIN
    of_first_sense = [p for p in fit if first_showing and p.sense == first_sense]
    left = _without_the_latest(of_first_sense or fit, shown_last)
    if not draws.random() < share:
        sense = first_sense.key() if first_sense else None
        rule = FIRST_SENSE_BARE if first_showing else FIRST_SENSE_NOT_FIRST_SHOWING
        return Front(
            BARE, spelling, None, sense, why, 1.0 - share, homonyms, len(fit), len(left), [], rule
        )
    if not first_showing:
        rule = FIRST_SENSE_NOT_FIRST_SHOWING
    else:
        rule = FIRST_SENSE_APPLIED if of_first_sense else FIRST_SENSE_WITHOUT_PHRASE
    return _drawn_phrase(left, share, why, homonyms, len(fit), rule, chance_known, draws)


def first_card_front(
    earlier: dict,
    first_sense: Sense | None,
    phrases: Sequence[Phrase],
    shown_last: Sequence[str],
    chance_known: Callable[[str], float],
    settings: StudySettings,
    draws: np.random.Generator,
) -> dict:
    """The front, as logged, of a card that starts in a block where the word had the front `earlier`
    as a test. No coin is tossed again: a bare word stays bare, and a phrase of another sense than
    the first gives way to a phrase of the first, when one qualifies."""
    if earlier["kind"] == BARE:
        return kept_front(earlier, FIRST_SENSE_BARE)
    if earlier["sense"] == first_sense.key():
        return kept_front(earlier, FIRST_SENSE_APPLIED)
    fit = [p for p in phrases if qualifies(p, chance_known, settings.phrase_words_known)]
    of_first_sense = [p for p in fit if p.sense == first_sense]
    if not of_first_sense:
        return kept_front(earlier, FIRST_SENSE_WITHOUT_PHRASE)
    front = _drawn_phrase(
        _without_the_latest(of_first_sense, shown_last),
        1.0,
        earlier["why"],
        earlier["homonyms"],
        len(fit),
        FIRST_SENSE_APPLIED,
        chance_known,
        draws,
    )
    return {**front.to_dict(), "first_in_block": False, "changed_in_block": True}


def _drawn_phrase(
    left: Sequence[Phrase],
    share: float,
    why: str,
    homonyms: bool,
    qualifying: int,
    first_sense_rule: str,
    chance_known: Callable[[str], float],
    draws: np.random.Generator,
) -> Front:
    """One of the phrases `left`, each as likely. `share`: the chance that it came to a phrase."""
    phrase = left[int(draws.integers(len(left)))]
    others = [{"word": w, "chance_known": chance_known(w)} for w in phrase.other_words]
    return Front(
        PHRASE,
        phrase.text,
        [phrase.start, phrase.end],
        phrase.sense.key(),
        why,
        share / len(left),
        homonyms,
        qualifying,
        len(left),
        others,
        first_sense_rule,
    )


def _without_the_latest(phrases: list[Phrase], shown_last: Sequence[str]) -> list[Phrase]:
    """`phrases` without as many of the latest shown as leaves at least one."""
    for count in range(len(shown_last), 0, -1):
        left = [phrase for phrase in phrases if phrase.text not in shown_last[:count]]
        if left:
            return left
    return phrases
