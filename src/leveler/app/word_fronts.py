"""The fronts and backs of tests and cards, from the dictionary (`study/fronts.py` draws them).

A word *has homonyms* when the dictionary has another distinct word (`text/lexicon/words.py`) of the
same spelling. Several senses, or one word in several word classes, are not homonyms; particles,
endings and affixes are not counted, because no front asks about them.

The phrases of a word are those the dictionary lists under any of its entries, 2 or 3 eojeol long,
of a sense with a meaning to show, in which the word is found. A phrase listed under more than one
meaning, of the word itself or of another word of the spelling, is left out: it does not say which
is meant, and a back with one of them would call the others wrong. The phrases are analysed when the
word is first needed and kept, about 0.3 ms a phrase and at most some 240 phrases for a word.

Which words can be asked at all: those with a meaning, except that a word that is not the most basic
of its spelling (`WordIndex.default`) needs a phrase that qualifies, since the bare spelling asks
about the other word. Cards that exist are always shown.

A front is kept for a study day only while the dictionary still has it for the word: after a change
of the tables, or of the word a card is about, it is drawn anew.

The back: the meaning of the sense the front uses and, for a phrase of another sense, the word's
first-listed sense (of those with a meaning) beside it, which the page shows weaker. The meaning of
a sense is its English equivalent, followed by its definition when the equivalent is only a
romanisation. For a phrase that was translated (`app/phrase_english.py`) the back has its English
too."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from functools import lru_cache

import numpy as np

from leveler.app.dictionary import DictionarySense
from leveler.app.phrase_english import PhraseEnglish
from leveler.app.reader import Reader, revision
from leveler.study.fronts import (
    BARE,
    FEWEST_EOJEOL,
    FIRST_SENSE_NOT_FIRST_SHOWING,
    MOST_EOJEOL,
    PHRASE,
    Phrase,
    Sense,
    draw_front,
    first_card_front,
    front_of_study_day,
    kept_front,
    last_fronts,
    qualifies,
)
from leveler.study.next_item import FRONT_STREAM, generator
from leveler.study.settings import StudySettings
from leveler.study.state import ACTION_TEACH, Block, StudyState
from leveler.study.word_numbers import WordNumbers
from leveler.text.lexicon.glosses import is_only_romanisation, parts
from leveler.text.lexicon.krdict import KRDICT_FILE, STANDARD_HEADWORDS_FILE, WORD_CLASSES
from leveler.text.lexicon.words import WordIndex, is_spelled
from leveler.text.phrase_target import find_target


class WordFronts:
    def __init__(self, reader: Reader) -> None:
        self.reader = reader
        self.phrase_english = PhraseEnglish(reader.settings.private_repo)
        self._phrases = lru_cache(maxsize=8192)(self._read_phrases)
        self._tables = lru_cache(maxsize=2)(self._digest_of_tables)
        self._without_numbers = lru_cache(maxsize=2)(self._asked_without_numbers)

    @property
    def index(self) -> WordIndex:
        return self.reader.lexicon(self._lexicon_revision()).words

    def _lexicon_revision(self) -> int | None:
        return revision(self.reader.settings.lexicon)

    def spelling(self, word: str) -> str:
        return self.index.headword(word)

    def meaning(self, word: str) -> str:
        """A few dictionary meanings of a word that can be asked."""
        return self.index.word(word).gloss()

    def part_of_speech(self, word: str) -> str:
        """The coarse word class of the word's most basic entry."""
        return WORD_CLASSES[self.index.word(word).most_basic_entry.word_class]

    def has_homonyms(self, word: str) -> bool:
        return not is_spelled(word) and self.index.is_shared(self.spelling(word))

    def tables(self) -> str:
        """The digest of the tables a front is drawn from, for the log and the replay."""
        return self._tables(self._lexicon_revision())

    def _digest_of_tables(self, _lexicon: int | None) -> str:
        settings, dictionary = self.reader.settings, self.reader.dictionary
        digest = hashlib.sha256()
        for path in (
            settings.lexicon,
            settings.data_dir / KRDICT_FILE,
            settings.data_dir / STANDARD_HEADWORDS_FILE,
            dictionary.glosses_path,
            dictionary.phrases_path,
        ):
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        return digest.hexdigest()[:16]

    # ---- senses and phrases ---------------------------------------------------------------------

    def first_sense(self, word: str) -> Sense | None:
        """The word's first-listed sense, of those that have a meaning."""
        return next(iter(self.senses(word)), None)

    def senses(self, word: str) -> list[Sense]:
        """The word's senses that have a meaning, in the dictionary's order; none for a word it
        does not have."""
        return [sense for sense, _ in self._senses_with_phrases(word)]

    def _senses_with_phrases(self, word: str) -> list[tuple[Sense, tuple[str, ...]]]:
        if is_spelled(word):
            return []
        spelling = self.spelling(word)
        listed = self.reader.dictionary.entries(spelling)
        return [
            (
                Sense(entry.entry_id, sense.number, _meaning(spelling, sense)),
                tuple(sense.phrases),
            )
            for entry in self.index.word(word).entries
            for sense in listed[entry.entry_id].in_order()
            if parts(sense.equivalent)  # not "(no equivalent expression)"
        ]

    def phrases(self, word: str) -> tuple[Phrase, ...]:
        """Every phrase that can stand on a front of the word, whatever the reader knows."""
        return self._phrases(word, self._lexicon_revision())

    def _read_phrases(self, word: str, lexicon_revision: int | None) -> tuple[Phrase, ...]:
        if is_spelled(word):
            return ()
        spelling, own = self.spelling(word), {e.entry_id for e in self.index.word(word).entries}
        # what each phrase is listed under: (whether it is an entry of this word, the meaning)
        listed_under: dict[str, set[tuple[bool, str]]] = defaultdict(set)
        for id_, entry in self.reader.dictionary.entries(spelling).items():
            for sense in entry.in_order():
                for text in sense.phrases:
                    listed_under[text].add((id_ in own, _meaning(spelling, sense)))
        resolver = self.reader.resolver(lexicon_revision)
        found: dict[str, Phrase] = {}  # under two senses of the same meaning: the first
        for sense, phrases in self._senses_with_phrases(word):
            for text in phrases:
                if (
                    not FEWEST_EOJEOL <= len(text.split()) <= MOST_EOJEOL
                    or len(listed_under[text]) > 1
                    or text in found
                ):
                    continue
                target = find_target(resolver, text, spelling)
                if target is not None:
                    found[text] = Phrase(
                        target.text, target.start, target.end, target.other_words, sense
                    )
        return tuple(found.values())

    def qualifying(self, word: str, numbers: WordNumbers, settings: StudySettings) -> list[Phrase]:
        """The phrases of the word whose other words the reader probably knows now."""
        chance_known = _chance_known(numbers)
        least = settings.phrase_words_known
        return [p for p in self.phrases(word) if qualifies(p, chance_known, least)]

    # ---- fronts and backs -----------------------------------------------------------------------

    def front(
        self,
        word: str,
        action: str,
        state: StudyState,
        block: Block,
        numbers: WordNumbers,
        settings: StudySettings,
    ) -> dict:
        """The front of the item that follows the block's last one, as the log holds it: the one
        the word has in this study day, or a new draw. `action`: what the item does with the word. A
        card that starts goes by a rule of its own (`first_card_front`)."""
        first_showing = action == ACTION_TEACH
        earlier = front_of_study_day(state, block, word)
        if earlier is not None and not self._has_front(word, earlier):
            earlier = None
        if earlier is not None and not first_showing:
            return kept_front(earlier, FIRST_SENSE_NOT_FIRST_SHOWING)
        first_sense, phrases = self.first_sense(word), self.phrases(word)
        shown_last = last_fronts(state, word, settings.fronts_not_repeated)
        how = (_chance_known(numbers), settings, generator(block, FRONT_STREAM))
        if earlier is not None:
            return first_card_front(earlier, first_sense, phrases, shown_last, *how)
        return draw_front(
            self.spelling(word),
            first_sense,
            phrases,
            self.has_homonyms(word),
            shown_last,
            first_showing,
            *how,
        ).to_dict()

    def _has_front(self, word: str, front: dict) -> bool:
        """Whether a logged front is one that the word can have by the dictionary of now."""
        if front["kind"] == BARE:
            first = self.first_sense(word)
            own = (self.spelling(word), first.key() if first else None)
            return (front["text"], front["sense"]) == own
        return any(
            (front["text"], front["sense"]) == (phrase.text, phrase.sense.key())
            for phrase in self.phrases(word)
        )

    def back(self, word: str, front: dict, gloss: str) -> dict:
        """What the back shows for a front, as the log holds it: `meaning` of the front's sense and
        `first_sense`, the first-listed one with its meaning, when that says something else;
        `phrase_english`, the English of a phrase, None for a bare word and a phrase without.
        `gloss`: the card's own meaning, for a word the dictionary does not have."""
        senses = self.senses(word)
        if not senses:
            return {
                "meaning": gloss,
                "sense": None,
                "first_sense": None,
                "phrase_english": None,
            }
        (used,) = [sense for sense in senses if sense.key() == front["sense"]]
        first = self.first_sense(word)
        return {
            "meaning": used.meaning,
            "sense": used.key(),
            "first_sense": None
            if first.meaning == used.meaning
            else {**first.key(), "meaning": first.meaning},
            "phrase_english": self.phrase_english.of(word, used, front["text"])
            if front["kind"] == PHRASE
            else None,
        }

    # ---- which words can be asked ---------------------------------------------------------------

    def can_be_asked(self, numbers: WordNumbers, settings: StudySettings) -> np.ndarray:
        """(words,): which words of the numbers can be tested and taught: they have a meaning to
        show and a front that asks about them."""
        bare, only_in_a_phrase = self._without_numbers(numbers.words, self._lexicon_revision())
        asked = bare.copy()
        for row in only_in_a_phrase:
            asked[row] = bool(self.qualifying(numbers.words[row], numbers, settings))
        return asked

    def _asked_without_numbers(
        self, words: tuple[str, ...], _lexicon: int | None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """(words,): the words their bare spelling asks about; and the rows of those that it does
        not ask about."""
        index = self.index
        bare, only_in_a_phrase = np.zeros(len(words), dtype=bool), []
        for row, word in enumerate(words):
            if is_spelled(word) or not index.word(word).equivalents:
                continue
            bare[row] = index.default(index.headword(word), "") == word
            if not bare[row]:
                only_in_a_phrase.append(row)
        return bare, tuple(only_in_a_phrase)


def _meaning(spelling: str, sense: DictionarySense) -> str:
    """What a back shows of a sense: its equivalent, with its definition after it when the
    equivalent is only the word in Latin letters (a loanword keeps its English that way)."""
    if sense.definition and is_only_romanisation(sense.equivalent, spelling):
        return f"{sense.equivalent} — {sense.definition}"
    return sense.equivalent


def _chance_known(numbers: WordNumbers):
    """The chance known of a word by the numbers; 0 for one they do not have."""
    rows, chances = numbers.rows, numbers.chance_known

    def chance_known(word: str) -> float:
        row = rows.get(word)
        return 0.0 if row is None else float(chances[row])

    return chance_known
