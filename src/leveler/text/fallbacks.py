"""Ways to resolve a content word the lexicon does not list, without any LLM.

Each is deterministic and conservative; `resolver.py` applies them in this order:

derived    an adverb made from an adjective or verb: 어떻게 -> 어떻다, 조용히 -> 조용하다,
           깨끗이 -> 깨끗하다, 가까이 -> 가깝다. The base word's entry is used.
compound   a noun missing from the lexicon whose two parts are lexicon nouns (전학생 = 전 + 학생,
           책상위 = 책상 + 위). The reading probability is the product of the parts'
           probabilities (`scorer.COMPOUND_DISCOUNT` is the hook for a fitted discount).
corrected  a Hangul word one jamo away from exactly one frequent lexicon word of the same POS
           (엘레베이터 -> 엘리베이터), for nouns of at least three syllables and verbs and adverbs
           of at least four.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

from leveler.text import tags
from leveler.text.lexicon.table import Entry, Lexicon

MAX_PART_RANK = 20000  # compound parts must be words the learner could plausibly know
MAX_COMPOUND_PARTS = 2
# One-syllable parts are the usual false positives (데릭 = 데 + 릭, 스, 즈, 브 are rows of the
# frequency lists), so they must be common nouns; a POS-less one needs a longer partner.
SHORT_PART_MAX_RANK = 3000
SHORT_BARE_PART_MAX_RANK = 6000
CORRECTION_MAX_RANK = 30000  # only frequent words are typo targets
CORRECTION_MIN_SYLLABLES = 3
# Short verbs and adverbs have too many near neighbours (오시다 -> 모시다, 그러자 -> 그러나).
CORRECTION_MIN_SYLLABLES_NOT_NOUN = 4

_HANGUL = re.compile(r"^[가-힣]+$")
_VERBAL_ADVERB_ENDINGS = ("히", "이")
_TRUSTED_MATCHES = {"exact", "no-pos", "krdict-pos"}


def _entry(lexicon: Lexicon, lemma: str, pos: str) -> Entry | None:
    entry, how = lexicon.lookup(lemma, pos)
    return entry if how in _TRUSTED_MATCHES else None


def _with_final_consonant(syllable: str, final_index: int) -> str:
    """The syllable with the given final consonant (ㅂ = 17), if it has none."""
    code = ord(syllable) - 0xAC00
    return chr(0xAC00 + code + final_index) if code % 28 == 0 else syllable


@dataclass(frozen=True)
class Derived:
    lemma: str
    pos: str
    entry: Entry


def derive_adverb(lexicon: Lexicon, lemma: str, pos: str) -> Derived | None:
    """The adjective or verb an adverb in -게, -히 or -이 comes from, if the lexicon has it."""
    if pos != tags.ADV or not _HANGUL.match(lemma) or len(lemma) < 2:
        return None
    stem, ending = lemma[:-1], lemma[-1]
    if ending == "게":
        bases = [stem + "다"]
    elif ending in _VERBAL_ADVERB_ENDINGS:
        # 조용히 -> 조용하다; 많이 -> 많다; 가까이 -> 가깝다 (ㅂ-irregular)
        bases = [stem + "하다", stem + "다", stem[:-1] + _with_final_consonant(stem[-1], 17) + "다"]
    else:
        return None
    for base in bases:
        entry = _entry(lexicon, base, tags.PRED)
        if entry is not None:
            return Derived(base, tags.PRED, entry)
    return None


def _noun_entry(lexicon: Lexicon, part: str, partner_length: int) -> Entry | None:
    noun = lexicon.entries.get((part, tags.NOUN))
    bare = lexicon.entries.get((part, ""))
    if len(part) >= 2:
        entry, limit = noun or bare, MAX_PART_RANK
    elif noun is not None:
        entry, limit = noun, SHORT_PART_MAX_RANK
    elif bare is not None and partner_length >= 2:
        entry, limit = bare, SHORT_BARE_PART_MAX_RANK
    else:
        return None
    return entry if entry is not None and entry.rank is not None and entry.rank <= limit else None


def _segmentations(word: str, parts_left: int):
    """Every split of `word` into at most `parts_left` non-empty pieces."""
    yield (word,)
    if parts_left > 1:
        for cut in range(1, len(word)):
            for rest in _segmentations(word[cut:], parts_left - 1):
                yield (word[:cut], *rest)


def split_compound(lexicon: Lexicon, lemma: str) -> tuple[Entry, ...] | None:
    """The lexicon nouns a missing noun is made of (two parts), or None.

    Several splits: fewest parts, then the longest shortest part, then the most frequent."""
    if not _HANGUL.match(lemma) or len(lemma) < 2:
        return None
    best: tuple[tuple[int, int, int], tuple[Entry, ...]] | None = None
    for split in _segmentations(lemma, MAX_COMPOUND_PARTS):
        if len(split) < 2:
            continue
        entries = [_noun_entry(lexicon, part, max(map(len, split))) for part in split]
        if any(entry is None for entry in entries):
            continue
        key = (len(split), -min(len(part) for part in split), sum(e.rank for e in entries))
        if best is None or key < best[0]:
            best = (key, tuple(entries))
    return best[1] if best else None


def jamo(word: str) -> str:
    """Hangul syllables split into their letters (leading, vowel, final consonant)."""
    return unicodedata.normalize("NFD", word)


def _within_one_edit(a: str, b: str) -> bool:
    """Exactly one insertion, deletion or substitution apart."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1 :] == short for i in range(len(long)))


class CorrectionIndex:
    """Frequent lexicon words indexed by every single-letter deletion of their jamo, so a
    query finds all words within one edit without comparing against the whole lexicon."""

    def __init__(self, lexicon: Lexicon) -> None:
        self._by_key: dict[str, set[str]] = defaultdict(set)
        self._entries: dict[tuple[str, str], Entry] = {}
        for entry in lexicon.entries.values():
            if (
                entry.rank is None
                or entry.rank > CORRECTION_MAX_RANK
                or entry.pos not in (tags.NOUN, tags.PRED, tags.ADV)
                or len(entry.lemma) < CORRECTION_MIN_SYLLABLES
                or not _HANGUL.match(entry.lemma)
            ):
                continue
            self._entries[(entry.lemma, entry.pos)] = entry
            letters = jamo(entry.lemma)
            for key in self._keys(letters):
                self._by_key[key].add(entry.lemma)

    @staticmethod
    def _keys(letters: str):
        yield letters
        for i in range(len(letters)):
            yield letters[:i] + letters[i + 1 :]

    def correct(self, lemma: str, pos: str) -> Entry | None:
        """The one frequent word of this POS one jamo from `lemma`, or None (also on a tie)."""
        minimum = (
            CORRECTION_MIN_SYLLABLES if pos == tags.NOUN else CORRECTION_MIN_SYLLABLES_NOT_NOUN
        )
        if len(lemma) < minimum or not _HANGUL.match(lemma):
            return None
        letters = jamo(lemma)
        found = {
            word
            for key in self._keys(letters)
            for word in self._by_key.get(key, ())
            if _within_one_edit(letters, jamo(word)) and (word, pos) in self._entries
        }
        return self._entries[(found.pop(), pos)] if len(found) == 1 else None
