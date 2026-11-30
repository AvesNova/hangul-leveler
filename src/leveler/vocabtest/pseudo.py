"""Pseudowords: real words with one jamo or one syllable changed.

A candidate is made from a real test word by changing one syllable of its
stem (so length and shape match); a 하다/다 ending is kept so a verb still
looks like a verb. The new syllable must be common *in that position*
(word-initial or not) across real words, so the result looks like Korean
rather than like noise.

It is rejected if
  - it (or its stem, for X하다) is in any word list we have, or
  - Kiwi can read it without an unknown (OOV) morpheme in any of its 3 best
    analyses: then it is a dictionary word (핵교, a dialect form of 학교)
    or a combination of real morphemes (뺄리 = 빼 + ㄹ + 리).
Some accidental real words will still get through (rare words that are in
neither the lists nor Kiwi's dictionary); responses to pseudowords are
stored separately so they can be re-scored if a native speaker flags any.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable

from .. import tags

_BASE, _NL, _NV, _NT = 0xAC00, 19, 21, 28

# Bases: stems of two or more syllables (one-syllable non-words are too often
# real: rare Sino-Korean morphemes, dialect, sound words), and not among the
# most frequent words (a changed 그렇다 or 하다 reads as a typo, not a word).
MIN_STEM = 2
MIN_BASE_RANK = 300


def decompose(syllable: str) -> tuple[int, int, int] | None:
    """Hangul syllable -> (initial, vowel, final) indices; None for anything else."""
    code = ord(syllable) - _BASE
    if not 0 <= code < 11172:
        return None
    return code // (_NV * _NT), (code // _NT) % _NV, code % _NT


def compose(lead: int, vowel: int, tail: int) -> str:
    return chr(_BASE + (lead * _NV + vowel) * _NT + tail)


def split_ending(word: str, pos: str) -> tuple[str, str]:
    """`공부하다` -> (`공부`, `하다`); `먹다` -> (`먹`, `다`); nouns unchanged."""
    if pos == tags.PRED:
        for end in ("하다", "다"):
            if word.endswith(end) and len(word) > len(end):
                return word[: -len(end)], end
    return word, ""


Syllables = dict[bool, list[str]]  # word-initial? -> allowed syllables, sorted


def common_syllables(words: Iterable[str], min_count: int = 10) -> Syllables:
    """Syllables seen in at least `min_count` words, word-initially or elsewhere."""
    counts: Counter = Counter()
    for w in words:
        counts.update({(i == 0, c) for i, c in enumerate(w) if decompose(c)})
    return {
        first: sorted(c for (f, c), n in counts.items() if f == first and n >= min_count)
        for first in (True, False)
    }


def mutate(word: str, pos: str, common: Syllables, rng: random.Random) -> str | None:
    """Change one jamo (70%) or one whole syllable (30%) of the stem."""
    stem, end = split_ending(word, pos)
    i = rng.randrange(len(stem))
    parts = decompose(stem[i])
    allowed = common[i == 0]
    if parts is None or not allowed:
        return None
    if rng.random() < 0.7:
        slot = rng.choices((0, 1, 2), weights=(4, 4, 2))[0]
        new = list(parts)
        new[slot] = rng.choice([v for v in range((_NL, _NV, _NT)[slot]) if v != parts[slot]])
        syl = compose(*new)
    else:
        syl = rng.choice(allowed)
    if syl == stem[i] or syl not in allowed:
        return None
    return stem[:i] + syl + stem[i + 1 :] + end


def kiwi_knows(kiwi, word: str) -> bool:
    """True if one of Kiwi's 3 best analyses uses only known morphemes."""
    return any(not any(t.oov for t in tokens) for tokens, _ in kiwi.analyze(word, top_n=3))


def is_pseudoword(word: str, pos: str, known_words: set[str], kiwi) -> bool:
    stem, end = split_ending(word, pos)
    if word in known_words or (end == "하다" and stem in known_words):
        return False
    return not kiwi_knows(kiwi, word)


def usable_base(word: str, pos: str, rank: int) -> bool:
    return rank >= MIN_BASE_RANK and len(split_ending(word, pos)[0]) >= MIN_STEM


def generate(
    bases: list[tuple[str, str, int]],
    known_words: set[str],
    kiwi,
    n: int,
    common: Syllables,
    seed: int = 0,
) -> list[dict]:
    """Up to `n` pseudowords from (word, pos, rank) bases."""
    rng = random.Random(seed)
    usable = [b for b in bases if usable_base(*b)]
    out: dict[str, dict] = {}
    for _ in range(n * 30):
        if len(out) >= n or not usable:
            break
        word, pos, rank = rng.choice(usable)
        cand = mutate(word, pos, common, rng)
        if cand and cand not in out and is_pseudoword(cand, pos, known_words, kiwi):
            out[cand] = {"word": cand, "pos": pos, "base": word, "base_rank": rank}
    return list(out.values())
