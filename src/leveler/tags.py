"""Kiwi (Sejong-style) tags -> unit category and coarse part of speech.

Every rule about *what a tag means* lives here, so the analyser only has to
decide how morphemes group into units.

Categories
----------
content  counted for coverage (nouns, verbs, adjectives, adverbs, roots,
         pronouns, numerals, determiners, interjections)
grammar  particles, endings, affixes, auxiliary verbs, copula, bound nouns;
         assumed known in v0 but kept in the output
proper   proper nouns (NNP); excluded from coverage, reported separately
other    numbers, foreign script, hanja, symbols, punctuation, web tokens

Coarse POS (shared with the lexicon)
------------------------------------
NOUN    NNG NNB NR NP XR       (TOPIK 명 의 대 수)
PRED    VV VA VX VCP VCN       (TOPIK 동 형 보)  verbs and adjectives merged
ADV     MAG MAJ                (TOPIK 부)
DET     MM                     (TOPIK 관)
INTJ    IC                     (TOPIK 감)
PROPER  NNP                    (TOPIK 고)
"""

from __future__ import annotations

CONTENT = "content"
GRAMMAR = "grammar"
PROPER = "proper"
OTHER = "other"
CATEGORIES = (CONTENT, GRAMMAR, PROPER, OTHER)

# Coarse POS values. "" means "unknown" (a source that gives no POS).
NOUN, PRED, ADV, DET, INTJ, PROPN = "NOUN", "PRED", "ADV", "DET", "INTJ", "PROPER"

_CONTENT_TAGS = {
    "NNG": NOUN,
    "NR": NOUN,  # numerals written as words: 하나, 스물
    "NP": NOUN,  # pronouns: 나, 그, 그녀
    "XR": NOUN,  # roots (깨끗); normally absorbed with their 하다 suffix
    "VV": PRED,
    "VA": PRED,
    "MAG": ADV,
    "MAJ": ADV,
    "MM": DET,
    "IC": INTJ,
}

_GRAMMAR_POS = {
    "NNB": NOUN,  # bound nouns: 것, 수, 줄, 데
    "VX": PRED,  # auxiliary verbs: 주다 in 끓여 주다, 버리다, 싶다
    "VCP": PRED,  # 이다
    "VCN": PRED,  # 아니다
}


def base_tag(tag: str) -> str:
    """Drop Kiwi's regular/irregular marker: `VV-I` -> `VV`, `XSA-I` -> `XSA`."""
    return tag.split("-", 1)[0]


def category(tag: str) -> str:
    t = base_tag(tag)
    if t in _CONTENT_TAGS:
        return CONTENT
    if t == "NNP":
        return PROPER
    if t in _GRAMMAR_POS or t[0] in "JE" or t.startswith(("XS", "XP")):
        return GRAMMAR
    return OTHER  # S* (symbols, SL foreign, SH hanja, SN numbers), W_*, Z_*, UN, USER*


def coarse_pos(tag: str) -> str | None:
    """Coarse POS used for lexicon lookup, or None for tags never looked up."""
    t = base_tag(tag)
    if t == "NNP":
        return PROPN
    return _CONTENT_TAGS.get(t) or _GRAMMAR_POS.get(t)


def is_predicate(tag: str) -> bool:
    """Stems that take 다 to make the dictionary form."""
    return base_tag(tag) in ("VV", "VA", "VX", "VCP", "VCN")


# TOPIK list 품사 -> coarse POS. 불 marks contractions (그래서, 걔, 어때); its
# POS is unknown, so it is treated like a POS-less source entry.
TOPIK_POS = {
    "명": NOUN,
    "의": NOUN,
    "대": NOUN,
    "수": NOUN,
    "동": PRED,
    "형": PRED,
    "보": PRED,
    "부": ADV,
    "관": DET,
    "감": INTJ,
    "고": PROPN,
    "불": None,
}
