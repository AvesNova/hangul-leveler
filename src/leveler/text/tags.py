"""Kiwi (Sejong-style) tags -> unit category, coarse part of speech, token kind.

Every rule about *what a tag means* lives here, so the analyser only has to
decide how morphemes group into units.

Categories
----------
content  counted for coverage: nouns, pronouns, numerals, verbs, adjectives,
         adverbs, roots, determiners, interjections, proper nouns that are
         not on the text's names list (see `analyser.py`), bound nouns that
         are not grammatical (units such as 킬로그램, 발짝, 움큼), and words in
         foreign script (SL) or hanja (SH), which are never looked up and so
         always count as unknown
grammar  particles, endings, affixes, auxiliary verbs, copula, and the closed
         list of grammatical bound nouns and common counters below; assumed
         known but kept in the output
proper   a proper noun on the names list passed to the analyser (the names and
         invented terms of the text). Excluded from coverage, reported apart.
other    numbers, punctuation, symbols, emoji, URLs, and runs of bare jamo
         (ㅋㅋ, ㅠㅠ). Excluded from coverage.

Why foreign script and hanja count: they are words the reader has to know,
and excluding them would let a rewrite raise coverage by replacing a hard
Korean word with an English or hanja one.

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

import re

CONTENT = "content"
GRAMMAR = "grammar"
PROPER = "proper"
OTHER = "other"
CATEGORIES = (CONTENT, GRAMMAR, PROPER, OTHER)

# Tappable kinds: what the reader lets the learner tap, logs and reports. Every unit except
# category `other` (punctuation, numbers, symbols) has one. `title` is a grammar unit that
# follows a name; `name` is the category `proper`. The one vocabulary shared by the analysis,
# the page snapshots, the reading evidence and the reader's data.
KIND_CONTENT = "content"
KIND_GRAMMAR = "grammar"
KIND_TITLE = "title"
KIND_NAME = "name"
TAPPABLE_KINDS = (KIND_CONTENT, KIND_GRAMMAR, KIND_TITLE, KIND_NAME)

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
    "NNB": NOUN,  # bound nouns: only those in GRAMMATICAL_BOUND_NOUNS are grammar
    "VX": PRED,  # auxiliary verbs: 주다 in 끓여 주다, 버리다, 싶다
    "VCP": PRED,  # 이다
    "VCN": PRED,  # 아니다
}

# Bound nouns (NNB) assumed known: the ones that build grammar patterns
# (-ㄹ 수 있다, -는 것, -ㄴ 적이 있다, -는 김에 ...), address terms, and the
# counters every beginner meets. Any other NNB (킬로그램, 발짝, 움큼, 무렵...) is
# content and looked up in the lexicon like a noun.
GRAMMATICAL_BOUND_NOUNS = frozenset(
    # grammatical
    "것 거 게 수 줄 데 때문 뿐 듯 만큼 대로 채 척 체 리 바 지 따름 나름 적 김 터 셈 편 쪽 등 "
    "중 만 동안 간 뻔 겸 양 탓 판 "
    # address terms
    "씨 "
    # common counters and units of time
    "개 명 번 살 원 시 분 초 년 월 일 주 달 개월 마리 권 잔 병 대 층 가지 장 벌 켤레 그릇 "
    "점 군데".split()
)

# Titles and address nouns that are read as part of a person's name when they come right after
# a name or placeholder (A양, 철수 씨, 김 선생님): honorific bound nouns and suffixes (양 군 씨
# 님), "teacher" (선생, 선생님), and the kin terms used to address someone (형 언니 오빠 누나)
# plus 양반 ("good sir"). Chosen from KRDict's bound-noun and address senses; kept small and
# closed on purpose. Anywhere else these are ordinary words (형 "older brother" is content).
TITLES = frozenset("양 군 씨 님 선생 선생님 형 언니 오빠 누나 양반".split())

_JAMO_ONLY = re.compile(r"^[ᄀ-ᇿ㄰-㆏ꥠ-꥿ힰ-퟿]+$")
_PUNCTUATION = {"SF", "SP", "SS", "SSO", "SSC", "SE", "SO"}
_FOREIGN = {"SL": "foreign", "SH": "hanja", "UN": "foreign"}


def base_tag(tag: str) -> str:
    """Drop Kiwi's regular/irregular marker: `VV-I` -> `VV`, `XSA-I` -> `XSA`."""
    return tag.split("-", 1)[0]


def is_jamo_only(form: str) -> bool:
    """ㅋㅋ, ㅠㅠ, ㄱㄴ: bare letters, not syllables."""
    return bool(_JAMO_ONLY.match(form))


def category(tag: str, form: str = "") -> str:
    """Category of a morpheme. NNP comes back as `proper`; the analyser turns
    it into `content` unless the name is on the text's names list."""
    t = base_tag(tag)
    if form and t[0] not in "EJXV" and is_jamo_only(form):
        return OTHER  # not endings: Kiwi writes the ᆫ/ᆯ of 간, 갈 as a bare jamo
    if t in _CONTENT_TAGS or t in _FOREIGN:
        return CONTENT
    if t == "NNP":
        return PROPER
    if t == "NNB":
        return GRAMMAR if form in GRAMMATICAL_BOUND_NOUNS else CONTENT
    if t in _GRAMMAR_POS or t[0] in "JE" or t.startswith(("XS", "XP")):
        return GRAMMAR
    return OTHER  # S* (symbols, SN numbers), W_*, Z_*, USER*


def tappable_kind(unit_category: str, is_title: bool = False) -> str | None:
    """The tappable kind of a unit, or None for units the reader does not offer (category
    `other`)."""
    if unit_category == OTHER:
        return None
    if unit_category == PROPER:
        return KIND_NAME
    if unit_category == GRAMMAR:
        return KIND_TITLE if is_title else KIND_GRAMMAR
    return KIND_CONTENT


def kind(tag: str, form: str = "") -> str | None:
    """Finer label for the tokens the validity record counts separately:
    foreign, hanja (counted as unknown content), jamo, number, punctuation,
    symbol (excluded). None for everything else."""
    t = base_tag(tag)
    if t in _FOREIGN:
        return _FOREIGN[t]
    if category(tag, form) != OTHER:
        return None
    if is_jamo_only(form):
        return "jamo"
    if t == "SN":
        return "number"
    if t in _PUNCTUATION:
        return "punctuation"
    return "symbol"  # SW, W_EMOJI, W_URL, W_HASHTAG, Z_*, ...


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
