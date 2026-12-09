"""What the ambiguity pass asks about (docs/glossary.md section 3.3): the flags and the items.

Two things in a step's reader view are flagged, each as one item with two choices:
- **A ㄹ pair.** A verb or adjective shown as `X다` whose written form is one where a ㄹ-stem
  drops its ㄹ (사는 can be 사다 or 살다, 파는 can be 파다 or 팔다), when the other reading is
  a KRDict word. The analyser cannot tell the pair apart from the form; the sentence can.
- **A homograph.** A term that is also a dictionary word (the story's name or the ordinary word).

An item is built from the reader view of the terms alone (no earlier decisions), and carries the
sentence with a window of context: `CONTEXT_BEFORE` sentences before and `CONTEXT_AFTER` after,
within the step.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from leveler.books.annotation.steps import Step, sentence_spans, written_words
from leveler.books.glossary.decisions import sentence_key
from leveler.books.glossary.reader import GlossaryRun, ReaderUnit, reader_step
from leveler.books.glossary.terms import KIND_INVENTED, TermList
from leveler.text.lexicon.table import DICTIONARY, Lexicon
from leveler.text.resolver import Resolver

KIND_RIEUL, KIND_HOMOGRAPH = "rieul", "homograph"
CONTEXT_BEFORE, CONTEXT_AFTER = 2, 1  # sentences of context around the target (cheapest of the
# windows that tied on accuracy, docs/glossary.md section 5)
TARGET_OPEN, TARGET_CLOSE = "「", "」"

# Hangul syllables are 0xAC00 + (initial * 21 + medial) * 28 + final; the indices below are the
# jamo's places in the Unicode initial, medial and final tables.
SYLLABLE_BASE, SYLLABLE_COUNT = 0xAC00, 11172
MEDIAL_COUNT, FINAL_COUNT = 21, 28
INITIAL_NIEUN, INITIAL_SIOT, INITIAL_IEUNG = 2, 9, 11
MEDIAL_O = 8
MEDIALS_OF_HONORIFIC_SIOT = (5, 6, 20)  # ㅔ ㅕ ㅣ: 세, 셔/셨, 시/신 (the -시- endings)
FINAL_NONE, FINAL_NIEUN, FINAL_RIEUL, FINAL_BIEUP = 0, 4, 8, 17


def syllable_parts(syllable: str) -> tuple[int, int, int] | None:
    """(initial, medial, final) indices of a Hangul syllable, None for any other character."""
    code = ord(syllable) - SYLLABLE_BASE
    if not 0 <= code < SYLLABLE_COUNT:
        return None
    return (
        code // (MEDIAL_COUNT * FINAL_COUNT),
        (code // FINAL_COUNT) % MEDIAL_COUNT,
        (code % FINAL_COUNT),
    )


def with_final(syllable: str, final: int) -> str:
    """The syllable with another final consonant (사 + ㄹ -> 살)."""
    initial, medial, _ = syllable_parts(syllable)  # type: ignore[misc]
    return chr(SYLLABLE_BASE + (initial * MEDIAL_COUNT + medial) * FINAL_COUNT + final)


def _rieul_drops_before(syllable: str) -> bool:
    """A ㄹ-stem loses its ㄹ before an ending syllable starting with ㄴ (사는, 사니), before the
    honorific -시- (사세요, 사셨다) and before 오. Not before other ㅅ or ㅂ syllables: 사서 and
    사버리다 come from 사다 only (살다 gives 살아서, 살아버리다). The fused finals ㄴ and ㅂ
    (산, 삽니다) are handled by the caller."""
    parts = syllable_parts(syllable) if syllable else None
    if parts is None:
        return False
    initial, medial, _ = parts
    return (
        initial == INITIAL_NIEUN
        or (initial == INITIAL_SIOT and medial in MEDIALS_OF_HONORIFIC_SIOT)
        or (initial == INITIAL_IEUNG and medial == MEDIAL_O)
    )


def rieul_other_reading(sentence: str, unit: ReaderUnit) -> str | None:
    """For a verb or adjective unit `X다` written in a form where ㄹ drops, the lemma of the
    other member of the pair: `Xㄹ다` for a stem without a final, `X다` for a stem ending in ㄹ.
    None when the form is not one where ㄹ drops (the written form decides; the dictionary check
    is the caller's). `unit` offsets are into `sentence`."""
    if unit.kind != "content" or not unit.lemma.endswith("다") or len(unit.lemma) < 2:
        return None
    stem, surface = unit.lemma[:-1], sentence[unit.start : unit.end]
    position = len(stem) - 1  # the stem's last syllable
    if len(surface) <= position or surface[:position] != stem[:position]:
        return None
    last, written = stem[-1], surface[position]
    last_parts = syllable_parts(last)
    if last_parts is None or syllable_parts(written) is None:
        return None
    following = (
        surface[position + 1] if position + 1 < len(surface) else sentence[unit.end : unit.end + 1]
    )
    final = last_parts[2]
    if final == FINAL_NONE:
        plain, other_final = last, FINAL_RIEUL
    elif final == FINAL_RIEUL:
        plain, other_final = with_final(last, FINAL_NONE), FINAL_NONE
    else:
        return None
    # ㄹ dropped before a following syllable (사는), or fused with ㄴ or ㅂ into the syllable (산)
    dropped = (written == plain and _rieul_drops_before(following)) or written in (
        with_final(plain, FINAL_NIEUN),
        with_final(plain, FINAL_BIEUP),
    )
    if not dropped:
        return None
    return stem[:-1] + with_final(last, other_final) + "다"


def rieul_flag(sentence: str, unit: ReaderUnit, lexicon: Lexicon) -> str | None:
    """The other reading when the unit is a ㄹ-pair flag: `rieul_other_reading` and the other
    reading is a KRDict word."""
    other = rieul_other_reading(sentence, unit)
    if other is not None and lexicon.word_evidence(other) == DICTIONARY:
        return other
    return None


@dataclass(frozen=True)
class AmbiguityItem:
    """One flagged word of a sentence, with the two readings to choose between."""

    step: int
    sentence_index: int  # in the step's sentences (`sentence_spans`), from 0
    word: str  # the written word, without surrounding punctuation
    offset: int  # of the written word in its sentence
    kind: str  # KIND_RIEUL or KIND_HOMOGRAPH
    choices: tuple[str, str]  # A is what the reader shows now
    key: str  # the sentence's key, as decisions are stored
    shown: str  # the lemma (ㄹ) or term (homograph) the reader shows
    other: str  # the other reading's lemma (ㄹ); empty for a homograph
    context_before: tuple[str, ...]
    target: str  # the sentence with the written word marked 「…」
    context_after: tuple[str, ...]

    def to_json(self) -> dict:
        """What a record keeps of the item (the request holds the context)."""
        return {
            "step": self.step,
            "sentence": self.sentence_index,
            "word": self.word,
            "offset": self.offset,
            "kind": self.kind,
            "choices": list(self.choices),
            "key": self.key,
            "shown": self.shown,
            "other": self.other,
        }


def marked(sentence: str, start: int, end: int) -> str:
    """The sentence with its characters [start, end) in 「」, trimmed."""
    word = f"{TARGET_OPEN}{sentence[start:end]}{TARGET_CLOSE}"
    return f"{sentence[:start]}{word}{sentence[end:]}".strip()


def _written_word_at(sentence: str, offset: int) -> tuple[int, int, str] | None:
    return next((w for w in written_words(sentence) if w[0] <= offset < w[1]), None)


def _term_choices(terms: TermList, term: str) -> tuple[str, str]:
    entry = terms[term]
    kind = "invented word" if entry.kind == KIND_INVENTED else "name"
    description = entry.description or f"alias of {entry.alias_of}"
    return f"the story's {kind} {term}: {description}", f"the ordinary Korean word {term}"


def step_items(step: Step, terms: TermList, base: Resolver) -> list[AmbiguityItem]:
    """The step's items in reading order, from its reader view with the terms alone. The same
    flag in the same written word of a sentence is one item."""
    units = reader_step(step, GlossaryRun(terms), base)
    spans = sentence_spans(step)
    sentences = [step.text[start:end] for start, end in spans]
    starts = [start for start, _ in spans]
    items, seen = [], set()
    for unit in units:
        index = bisect.bisect_right(starts, unit.start) - 1
        if index < 0 or unit.start >= spans[index][1]:
            continue
        sentence, offset = sentences[index], unit.start - spans[index][0]
        local = ReaderUnit(offset, unit.end - spans[index][0], unit.lemma, unit.kind)
        if unit.homograph:
            kind, other = KIND_HOMOGRAPH, ""
            choices = _term_choices(terms, unit.lemma)
        else:
            other = rieul_flag(sentence, local, base.lexicon) or ""
            if not other:
                continue
            kind, choices = KIND_RIEUL, (unit.lemma, other)
        word = _written_word_at(sentence, offset)
        if word is None or (index, kind, word[2], unit.lemma) in seen:
            continue
        seen.add((index, kind, word[2], unit.lemma))
        items.append(
            AmbiguityItem(
                step.number,
                index,
                word[2],
                word[0],
                kind,
                choices,
                sentence_key(sentence),
                unit.lemma,
                other,
                tuple(s.strip() for s in sentences[max(0, index - CONTEXT_BEFORE) : index]),
                marked(sentence, word[0], word[1]),
                tuple(s.strip() for s in sentences[index + 1 : index + 1 + CONTEXT_AFTER]),
            )
        )
    return items
