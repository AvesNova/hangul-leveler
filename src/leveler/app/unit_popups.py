"""What the reader's popup shows for a tapped unit of each kind, computed on the server.

content: the word's lemma and its dictionary meanings. grammar: the KRDict definition of the
particle, ending or affix. title: the KRDict definition of the title. name: just "name".
Without a dictionary entry a grammar unit or title shows a generic label, so nothing here
needs KRDict to work.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from leveler.text import tags
from leveler.text.analyser import Morph
from leveler.text.lexicon.table import Resolved

# Conjoining final consonants (U+11A8..U+11C2), as Kiwi writes an ending's ㄴ in 간, 갈, 합니다.
_FINAL_CONSONANTS = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
_COMPATIBILITY_JAMO = {chr(0x11A8 + i): jamo for i, jamo in enumerate(_FINAL_CONSONANTS)}
_TITLE_MENTION = "address"  # KRDict defines the title bound nouns (양 씨 군 님) as used to address
# Words KRDict's definitions of an ending's homographs use for the ending's role, by Kiwi tag, so
# that a sentence-final 다 is not glossed as the connective -다.
_ENDING_ROLES = {"EF": "sentence-final", "EC": "connective", "ETM": "adnominal", "ETN": "noun"}
_PLAIN_TITLE = "a title used after a name"
_PLAIN_GRAMMAR = "grammar point"
_PLAIN_NAME = "name"


class UnitPopup(NamedTuple):
    label: str  # the kind as the learner sees it: word, particle, ending, grammar point, ...
    meanings: tuple[str, ...]
    meaning_found: bool  # False when `meanings` is only a generic placeholder


def ending_headwords(form: str, tag: str) -> tuple[str, ...]:
    """KRDict headwords an ending can have: `느라` -> `-느라`, a pre-final `었` -> `-었-`, and
    Kiwi's final-consonant `ᆫ다` -> `-ㄴ다`."""
    written = "".join(_COMPATIBILITY_JAMO.get(char, char) for char in form)
    bare, pre_final = f"-{written}", f"-{written}-"
    return (pre_final, bare) if tags.base_tag(tag) == "EP" else (bare, pre_final)


def grammar_headwords(morph: Morph) -> tuple[tuple[str, ...], str]:
    """(KRDict headwords, KRDict POS) for a single-morpheme grammar unit."""
    first = tags.base_tag(morph.tag)[0]
    if first == "J":
        return (morph.form,), "조사"
    if first == "E":
        return ending_headwords(morph.form, morph.tag), "어미"
    if tags.base_tag(morph.tag).startswith(("XS", "XP")):
        return (f"-{morph.form}", f"{morph.form}-"), "접사"
    return (morph.form,), "의존 명사"


def grammar_label(unit_morphs: tuple[Morph, ...]) -> str:
    """particle, ending or the generic grammar point."""
    if len(unit_morphs) == 1:
        first = tags.base_tag(unit_morphs[0].tag)[0]
        if first == "J":
            return "particle"
        if first == "E":
            return "ending"
    return _PLAIN_GRAMMAR


class UnitPopups:
    """Popup text for resolved units, from the dictionary meanings and KRDict grammar entries."""

    def __init__(
        self,
        meanings: Callable[[str, str], tuple[str, ...]],
        definitions: Callable[..., tuple[str, ...]],
    ):
        self.meanings = meanings
        self.definitions = definitions

    def popup(
        self,
        kind: str,
        resolved: Resolved,
        gloss: str | None = None,
        description: str | None = None,
    ) -> UnitPopup:
        """`gloss`: the meaning of an invented term; `description`: what the book has said of
        a name or an invented term up to its place. They replace the generic name label."""
        if kind == tags.KIND_NAME and (gloss or description):
            return UnitPopup(
                _PLAIN_NAME, tuple(text for text in (gloss, description) if text), True
            )
        if kind == tags.KIND_CONTENT:
            meanings = self.meanings(resolved.lemma, resolved.pos)
            return UnitPopup("word", meanings, bool(meanings))
        if kind == tags.KIND_NAME:
            return UnitPopup(_PLAIN_NAME, (_PLAIN_NAME,), False)
        if kind == tags.KIND_TITLE:
            return self._title(resolved)
        return self._grammar(resolved)

    def _title(self, resolved: Resolved) -> UnitPopup:
        form = resolved.unit.morphs[0].form
        found = self.definitions((form,), "의존 명사", require=_TITLE_MENTION) or self.meanings(
            form, tags.NOUN
        )
        return UnitPopup("title", found or (_PLAIN_TITLE,), bool(found))

    def _grammar(self, resolved: Resolved) -> UnitPopup:
        morphs = resolved.unit.morphs
        label = grammar_label(morphs)
        found: tuple[str, ...] = ()
        if len(morphs) == 1 and not tags.is_predicate(morphs[0].tag):
            headwords, pos = grammar_headwords(morphs[0])
            role = _ENDING_ROLES.get(tags.base_tag(morphs[0].tag))
            found = self.definitions(headwords, pos, prefer=role)
        elif resolved.unit.candidates:
            found = self.meanings(resolved.unit.lemma, resolved.unit.pos)
        return UnitPopup(label, found or (_PLAIN_GRAMMAR,), bool(found))
