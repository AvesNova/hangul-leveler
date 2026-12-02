"""Grammar pattern definitions: the data model, the matcher mini-language and
the loader for `patterns.toml`.

A pattern describes one grammar point as a sequence of Kiwi morphemes. The
`match` string is a space-separated list of elements:

    FORMS/TAGS        one morpheme. FORMS is `*` (any form) or alternatives
                      separated by `|`; TAGS is one or more Kiwi tag prefixes
                      separated by `|` (`J` = any particle, `V` = any predicate
                      stem, `EC` = connective endings). `/TAGS` may be omitted.
                      A tag containing `-` (`VV-I`) is compared with the full
                      Kiwi tag, otherwise the -I/-R marker is ignored.
                      A form ending in `(요)` also matches with the polite 요
                      fused on, as Kiwi emits it: `네(요)/EF` = 네 or 네요.
    +FORMS/TAGS       the morpheme must be attached to the one before it (no
                      space): `&*/NNG +받/V` is 사랑받다 but not 선물 받다.
    FORMS/TAGS?       optional morpheme: the bounded gap for particles that
                      real usage inserts (`ㄹ/ETM 수/NNB 가|는|도/J? 없/VA`).
    !FORMS/TAGS       negative context: the morpheme at this position must NOT
                      match. Nothing is consumed. At the start of the sequence
                      it looks at the morpheme before the match.
    &FORMS/TAGS       positive context: must match, is not part of the match.

Forms are written with ordinary compatibility jamo (ㄴ ㄹ ㅁ ㅂ ㅆ); Kiwi's
conjoining finals (ᆫ ᆯ ᆷ ᆸ ᆻ) are normalised to them on both sides. Kiwi
already normalises most allomorphs (았 -> 었, 아서 -> 어서, 와 -> 오 + 어),
but patterns list every allomorph anyway so they stay readable and survive a
Kiwi model change.

`match` may also be a list of strings: alternative analyses of the same
grammar point. `{NAME}` is replaced by the entry NAME of the file's `[macros]`
table before parsing.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from leveler.text import tags as _tags

DEFAULT_PATTERNS = Path(__file__).with_name("patterns.toml")

_JONGSEONG = str.maketrans({"ᆫ": "ㄴ", "ᆯ": "ㄹ", "ᆷ": "ㅁ", "ᆸ": "ㅂ", "ᆻ": "ㅆ", "ᆼ": "ㅇ"})

CONSUME, REQUIRE, FORBID = "consume", "require", "forbid"

KINDS = {
    "p": "particle",
    "e": "ending",
    "a": "auxiliary",
    "s": "suffix",
    "x": "expression",
}


def normalise_form(form: str) -> str:
    """Kiwi's conjoining final consonants -> compatibility jamo (ᆯ -> ㄹ)."""
    return form.translate(_JONGSEONG)


class PatternError(ValueError):
    pass


@dataclass(frozen=True)
class Element:
    forms: frozenset[str] | None  # None = any form
    tags: tuple[str, ...] | None  # tag prefixes; None = any tag
    mode: str = CONSUME
    optional: bool = False
    attached: bool = False  # no whitespace between this morpheme and the previous one

    def accepts(self, form: str, tag: str) -> bool:
        """`form` must already be normalised; `tag` is the raw Kiwi tag."""
        if self.forms is not None and form not in self.forms:
            return False
        if self.tags is None:
            return True
        base = _tags.base_tag(tag)
        return any(tag == t if "-" in t else base.startswith(t) for t in self.tags)

    @property
    def literal(self) -> bool:
        return self.mode == CONSUME and not self.optional and self.forms is not None


def _expand_forms(text: str) -> list[str]:
    out = []
    for f in text.split("|"):
        f = normalise_form(f)
        if f.endswith("(요)"):  # Kiwi fuses the polite 요 into many endings: 네 / 네요
            out += [f[:-3], f[:-3] + "요"]
        else:
            out.append(f)
    return out


def parse_element(text: str) -> Element:
    raw = text
    mode = CONSUME
    if text[0] in "!&":
        mode = FORBID if text[0] == "!" else REQUIRE
        text = text[1:]
    attached = text.startswith("+")
    if attached:
        text = text[1:]
    optional = text.endswith("?")
    if optional:
        text = text[:-1]
    forms_s, sep, tags_s = text.partition("/")
    if not forms_s or (sep and not tags_s):
        raise PatternError(f"bad element {raw!r}")
    if (optional or attached) and mode != CONSUME:
        raise PatternError(f"context element cannot be optional or attached: {raw!r}")
    forms = None if forms_s == "*" else frozenset(_expand_forms(forms_s))
    if forms is not None and "" in forms:
        raise PatternError(f"empty form alternative in {raw!r}")
    tags = tuple(tags_s.split("|")) if sep else None
    if tags is not None and "" in tags:
        raise PatternError(f"empty tag alternative in {raw!r}")
    if forms is None and tags is None:
        raise PatternError(f"element matches everything: {raw!r}")
    return Element(forms, tags, mode, optional, attached)


def parse_sequence(text: str) -> tuple[Element, ...]:
    elems = tuple(parse_element(part) for part in text.split())
    consuming = [e for e in elems if e.mode == CONSUME]
    if not consuming or all(e.optional for e in consuming):
        raise PatternError(f"sequence needs a non-optional morpheme: {text!r}")
    first = next(e for e in elems if e.mode == CONSUME)
    if first.optional:
        raise PatternError(f"sequence cannot start with an optional morpheme: {text!r}")
    return elems


@dataclass(frozen=True)
class Pattern:
    id: str
    form: str  # display form, e.g. -(으)ㄹ 수밖에 없다
    meaning: str
    level: int  # 1-6, the pattern author's judgement (see patterns.toml header)
    sequences: tuple[tuple[Element, ...], ...]
    kimchi: str | None = None  # key of a Kimchi Reader grammar item, if linked
    priority: int = 0  # tie-break between equally long, equally specific matches
    examples: tuple[str, ...] = ()  # sentences that must contain the pattern
    counter_examples: tuple[str, ...] = ()  # sentences that must not
    note: str = ""
    order: int = field(default=0, compare=False)

    @property
    def kind(self) -> str:
        return KINDS.get(self.id.split(".", 1)[0], "expression")


def _expand_macros(text: str, macros: dict[str, str]) -> str:
    def sub(m: re.Match) -> str:
        if m.group(1) not in macros:
            raise PatternError(f"unknown macro {m.group(0)}")
        return macros[m.group(1)]

    return re.sub(r"\{(\w+)\}", sub, text)


def _pattern(raw: dict, order: int, macros: dict[str, str]) -> Pattern:
    known = {
        "id", "form", "meaning", "level", "match", "kimchi", "priority", "yes", "no", "note",
    }  # fmt: skip
    pid = raw.get("id", f"#{order}")
    extra = set(raw) - known
    if extra:
        raise PatternError(f"{pid}: unknown keys {sorted(extra)}")
    for key in ("id", "form", "meaning", "level", "match"):
        if key not in raw:
            raise PatternError(f"{pid}: missing {key!r}")
    level = raw["level"]
    if not isinstance(level, int) or not 1 <= level <= 6:
        raise PatternError(f"{pid}: level must be 1-6")
    match = raw["match"]
    try:
        alternatives = [match] if isinstance(match, str) else match
        sequences = tuple(parse_sequence(_expand_macros(m, macros)) for m in alternatives)
    except PatternError as e:
        raise PatternError(f"{pid}: {e}") from None
    if not sequences:
        raise PatternError(f"{pid}: empty match")
    return Pattern(
        id=pid,
        form=raw["form"],
        meaning=raw["meaning"],
        level=level,
        sequences=sequences,
        kimchi=raw.get("kimchi"),
        priority=raw.get("priority", 0),
        examples=tuple(raw.get("yes", ())),
        counter_examples=tuple(raw.get("no", ())),
        note=raw.get("note", ""),
        order=order,
    )


def parse_patterns(data: dict) -> list[Pattern]:
    macros = data.get("macros", {})
    patterns = [_pattern(raw, i, macros) for i, raw in enumerate(data.get("pattern", []))]
    seen: set[str] = set()
    for p in patterns:
        if p.id in seen:
            raise PatternError(f"duplicate pattern id {p.id}")
        seen.add(p.id)
    return patterns


def load_patterns(path: Path | None = None) -> list[Pattern]:
    with open(path or DEFAULT_PATTERNS, "rb") as f:
        return parse_patterns(tomllib.load(f))
