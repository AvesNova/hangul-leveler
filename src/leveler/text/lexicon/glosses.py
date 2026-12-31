"""English glosses for lexicon lemmas. A gloss source gives meanings only; it
never contributes a rank.

Sources:

  krdict  `external/glosses/krdict_glosses.csv`: 한국어기초사전 (KRDict, National
          Institute of Korean Language), one row per sense with a short English
          equivalent and an English definition. CC BY-SA 2.0 KR. Built in the
          private data repository (scripts/krdict_glosses.py); gitignored here.
  master  `external/glosses/master_words.csv`: hanbox's LLM-generated, hand-edited
          glosses for about 3,000 common words. Used where KRDict has nothing. Private:
          the file also carries Kimchi ranks.

Choosing one gloss for a (lemma, coarse POS) from KRDict:
  - the homograph: if one homograph has a better vocabularyLevel than all the
    others (초급 < 중급 < 고급 < none), that one. Otherwise the homographs are
    equally basic (연기 smoke / acting / delay) and there is no telling which one
    the learner thinks of: the one whose meanings overlap master_words' gloss
    if there is one, else no gloss at all (no meaning check is better than one
    a learner who knows the word fails);
  - the sense: the first one;
  - the text: at most two "; "-separated equivalents, without romanisations of
    the word itself (부대찌개 "budaejjigae; sausage jjigae" -> "sausage jjigae"),
    which would give the answer away. Nothing left: no gloss.
`senses` keeps every English equivalent of every homograph and sense, so that
a meaning check can avoid distractors that are in fact a meaning of the word.
"""

from __future__ import annotations

import csv
import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from leveler.paths import FileSignature, file_signature
from leveler.text import tags
from leveler.text.lexicon.krdict import KRDICT_FILE
from leveler.text.lexicon.sources import _read_pipe, normalise_headword

MASTER_FILE = "external/glosses/master_words.csv"

KRDICT_POS = {
    "명사": tags.NOUN,
    "동사": tags.PRED,
    "형용사": tags.PRED,
    "보조 동사": tags.PRED,
    "보조 형용사": tags.PRED,
    "부사": tags.ADV,
}
_LEVEL = {"초급": 0, "중급": 1, "고급": 2}
MAX_PARTS = 2  # "; "-separated equivalents shown in a meaning check
MAX_DISPLAY = 32  # characters; a second part is dropped if it would not fit


@dataclass(frozen=True)
class Gloss:
    text: str  # short, for display: "eye", "go; travel"
    source: str  # "krdict" or "master"
    senses: tuple[str, ...] = field(default=())  # every known English meaning of the lemma
    pos: str = ""  # the source's own POS for the chosen sense (KRDict: 동사, 형용사, ...)


Glosses = dict[tuple[str, str], Gloss]  # (lemma, coarse POS) -> gloss


def parts(equivalent: str) -> list[str]:
    """`"go; travel"` -> ["go", "travel"]; drops "(no equivalent expression)"."""
    out = [p.strip() for p in equivalent.split(";")]
    return [p for p in out if p and not (p.startswith("(") and p.endswith(")"))]


def display(lemma: str, equivalent: str) -> str:
    """At most MAX_PARTS parts that are not romanisations of `lemma`."""
    keep = [p for p in parts(equivalent) if not is_romanisation(p, lemma)]
    out: list[str] = []
    for p in keep[:MAX_PARTS]:
        if out and len("; ".join([*out, p])) > MAX_DISPLAY:
            break
        out.append(p)
    return "; ".join(out)


# --- romanisation (Revised Romanisation, syllable by syllable, no sound changes) ---

_RR_LEAD = "g kk n d tt r m b pp s ss - j jj ch k t p h".split()
_RR_VOWEL = "a ae ya yae eo e yeo ye o wa wae oe yo u wo we wi yu eu ui i".split()
_RR_TAIL = "- k k k n n n t l k m l l l p l m p p t t ng t t k t p t".split()


def romanise(word: str) -> str:
    out = []
    for ch in word:
        code = ord(ch) - 0xAC00
        if not 0 <= code < 11172:
            continue
        lead, vowel, tail = code // 588, (code // 28) % 21, code % 28
        out += [_RR_LEAD[lead], _RR_VOWEL[vowel], _RR_TAIL[tail]]
    return "".join(out).replace("-", "")


def is_romanisation(part: str, lemma: str) -> bool:
    """True if `part`, or one of its words, spells (part of) `lemma` in Latin
    letters: 'budaejjigae' and 'sausage jjigae' for 부대찌개, 'Hangawi' for 한가위,
    'camera' for 카메라."""
    letters = re.sub(r"[^a-z]", "", part.lower())
    if len(letters) < 3:
        return False
    stem = lemma.removesuffix("하다") if len(lemma) > 2 else lemma
    if any(_like(letters, t) for t in {romanise(lemma), romanise(stem)}):
        return True
    # one word of the part against any run of two or more syllables of the stem
    runs = {romanise(stem[i:j]) for i in range(len(stem)) for j in range(i + 2, len(stem) + 1)}
    words = [w for w in re.findall(r"[a-z]+", part.lower()) if len(w) >= 4]
    return any(_like(w, r) for w in words for r in runs if r)


def is_only_romanisation(equivalent: str, lemma: str) -> bool:
    """True if every part of `equivalent` is `lemma` in Latin letters, letter for letter ('nae' for
    내, 'Dong-uibogam' for 동의보감): it tells nothing of the meaning. A romanisation with sound
    changes is not found, and a loanword spelled as it is romanised ('hotel') is."""
    romanised = romanise(lemma)
    letters = [re.sub(r"[^a-z]", "", part.lower()) for part in parts(equivalent)]
    return bool(letters) and all(part == romanised for part in letters)


def _like(a: str, b: str) -> bool:
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


# --- loading -------------------------------------------------------------------------


def _krdict_rows(path: Path) -> dict[str, list[dict]]:
    """The KRDict rows that have an English equivalent, by lemma: the file as it is now."""
    return _krdict_rows_of_revision(path, file_signature(path))


@lru_cache(maxsize=1)
def _krdict_rows_of_revision(path: Path, _signature: FileSignature) -> dict[str, list[dict]]:
    """Parsed once per revision of the file and shared (the rows of the whole dictionary are
    large): nothing changes them after loading."""
    by_lemma: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if parts(row["equivalent"]):
                by_lemma.setdefault(row["lemma"], []).append(row)
    return by_lemma


def load_krdict(path: Path, master: Glosses | None = None) -> dict[tuple[str, str], Gloss | None]:
    """KRDict glosses; `master` only helps choose between equally basic homographs.
    None: KRDict has the word but no usable gloss for it (see the module docstring)."""
    if not path.exists():
        return {}
    out: dict[tuple[str, str], Gloss | None] = {}
    for lemma, rows in _krdict_rows(path).items():
        senses = tuple(dict.fromkeys(p for r in rows for p in parts(r["equivalent"])))
        for pos, by_hom in _homographs(rows).items():
            chosen = _choose_homograph(by_hom, master.get((lemma, pos)) if master else None)
            text, first = _main_gloss(lemma, chosen)
            out[(lemma, pos)] = Gloss(text, "krdict", senses, first["pos"]) if first else None
    return out


def _homographs(rows: list[dict]) -> dict[str, dict[str, list[dict]]]:
    by_pos: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        if pos := KRDICT_POS.get(row["pos"]):
            by_pos.setdefault(pos, {}).setdefault(row["homonym"], []).append(row)
    return by_pos


def _main_gloss(lemma: str, chosen: list[dict] | None) -> tuple[str, dict | None]:
    if chosen:
        first = min(chosen, key=lambda row: int(row["sense"] or 1))
        if text := display(lemma, first["equivalent"]):
            return text, first
    return "", None


def _choose_homograph(by_hom: dict[str, list[dict]], master: Gloss | None) -> list[dict] | None:
    if len(by_hom) == 1:
        return next(iter(by_hom.values()))
    level = {h: min(_LEVEL.get(r["level"], 3) for r in rows) for h, rows in by_hom.items()}
    best = min(level.values())
    top = [h for h in by_hom if level[h] == best]
    if len(top) == 1:
        return by_hom[top[0]]
    if master:
        want = content_words(master.text)
        for h in sorted(top, key=int):
            if any(want & content_words(r["equivalent"]) for r in by_hom[h]):
                return by_hom[h]
    return None


def load_master(path: Path) -> Glosses:
    """master_words.csv has no reliable POS per gloss, so the gloss is stored
    under every test POS; homographs (눈 eye / snow): the most frequent one."""
    if not path.exists():
        return {}
    best: dict[str, tuple[float, str]] = {}
    for row in _read_pipe(path):
        gloss = (row.get("English") or "").strip()
        if not gloss:
            continue
        rank = float(row["Kimchi Rank"] or "inf")
        word = normalise_headword(row["Word"])
        if word not in best or rank < best[word][0]:
            best[word] = (rank, gloss)
    return {
        (w, pos): Gloss(g, "master", (g,))
        for w, (_, g) in best.items()
        for pos in (tags.NOUN, tags.PRED, tags.ADV)
    }


def load(data_dir: Path) -> Glosses:
    """Every gloss source under `data_dir`, merged: KRDict where it has the
    (lemma, POS), else master_words.csv. Where KRDict has the word but gives no
    usable gloss (equally basic homographs, only a romanisation), there is none."""
    master = load_master(data_dir / MASTER_FILE)
    merged = master | load_krdict(data_dir / KRDICT_FILE, master)
    return {k: g for k, g in merged.items() if g is not None}


def reader_meaning_lookup(data_dir: Path) -> Callable[[str, str], tuple[str, ...]]:
    """Display the main gloss first where available, with other KRDict senses after it.

    Resolve only the words that occur in prepared chapters. A reader can also show senses for
    homographs the quiz excludes, because the reader has the sentence for context.
    """
    master = load_master(data_dir / MASTER_FILE)
    path = data_dir / KRDICT_FILE
    entries = _krdict_rows(path) if path.exists() else {}

    @lru_cache(maxsize=8192)
    def lookup(lemma: str, pos: str) -> tuple[str, ...]:
        fallback = master.get((lemma, pos))
        homographs = _homographs(entries.get(lemma, [])).get(pos)
        if not homographs:
            return (fallback.text,) if fallback else ()
        main, _ = _main_gloss(lemma, _choose_homograph(homographs, fallback))
        equivalents = (
            part
            for rows in homographs.values()
            for row in rows
            for part in parts(row["equivalent"])
            if not is_romanisation(part, lemma)
        )
        return tuple(dict.fromkeys((*parts(main), *equivalents)))

    return lookup


# --- grammar glosses -----------------------------------------------------------------

GRAMMAR_POS = {"조사", "어미", "접사", "의존 명사"}  # KRDict POS of particles, endings, affixes
MAX_DEFINITIONS = 2  # senses shown for a grammar point
MAX_DEFINITION_LENGTH = 160  # characters; a longer definition is cut at a word boundary


def _shortened(definition: str) -> str:
    if len(definition) <= MAX_DEFINITION_LENGTH:
        return definition
    return definition[:MAX_DEFINITION_LENGTH].rsplit(" ", 1)[0] + "…"


def grammar_definition_lookup(
    data_dir: Path,
) -> Callable[[tuple[str, ...], str, str | None], tuple[str, ...]]:
    """KRDict definitions of grammar entries (particles, endings, affixes, bound nouns).

    KRDict's English equivalent of a particle or ending is only its romanisation (`-neura`), so
    the definition is what is shown. `lookup(headwords, pos, require=, prefer=)` tries the
    headwords in order and returns the definitions of the first that is a KRDict entry of `pos`,
    or (). Homographs: those whose first definition contains `require` (a headword without one is
    skipped); among them, those containing `prefer` if any do; then the homograph with the most
    senses (the common one), then the first.
    """
    path = data_dir / KRDICT_FILE
    entries: dict[tuple[str, str], dict[str, list[dict]]] = {}
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["pos"] in GRAMMAR_POS:
                    homographs = entries.setdefault((row["lemma"], row["pos"]), {})
                    homographs.setdefault(row["homonym"], []).append(row)

    def lookup(
        headwords: tuple[str, ...],
        pos: str,
        require: str | None = None,
        prefer: str | None = None,
    ) -> tuple[str, ...]:
        for headword in headwords:
            candidates = list(entries.get((headword, pos), {}).values())
            if require:
                candidates = [rows for rows in candidates if require in rows[0]["definition"]]
            if not candidates:
                continue
            preferred = [rows for rows in candidates if prefer and prefer in rows[0]["definition"]]
            rows = max(preferred or candidates, key=len)  # max keeps the first of equal lengths
            rows = sorted(rows, key=lambda row: int(row["sense"] or 1))
            return tuple(_shortened(row["definition"]) for row in rows[:MAX_DEFINITIONS])
        return ()

    return lookup


# --- comparing glosses ---------------------------------------------------------------

_STOP = set(
    "a an the to be of and or in on at by for with as from into one one's oneself "
    "someone someone's something something's somebody thing things state act being "
    "very much more get make do have not no".split()
)


def content_words(text: str) -> set[str]:
    """Lower-case English content words, for telling whether two glosses overlap."""
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    return {_stem(w.removesuffix("'s")) for w in words if w not in _STOP and len(w) > 1}


def _stem(w: str) -> str:
    """Crude plural/verb-form folding: houses -> house, cooked -> cook."""
    for suffix in ("ing", "ed", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3 and not w.endswith("ss"):
            return w[: -len(suffix)]
    return w
