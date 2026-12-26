"""Which headword of the Standard Korean Dictionary (표준국어대사전) each KRDict entry sits under.

The Standard dictionary gives one numbered headword to one word, in all its word classes, and
separate numbers to unrelated words of one spelling; KRDict makes one entry per word class. The
table built here (`leveler lexicon headwords`) says for each KRDict entry which headword it is, so
that `lexicon/words.py` can tell which entries are one word.

The match. The candidates of an entry are the headwords with its spelling. Neither dictionary
refers to the other, but KRDict's definitions are mostly simplified versions of the Standard
dictionary's, so a candidate's score is

    overlap of the definitions   0 to 1
    + SAME_CLASS                 if the headword is also used in the entry's word class
    + SAME_ORIGIN / - OTHER_ORIGIN / - ONE_WITHOUT_ORIGIN   by the Chinese
                                 characters or foreign word the two come from
    - MARKED_FORM                if the headword is a dialect, archaic, North Korean or wrong form

and the entries of one spelling are placed together: the choice with the highest sum of scores,
less SHARED_HEADWORD for each two entries of one word class put under one headword.

The weights were set by hand on a sample of spellings, not fitted. No entry is ever placed by
hand: a wrong match is mended here or stands. What the table says of an entry is its `basis`:

    match                   under this headword
    noun_determiner_pair    the Standard dictionary has no fitting headword, and the entry is one
                            of a -적 noun and its determiner, which are one word
    same_class              the headword fits, but another entry of the same word class fits it
                            better, and entries of one word class are always separate words
    low_score               no headword of the spelling fits
    spelling_not_found      the Standard dictionary does not have the spelling
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from leveler.stored import write_whole
from leveler.text.lexicon.krdict import (
    HEADWORD_KEY_COLUMN,
    KRDICT_FILE,
    STANDARD_HEADWORDS_FILE,
    WORD_CLASSES,
)
from leveler.text.lexicon.standard_dictionary import (
    SourceEntry,
    StandardHeadword,
    krdict_source_entries,
    standard_headwords,
)

SAME_CLASS = 0.25
SAME_ORIGIN = 0.5
OTHER_ORIGIN = 0.4
ONE_WITHOUT_ORIGIN = 0.4
MARKED_FORM = 0.4
SHARED_HEADWORD = 0.25
# Below this score the entry is taken to be a word the Standard dictionary does not have.
LOWEST_SCORE = 0.2

BASIS_MATCH = "match"
BASIS_PAIR = "noun_determiner_pair"
BASIS_SAME_CLASS = "same_class"
BASIS_LOW_SCORE = "low_score"
BASIS_NOT_FOUND = "spelling_not_found"

PAIR_ENDING = "적"
PAIR_CLASSES = frozenset({"명사", "관형사"})

COLUMNS = (
    "krdict_id",
    "lemma",
    "pos",
    "homonym",
    HEADWORD_KEY_COLUMN,  # entries of one lemma with the same key are one word; may be empty
    "standard_headword",  # the best candidate, with its homonym number, whatever the basis
    "standard_id",  # its id in the Standard dictionary
    "score",
    "margin",  # the score less that of the best other candidate; empty when there is none
    "basis",
)

_MARKED_FORM = re.compile(r"의 (잘못|방언|옛말|북한어)|→")
_SHORT_FORM_OF = re.compile(r"[‘'][^’']*[’']의 (준말|본말|높임말|낮춤말)")
_IMAGE_OF_CHARACTER = "<hanja>"  # KRDict shows a few characters as pictures


def spelling(headword: str) -> str:
    """A Standard headword without its homonym number and its marks (배02, 가락-국수, 가^나)."""
    return re.sub(r"[-^ㆍ ]", "", re.sub(r"\d+$", "", headword))


def chinese_characters(text: str) -> str:
    return "".join(re.findall(r"[\u3400-\u9fff]", text))


def origin_letters(origin: str) -> str:
    """The Chinese characters of an origin, else its Latin letters without their marks; "" for a
    native word. Hangul in an origin (尖銳하다) is the native part of the word."""
    normalised = unicodedata.normalize("NFKD", origin).lower()
    return chinese_characters(normalised) or "".join(re.findall(r"[a-z]", normalised))


@cache
def letter_pairs(definition: str) -> frozenset[str]:
    """The pairs of adjacent syllables of a definition's words, and its one-syllable words.
    "‘가’의 준말" (short form of) says how a word is made, not what it means: only the kind of
    relation is kept."""
    words = re.sub(r"[^가-힣]", " ", _SHORT_FORM_OF.sub(r"\1", definition)).split()
    pairs = {word[i : i + 2] for word in words for i in range(len(word) - 1)}
    return frozenset(pairs | {word for word in words if len(word) == 1})


@dataclass(frozen=True)
class Candidate:
    headword: StandardHeadword
    score: float


@dataclass(frozen=True)
class Placement:
    """What the table says of one KRDict entry (see the module docstring)."""

    entry: SourceEntry
    candidate: Candidate | None
    margin: float | None
    basis: str
    key: str  # entries of one spelling with the same key are one word; "" for none


class HeadwordMatcher:
    """Places the entries of one spelling under the headwords of the Standard dictionary."""

    def __init__(self, headwords: Iterable[StandardHeadword]) -> None:
        self.by_spelling: dict[str, list[StandardHeadword]] = defaultdict(list)
        uses: Counter[str] = Counter()
        definitions = 0
        for headword in headwords:
            self.by_spelling[spelling(headword.headword)].append(headword)
            for section in headword.sections:
                for definition in section.definitions:
                    uses.update(letter_pairs(definition))
                    definitions += 1
        self._uses, self._definitions = uses, definitions

    def _rarity(self, pairs: Iterable[str]) -> float:
        """The summed inverse document frequency: a pair few definitions hold says more."""
        # sorted: a sum of floats depends on its order, and that of a set on the process
        return sum(math.log(self._definitions / (1 + self._uses[pair])) for pair in sorted(pairs))

    def _overlap(self, first: str, second: str) -> float:
        """Two definitions' shared letter pairs, weighted by rarity (Dice), 0 to 1."""
        pairs = letter_pairs(first), letter_pairs(second)
        if not all(pairs):
            return 0.0
        return 2 * self._rarity(pairs[0] & pairs[1]) / sum(map(self._rarity, pairs))

    def score(self, entry: SourceEntry, headword: StandardHeadword) -> float:
        """How well `headword` fits `entry`: about 1.7 at most, below 0 for a clear misfit."""
        score = 0.0
        definitions = [d for section in headword.sections for d in section.definitions]
        if entry.definitions and definitions:
            best = [max(self._overlap(own, other) for other in definitions)
                    for own in entry.definitions]  # fmt: skip
            weights = [1 / (index + 1) for index in range(len(best))]  # early senses weigh more
            average = sum(b * w for b, w in zip(best, weights, strict=True)) / sum(weights)
            score += (average + max(best)) / 2
        # a 명사 entry also fits a headword used as 의존 명사, a 동사 entry one used as 보조 동사
        classes = {section.word_class for section in headword.sections}
        if entry.word_class in classes | {name.split()[-1] for name in classes if name}:
            score += SAME_CLASS
        if _IMAGE_OF_CHARACTER not in entry.origin:  # else the characters are not known
            own, other = map(origin_letters, (entry.origin, headword.origin))
            if own and own == other:
                score += SAME_ORIGIN
            elif bool(own) != bool(other):
                score -= ONE_WITHOUT_ORIGIN
            elif chinese_characters(own + other) and not set(own) & set(other):
                score -= OTHER_ORIGIN  # two foreign words may be one, written by two languages
        if definitions and _MARKED_FORM.search(definitions[0]):
            score -= MARKED_FORM
        return score

    @staticmethod
    def _choice(candidates: Sequence[Sequence[Candidate]]) -> list[Candidate]:
        """One of its candidates for each entry of one word class: from everyone's best, one
        entry or two at once are moved as long as that raises the sum."""

        def total(choice: Sequence[Candidate]) -> float:
            shared = Counter(candidate.headword.code for candidate in choice)
            pairs = sum(math.comb(count, 2) for count in shared.values())
            return sum(candidate.score for candidate in choice) - SHARED_HEADWORD * pairs

        chosen = [own[0] for own in candidates]
        best = total(chosen)
        improved = True
        while improved:
            improved = False
            for i, j in itertools.combinations_with_replacement(range(len(chosen)), 2):
                for of_i, of_j in itertools.product(candidates[i], candidates[j]):
                    trial = list(chosen)
                    trial[i], trial[j] = of_i, of_j
                    if (value := total(trial)) > best + 1e-9:
                        chosen, best, improved = trial, value, True
        return chosen

    def place(self, entries: Sequence[SourceEntry]) -> list[Placement]:
        """The placements of all the entries of one spelling, by homonym number."""
        ordered = sorted(entries, key=lambda entry: (entry.homonym, entry.entry_id))
        headwords = self.by_spelling.get(spelling(ordered[0].headword), [])
        placed: dict[str, Placement] = {}
        for _, of_class in itertools.groupby(
            sorted(ordered, key=lambda entry: entry.word_class), key=lambda entry: entry.word_class
        ):
            same_class = list(of_class)
            if not headwords:
                for entry in same_class:
                    placed[entry.entry_id] = Placement(entry, None, None, BASIS_NOT_FOUND, "")
                continue
            candidates = [
                sorted(
                    (Candidate(headword, self.score(entry, headword)) for headword in headwords),
                    key=lambda candidate: (-candidate.score, candidate.headword.headword),
                )
                for entry in same_class
            ]
            # n entries never need more than their n best: one of those is free of the others
            chosen = self._choice([own[: len(same_class)] for own in candidates])
            for entry, own, candidate in zip(same_class, candidates, chosen, strict=True):
                others = [other.score for other in own if other is not candidate]
                margin = candidate.score - others[0] if others else None
                rivals = [
                    (-other.score, index)
                    for index, other in enumerate(chosen)
                    if other.headword is candidate.headword
                ]
                if candidate.score < LOWEST_SCORE:
                    basis = BASIS_LOW_SCORE
                elif same_class[min(rivals)[1]] is not entry:
                    basis = BASIS_SAME_CLASS
                else:
                    basis = BASIS_MATCH
                key = f"stdict:{candidate.headword.code}" if basis == BASIS_MATCH else ""
                placed[entry.entry_id] = Placement(entry, candidate, margin, basis, key)
        return _pairs_joined([placed[entry.entry_id] for entry in ordered])


def _pairs_joined(placements: list[Placement]) -> list[Placement]:
    """The placements, with a -적 noun and its determiner put under one key when either has no
    headword: the other's, or one of their own."""
    if (
        len(placements) != 2
        or not placements[0].entry.headword.endswith(PAIR_ENDING)
        or {placement.entry.word_class for placement in placements} != PAIR_CLASSES
        or all(placement.key for placement in placements)
    ):
        return placements
    key = next((p.key for p in placements if p.key), f"pair:{placements[0].entry.headword}")
    return [
        p if p.key else Placement(p.entry, p.candidate, p.margin, BASIS_PAIR, key)
        for p in placements
    ]


def _row(placement: Placement) -> dict[str, str]:
    entry, candidate = placement.entry, placement.candidate
    return {
        "krdict_id": entry.entry_id,
        "lemma": entry.headword,
        "pos": entry.word_class,
        "homonym": str(entry.homonym),
        HEADWORD_KEY_COLUMN: placement.key,
        "standard_headword": candidate.headword.headword if candidate else "",
        "standard_id": candidate.headword.code if candidate else "",
        "score": f"{candidate.score:.2f}" if candidate else "",
        "margin": "" if placement.margin is None else f"{placement.margin:.2f}",
        "basis": placement.basis,
    }


def _content_entries(glosses: Path) -> dict[str, tuple[str, str]]:
    """Entry id -> spelling and word class of the content-word entries of our KRDict table."""
    with open(glosses, encoding="utf-8", newline="") as file:
        return {
            row["krdict_id"]: (row["lemma"], row["pos"])
            for row in csv.DictReader(file)
            if row["pos"] in WORD_CLASSES
        }


def _write_table(path: Path, rows: Iterable[dict[str, str]]) -> None:
    lines = [",".join(COLUMNS)]
    for row in rows:
        if any("," in value or '"' in value or "\n" in value for value in row.values()):
            raise ValueError(f"a value of the headword table needs quoting: {row}")
        lines.append(",".join(row[column] for column in COLUMNS))
    write_whole(path, "\n".join(lines) + "\n")


def unplaced_file(table: Path) -> Path:
    """The list beside the table of every entry that no Standard headword was found for."""
    return table.with_name(f"{table.stem}_unplaced.csv")


def hashes_file(table: Path) -> Path:
    """The SHA-256 of every source file, beside the table (the format of `sha256sum`)."""
    return table.with_name(f"{table.stem}_sources.sha256")


def build_headword_table(standard: Path, krdict: Path, data_dir: Path) -> str:
    """Write the table for every content-word entry of the KRDict table under `data_dir`, from the
    XML files of the two dictionaries in the directories `standard` and `krdict`, with its list
    of unplaced entries and its sources' hashes beside it. Returns a one-line summary. Raises
    ValueError when the KRDict files lack one of the entries or have it otherwise."""
    wanted = _content_entries(data_dir / KRDICT_FILE)
    by_spelling: dict[str, list[SourceEntry]] = defaultdict(list)
    found: dict[str, tuple[str, str]] = {}
    for entry in krdict_source_entries(krdict):
        if entry.entry_id in wanted:
            by_spelling[entry.headword].append(entry)
            found[entry.entry_id] = (entry.headword, entry.word_class)
    differing = [entry_id for entry_id in wanted if found.get(entry_id) != wanted[entry_id]]
    if differing:
        raise ValueError(
            f"{len(differing)} entries of {data_dir / KRDICT_FILE} are not in {krdict} with that "
            f"spelling and word class (first: {min(differing)}): use another KRDict download"
        )
    matcher = HeadwordMatcher(standard_headwords(standard))
    placements = [
        placement
        for lemma in sorted(by_spelling)
        for placement in matcher.place(by_spelling[lemma])
    ]
    table = data_dir / STANDARD_HEADWORDS_FILE
    _write_table(table, map(_row, placements))
    _write_table(
        unplaced_file(table),
        (_row(p) for p in placements if p.basis != BASIS_MATCH),
    )
    write_whole(
        hashes_file(table),
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}/{path.name}\n"
            for name, directory in (("krdict", krdict), ("stdict", standard))
            for path in sorted(directory.glob("*.xml"))
        ),
    )
    counts = Counter(placement.basis for placement in placements)
    return f"{table}: {len(placements)} entries, " + ", ".join(
        f"{count} {basis}" for basis, count in counts.most_common()
    )
