"""What the reader shows once the glossary is applied (docs/glossary.md 3.2 to 3.4): the ONE
implementation behind the glossary's reader line, the app's chapter view and the evidence
re-resolution of stored pages.

`shown_units` resolves a block of text with the terms that apply up to its step as the names (a
term that is no dictionary word from its first use in the text, any other from the step that
listed it: `GlossaryRun.applies_from`; the Resolver also applies the join rule), then applies
the ambiguity and words passes' decisions for the sentences of the text (the ambiguity pass's
first within a sentence), each to its written word in that sentence only:

- a term that is also a word, decided `word` (ambiguity pass): the term's written word is
  analysed as ordinary text (a term decided `term`, or not answered, stays a name);
- wrong_reading (either pass), slang, dialect: the shown lemma becomes the model's lemma (with
  its gloss);
- typo: the lemmas of the correct spelling, resolved on its own, are shown;
- missed_name: the name is shown as a name (with its gloss: an invented term).

A corrected unit is resolved in the lexicon again, so it carries an entry and a rank for scoring
wherever its lemma is in the lexicon. Content units are tappable words; a unit that is a term is a
name, or an invented term with its gloss; a name that is also a word is flagged `homograph`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

from leveler.books.annotation.steps import (
    DEFAULT_STEP_CHARACTERS,
    TITLE_BLOCK,
    Step,
    book_steps,
    text_sentence_spans,
    written_words,
)
from leveler.books.glossary.decisions import (
    USE_WORD,
    Decisions,
    TermDecision,
    WordFix,
    sentence_key,
)
from leveler.books.glossary.occurrences import resolver_with_terms, unmatched_words
from leveler.books.glossary.store import RunStore, active_list, glossary_dir
from leveler.books.glossary.terms import KIND_INVENTED, KIND_NAME, Term, TermList
from leveler.text import tags
from leveler.text.analyser import Candidate, Morph, Unit
from leveler.text.lexicon.table import Resolved
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

KIND_CONTENT = "content"
_CORRECTING = ("wrong_reading", "slang", "dialect")


@dataclass(frozen=True)
class ShownUnit:
    """A resolved unit of a text with its span (character offsets into the text)."""

    start: int
    end: int
    resolved: Resolved
    gloss: str | None = None  # an invented term, or a corrected word the dictionary lacks
    homograph: bool = False  # a term that is also a dictionary word

    @property
    def term(self) -> str | None:
        """The name or invented term, as written without particles; None for other units."""
        unit = self.resolved.unit
        return normalise(unit.morphs[0].form) if unit.category == tags.PROPER else None


class ChapterBeyondList(LookupError):
    """A chapter was asked for that the book's active list is not accepted through, or a scored
    block that has no step: there is no list to read it with, and none is assumed."""


@dataclass(eq=False)  # compared by identity: a reloaded run is a new glossary (cache keys)
class GlossaryRun:
    """A book's active glossary run: the term list, the ambiguity and words passes' decisions
    (the ambiguity pass's first within a sentence) and where each
    reader block lies in the run's steps."""

    terms: TermList
    decisions: Decisions = field(default_factory=Decisions)
    step_of_block: dict[tuple[int, int], int] = field(default_factory=dict)  # (chapter, block)
    step_of_text: dict[str, int] = field(default_factory=dict)  # block text, first step with it
    first_use: dict[str, int] = field(default_factory=dict)  # term -> first step whose text has it
    # The last chapter (0-based) the list is accepted through (`store.ActiveList`). None: a view
    # that holds only blocks already checked against it (a retold book's, `rewrite_view.py`).
    accepted_through_chapter: int | None = None
    _unmatched: dict = field(default_factory=dict)  # lexicon id -> unmatched_words function
    _applies_from: dict = field(default_factory=dict)  # lexicon id -> {term: step}

    def applies_from(self, base: Resolver) -> Callable[[Term], int]:
        """The step from which a term is read as a name. A term that is also a dictionary word
        (`Lexicon.is_word`: 하늘, 별) applies from the step the model listed it in: before that
        its occurrences may be the ordinary word. Any other term applies from the first step
        whose text holds it, when that is earlier: the model often lists a term chapters after
        its first use, and a string that is no word is the same term wherever it stands."""
        steps = self._applies_from.get(id(base.lexicon))
        if steps is None:
            steps = self._applies_from[id(base.lexicon)] = {
                entry.term: entry.step
                if base.lexicon.is_word(entry.term)
                else min(entry.step, self.first_use.get(entry.term, entry.step))
                for entry in self.terms
            }
        return lambda entry: steps[entry.term]

    def names(self, base: Resolver, step: int | None) -> frozenset[str]:
        """The terms read as names up to `step` (`TermList.term_set`, each from the step
        `applies_from` gives), a title's unmatched words found with `base`'s lexicon (cached:
        titles are resolved once per lexicon)."""
        unmatched = self._unmatched.setdefault(id(base.lexicon), unmatched_words(base))
        return self.terms.term_set(unmatched, step, self.applies_from(base))

    def invented(self, base: Resolver, step: int | None) -> frozenset[str]:
        """The invented terms that apply up to `step` (`TermList.invented_set`)."""
        return self.terms.invented_set(step, self.applies_from(base))

    def check_chapter(self, chapter: int) -> None:
        """Raise `ChapterBeyondList` when the list is not accepted through chapter `chapter`."""
        through = self.accepted_through_chapter
        if through is not None and chapter > through:
            raise ChapterBeyondList(
                f"chapter {chapter} is beyond the book's term list, which is accepted through "
                f"chapter {through}"
            )

    def step_of_scored_block(self, chapter: int, block: int) -> int:
        """The step of scored block `block` of chapter `chapter`, as the reader numbers them.
        Raises `ChapterBeyondList` beyond the accepted chapters and for a block with no step."""
        self.check_chapter(chapter)
        step = self.step_of_block.get((chapter, block))
        if step is None:
            raise ChapterBeyondList(f"block {block} of chapter {chapter} is in no step of the list")
        return step

    def last_step_through_chapter(self, chapter: int) -> int:
        """The last step holding a block of chapter `chapter` or an earlier one (0 before any):
        the terms up to it are those listed by the end of that chapter. Raises
        `ChapterBeyondList` beyond the accepted chapters."""
        self.check_chapter(chapter)
        return max(
            (step for (other, _), step in self.step_of_block.items() if other <= chapter),
            default=0,
        )

    @classmethod
    def load(cls, book_path: Path) -> GlossaryRun | None:
        """The book's active run, or None without one (or before its first terms step)."""
        directory = glossary_dir(book_path)
        active = active_list(directory)
        store = RunStore(directory / active.run_id) if active else None
        if store is None or not store.terms_path.is_file():
            return None
        characters = store.run().get("settings", {}).get("step_characters")
        steps = book_steps(
            normalise(book_path.read_text(encoding="utf-8")), characters or DEFAULT_STEP_CHARACTERS
        )
        loaded = cls(
            store.terms(),
            Decisions.from_records(store.ambiguity_records(), store.word_records()),
            accepted_through_chapter=active.through_chapter,
        )
        for step in steps:
            for piece in step.pieces:
                if piece.block != TITLE_BLOCK:
                    loaded.step_of_block.setdefault((step.chapter, piece.block), step.number)
                    loaded.step_of_text.setdefault(piece.text, step.number)
        loaded.first_use = first_use_steps(loaded.terms, steps)
        return loaded


def first_use_steps(terms: TermList, steps: Iterable[Step]) -> dict[str, int]:
    """For each term found in the text, the number of the first step that holds it at the start
    of a word (not after a letter or digit), the longest term at a place taking it. A plain
    search of the text: it only opens the gate for a term (`GlossaryRun.applies_from`); whether
    a written word is the term is still decided by the names mechanism (`occurrences`)."""
    longest_first = sorted((entry.term for entry in terms), key=len, reverse=True)
    if not longest_first:
        return {}
    pattern = re.compile(
        r"(?<![0-9A-Za-z\uac00-\ud7a3])(?:" + "|".join(map(re.escape, longest_first)) + ")"
    )
    first: dict[str, int] = {}
    for step in steps:
        for match in pattern.finditer(step.text):
            first.setdefault(match.group(0), step.number)
    return first


@dataclass(frozen=True)
class ReaderUnit:
    start: int  # step-text offsets (a term: the term itself, without suffix)
    end: int
    lemma: str  # the dictionary form; the term itself for a name or invented term
    kind: str  # content, name or invented
    gloss: str | None = None
    homograph: bool = False
    resolved: Resolved | None = None


def shown_units(
    text: str, base: Resolver, glossary: GlossaryRun | None = None, step: int | None = None
) -> list[ShownUnit]:
    """Every unit of `text` as the reader shows it at step `step` (None: all terms listed).
    Without a glossary: the plain Resolver output of `base`, joins included."""
    text = normalise(text)
    if glossary is None:
        return [_shown(r, base, None) for r in base.resolve(text, prefer_longest=True)]
    resolver = resolver_with_terms(base, glossary.names(base, step), glossary.invented(base, step))
    units = [
        _shown(r, resolver, glossary.terms) for r in resolver.resolve(text, prefer_longest=True)
    ]
    if not glossary.decisions:
        return units
    for start, end in text_sentence_spans(text):
        key = sentence_key(text[start:end])
        for decision in glossary.decisions.terms.get(key, ()):
            if decision.use == USE_WORD:
                units = _as_ordinary_text(units, text, resolver, decision, start, end)
        for fix in glossary.decisions.words.get(key, ()):
            units = _apply_fix(units, text, resolver, fix, start, end)
    return units


def _span(resolved: Resolved) -> tuple[int, int]:
    morphs = resolved.unit.morphs
    return min(m.start for m in morphs), max(m.end for m in morphs)


def _shown(resolved: Resolved, resolver: Resolver, terms: TermList | None) -> ShownUnit:
    start, end = _span(resolved)
    shown = ShownUnit(start, end, resolved)
    form = shown.term
    if form is None or terms is None or form not in terms:
        return shown
    entry = terms[form]
    gloss = entry.gloss if entry.kind == KIND_INVENTED else None
    return replace(shown, gloss=gloss, homograph=resolver.lexicon.is_word(form))


def _moved(resolved: Resolved, offset: int) -> Resolved:
    morphs = tuple(
        Morph(m.form, m.tag, m.start + offset, m.end + offset) for m in resolved.unit.morphs
    )
    return replace(resolved, unit=replace(resolved.unit, morphs=morphs))


def _replace(units: list[ShownUnit], start: int, end: int, new: list[ShownUnit]) -> list[ShownUnit]:
    """`units` without those overlapping [start, end), and `new` in their place."""
    kept = [unit for unit in units if not (unit.start < end and unit.end > start)]
    return sorted([*kept, *new], key=lambda unit: unit.start)


def _as_ordinary_text(
    units: list[ShownUnit],
    text: str,
    resolver: Resolver,
    decision: TermDecision,
    start: int,
    end: int,
) -> list[ShownUnit]:
    """The flagged unit of `decision.term` in each written word `decision.word` of the sentence
    [start, end) analysed as ordinary text: from the term to the end of the word, resolved with
    the term no longer a name. The term's other words in the sentence stay names."""
    ordinary = resolver_with_terms(
        resolver, resolver.names - {decision.term}, resolver.after_digits - {decision.term}
    )
    for word_start, word_end, word in written_words(text[start:end]):
        if word != decision.word:
            continue
        word_start, word_end = word_start + start, word_end + start
        flagged = [
            u
            for u in units
            if u.homograph and u.term == decision.term and word_start <= u.start < word_end
        ]
        for unit in flagged:
            found = [
                _shown(_moved(r, unit.start), ordinary, None)
                for r in ordinary.resolve(text[unit.start : word_end], prefer_longest=True)
            ]
            units = _replace(units, unit.start, word_end, found)
    return units


def _apply_fix(
    units: list[ShownUnit], text: str, resolver: Resolver, fix: WordFix, start: int, end: int
) -> list[ShownUnit]:
    """The fix for every written word of the sentence [start, end) that is `fix.word`."""
    for word_start, word_end, word in written_words(text[start:end]):
        word_start, word_end = word_start + start, word_end + start
        if word != fix.word:
            continue
        touched = [u for u in units if u.start < word_end and u.end > word_start]
        if any(u.resolved.unit.category == tags.PROPER for u in touched):
            continue  # a name stays a name
        content = [u for u in touched if u.resolved.unit.category == tags.CONTENT]
        region = (content[0].start, content[-1].end) if content else (word_start, word_end)
        morphs = tuple(m for u in content for m in u.resolved.unit.morphs) or (
            Morph(word, "NNG", word_start, word_end),
        )
        if fix.problem == "missed_name":
            new = _name_unit(fix, word, word_start, resolver, touched)
        elif fix.problem == "typo":
            new = _spelled_units(fix, region, resolver)
        elif fix.problem in _CORRECTING and fix.lemma:
            new = [_relemmed(fix, region, morphs, content, resolver)]
        else:
            continue
        if new:
            units = _replace(units, min(u.start for u in new), max(u.end for u in new), new)
    return units


def _relemmed(
    fix: WordFix, region: tuple[int, int], morphs: tuple[Morph, ...], content, resolver: Resolver
) -> ShownUnit:
    """One unit over the word's content units, shown as the model's lemma."""
    pos = content[0].resolved.unit.pos if content else tags.NOUN
    if fix.lemma.endswith("다") and len(fix.lemma) > 1:
        pos = tags.PRED
    unit = Unit(morphs, tags.CONTENT, (Candidate(fix.lemma, pos),), 0)
    return ShownUnit(
        *region, resolver.lexicon.resolve(unit, prefer_longest=True), fix.gloss or None
    )


def _spelled_units(fix: WordFix, region: tuple[int, int], resolver: Resolver) -> list[ShownUnit]:
    """The content units of the correct spelling, resolved on its own, spread over the region."""
    spelled = [
        r for r in resolver.resolve(fix.spelling, prefer_longest=True)
        if r.unit.category == tags.CONTENT
    ]  # fmt: skip
    start, end = region
    shown = []
    for index, resolved in enumerate(spelled):
        first = start + (end - start) * index // len(spelled)
        last = start + (end - start) * (index + 1) // len(spelled)
        if last > first:
            morph = resolved.unit.morphs[0]
            unit = replace(resolved.unit, morphs=(Morph(morph.form, morph.tag, first, last),))
            shown.append(ShownUnit(first, last, replace(resolved, unit=unit)))
    return shown


def _name_unit(
    fix: WordFix, word: str, word_start: int, resolver: Resolver, touched: list[ShownUnit]
) -> list[ShownUnit]:
    """The missed name, found inside its written word, as a name unit."""
    found = word.find(fix.lemma) if fix.lemma else -1
    if found < 0:
        return []
    start = word_start + found
    end = start + len(fix.lemma)
    morph = Morph(fix.lemma, "NNP", start, end)
    unit = Unit((morph,), tags.PROPER, (Candidate(fix.lemma, tags.PROPN),), 0)
    return [ShownUnit(start, end, resolver.lexicon.resolve(unit), fix.gloss or None)]


def reader_step(step: Step, glossary: GlossaryRun, base: Resolver) -> list[ReaderUnit]:
    """The step's content units and terms as the reader shows them at this step (terms listed
    up to and including it, the ambiguity and words passes' decisions applied)."""
    shown = []
    for piece, offset in zip(step.pieces, step.piece_offsets(), strict=True):
        for unit in shown_units(piece.text, base, glossary, step.number):
            form = unit.term
            if form is not None:
                morph = unit.resolved.unit.morphs[0]
                kind = KIND_INVENTED if unit.gloss else KIND_NAME
                start, end, lemma = morph.start, morph.end, form
            elif unit.resolved.unit.category == tags.CONTENT:
                kind, (start, end), lemma = (
                    KIND_CONTENT,
                    (unit.start, unit.end),
                    unit.resolved.lemma,
                )
            else:
                continue
            shown.append(
                ReaderUnit(
                    offset + start,
                    offset + end,
                    lemma,
                    kind,
                    unit.gloss,
                    unit.homograph,
                    unit.resolved,
                )  # fmt: skip
            )
    return shown
