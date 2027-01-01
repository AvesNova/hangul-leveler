"""The learner fits that study blocks chose with, kept so that a block can be replayed after the
model was fitted again. A fit is kept once, under its fingerprint, in the cache folder: its
parameters, the evidence it was fitted on and the text read, without the dictionary."""

from __future__ import annotations

import pickle
import re
import zlib
from pathlib import Path

from leveler.learner.current_strength import StrengthLearner
from leveler.learner.features import LexicalDesign, WordFeatureSource


class LearnerFits:
    def __init__(self, cache_dir: Path) -> None:
        self.directory = cache_dir / "study" / "fits"

    def path(self, fingerprint: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]+", fingerprint):
            raise ValueError(f"not a fingerprint: {fingerprint!r}")
        return self.directory / f"{fingerprint}.pickle.zlib"

    def keep(self, learner: StrengthLearner) -> None:
        path = self.path(learner.fingerprint)
        if path.is_file():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        parts = (
            learner.fit,
            learner.evidence,
            list(learner.rows),
            learner.books,
            learner.reading_count,
            learner.quiz_count,
            learner.read,
            learner.fingerprint,
        )
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(zlib.compress(pickle.dumps(parts)))
        temporary.replace(path)

    def load(self, fingerprint: str, source: WordFeatureSource) -> StrengthLearner | None:
        """The fit kept under `fingerprint`, None if there is none. `source`: the word facts and the
        lexicon, which the fingerprint covers. Raises ValueError for a fit of a model with other
        parameters than the one built now (its repeat terms: `RepeatCurve`)."""
        path = self.path(fingerprint)
        if not path.is_file():
            return None
        fit, evidence, words, *rest = pickle.loads(zlib.decompress(path.read_bytes()))
        design = LexicalDesign(source, words)
        kept, built = len(fit.coefficients), design.transform(words[:1]).shape[1]
        if kept != built:
            raise ValueError(
                f"the kept fit {fingerprint} is of another version of the learner model: it has "
                f"{kept} lexical coefficients, this version's design has {built}"
            )
        return StrengthLearner(design, fit, evidence, words, *rest)
