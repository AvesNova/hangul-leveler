"""The current learner model: the one function every command calls.

Fitting takes a few seconds, so the fitted model is cached in `data/user/cache/` (gitignored). The
cache file is named by a hash of everything the fit depends on: the observations (all vocabulary
answers, general and validation), the KRDict facts file, the lexicon's fingerprint and the
model settings (`MODEL_VERSION`, bump it when the fitting code changes). Change any of them and
the next call refits. Only the answers the static model can use are fitted
(occasions.fittable_observations).

The cache is a pickle written and read by this program only; do not point it at files from
elsewhere.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import threading
from pathlib import Path

from leveler.learner.features import WordFeatureSource
from leveler.learner.model import LearnerModel
from leveler.learner.observations import Observation, observation_log_path, read_observations
from leveler.learner.strength_selection import DEFAULT_STRENGTHS
from leveler.paths import DATA_DIR
from leveler.text.lexicon.table import Lexicon

# Bump when the fitting code, its inputs or its defaults change.
# 8: answers carry their scale; four-button answers have their own class-conditional readouts.
MODEL_VERSION = 8
_FIT_LOCK = threading.Lock()  # the app asks from several threads; fit and cache once
DEFAULT_CACHE_DIR = DATA_DIR / "user" / "cache"
DEFAULT_FACTS = DATA_DIR / "external" / "glosses" / "krdict_lemma_facts.json"


class NoObservations(Exception):
    """The observation log is missing or empty, so there is nothing to fit."""


def cache_key(observations: list[Observation], facts_path: Path, lexicon: Lexicon) -> str:
    """Hash of the inputs and settings of the fit: the observations it is fitted to, the facts file,
    the lexicon and the model settings."""
    settings = {
        "model_version": MODEL_VERSION,
        "strengths": DEFAULT_STRENGTHS,
        "lexicon": (lexicon.meta or {}).get("fingerprint") or len(lexicon),
    }
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for observation in observations:
        digest.update(json.dumps(observation.to_dict(), sort_keys=True).encode())
    digest.update(hashlib.sha256(facts_path.read_bytes()).digest())
    return digest.hexdigest()[:16]


def current_model(
    lexicon: Lexicon,
    log_path: Path | None = None,
    facts_path: Path | None = None,
    cache_dir: Path | None = None,
) -> LearnerModel:
    """The learner model fitted to the observation log (cached; refitted when inputs change).

    Raises NoObservations if there is no log to fit.
    """
    log_path = log_path or observation_log_path()
    facts_path = facts_path or DEFAULT_FACTS
    cache_dir = cache_dir or DEFAULT_CACHE_DIR
    if not log_path.exists() or not facts_path.exists():
        raise NoObservations(
            f"need the observation log {log_path} and the KRDict facts {facts_path}"
        )
    observations = read_observations(log_path)
    if not observations:
        raise NoObservations(f"{log_path} has no observations")
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    source = WordFeatureSource(lexicon, facts)
    cache_file = cache_dir / f"learner_model_{cache_key(observations, facts_path, lexicon)}.pickle"
    with _FIT_LOCK:
        if cache_file.exists():
            fit, data = pickle.loads(cache_file.read_bytes())
            return LearnerModel(fit, source, data)
        print("fitting the learner model ...", file=sys.stderr)
        model = LearnerModel.fit_observations(observations, source)
        cache_dir.mkdir(parents=True, exist_ok=True)
        for old in cache_dir.glob("learner_model_*.pickle"):
            old.unlink()  # one cached fit at a time
        cache_file.write_bytes(pickle.dumps((model.fit, model.data)))
        return model
