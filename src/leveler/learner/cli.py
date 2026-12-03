"""`leveler learner crossval`. Registered from leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
from pathlib import Path

from leveler.learner.current import DEFAULT_CACHE_DIR, DEFAULT_FACTS
from leveler.learner.observations import observation_log_path
from leveler.paths import DATA_DIR


def _load(args: argparse.Namespace):
    from leveler import cli as base
    from leveler.learner import dictionary_model
    from leveler.learner.features import WordFeatureSource
    from leveler.learner.observations import general_observations, read_observations

    lexicon = base.load_lexicon(args.lexicon)
    source = WordFeatureSource(lexicon, dictionary_model.load_facts(args.facts))
    return general_observations(read_observations(args.observations)), source


def _crossval(args: argparse.Namespace) -> None:
    from leveler.learner import dictionary_model

    observations, source = _load(args)
    print(dictionary_model.format_report(observations, source, args.repetitions, args.seed))


def _fit(args: argparse.Namespace) -> None:
    from leveler import cli as base
    from leveler.learner import report
    from leveler.learner.model import estimate_known_words, top_population

    lexicon = base.load_lexicon(args.lexicon)
    model, _ = base._learner_model(args, lexicon)
    estimate = estimate_known_words(
        model, top_population(model.source), args.bootstrap, seed=args.seed
    )
    print(report.format_fit(model, estimate))


def _compare(args: argparse.Namespace) -> None:
    from leveler.learner import report
    from leveler.learner.latent import build_latent_data

    observations, source = _load(args)
    data = build_latent_data(observations, source)
    print(report.format_validation(data, args.repetitions, args.seed))


def model_arguments(p: argparse.ArgumentParser) -> None:
    """The inputs of the current learner model, for every command that needs P(known)."""
    p.add_argument("--observations", type=Path, default=observation_log_path())
    p.add_argument("--facts", type=Path, default=DEFAULT_FACTS, help="KRDict lemma facts JSON")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help=argparse.SUPPRESS)


def add_parser(sub: argparse._SubParsersAction) -> None:
    learner = sub.add_parser("learner", help="The learner model")
    learner_sub = learner.add_subparsers(dest="learner_command", required=True, metavar="<action>")

    def arguments(p: argparse.ArgumentParser) -> None:
        model_arguments(p)
        p.add_argument("--lexicon", type=Path, default=DATA_DIR / "lexicon.csv")
        p.add_argument("--seed", type=int, default=0)

    p = learner_sub.add_parser(
        "crossval",
        help="Does the dictionary-feature model beat frequency alone? (cross-validation)",
    )
    arguments(p)
    p.add_argument("--repetitions", type=int, default=20)
    p.set_defaults(handler=_crossval)

    p = learner_sub.add_parser("fit", help="The current learner model: estimate of known words")
    arguments(p)
    p.add_argument("--bootstrap", type=int, default=50, help="Bootstrap repetitions for the range")
    p.set_defaults(handler=_fit)

    p = learner_sub.add_parser(
        "compare", help="Held-out comparison of latent-model variants, and calibration"
    )
    arguments(p)
    p.add_argument("--repetitions", type=int, default=5)
    p.set_defaults(handler=_compare)
