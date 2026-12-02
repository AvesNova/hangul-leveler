from pathlib import Path

import pytest

from leveler.text.analyser import Analyser
from leveler.text.lexicon.table import Lexicon

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"


@pytest.fixture(scope="session")
def analyser() -> Analyser:
    return Analyser()  # loading Kiwi takes about a second; share it


@pytest.fixture(scope="session")
def lexicon_path(tmp_path_factory) -> Path:
    """A lexicon built only from files committed to the repo, so tests do not
    depend on whether the gitignored full Kimchi list is present."""
    from leveler.cli import build_lexicon

    out = tmp_path_factory.mktemp("lex") / "lexicon.csv"
    build_lexicon(
        out,
        overrides=[f"kimchi={ROOT / 'data/sources/kimchi_from_master.csv'}"],
        priority="topik,kimchi",
        only="topik,kimchi",
    )
    return out


@pytest.fixture(scope="session")
def lexicon(lexicon_path) -> Lexicon:
    return Lexicon.load(lexicon_path)
