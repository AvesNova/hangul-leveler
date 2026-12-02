"""Where the repository and its data directory are.

`REPO_ROOT` is the checkout this package was loaded from (src/leveler/paths.py is two levels
below it). `DATA_DIR` is `REPO_ROOT / "data"` unless the environment variable `LEVELER_DATA_DIR`
points elsewhere, e.g. at a data checkout outside the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("LEVELER_DATA_DIR") or REPO_ROOT / "data")
