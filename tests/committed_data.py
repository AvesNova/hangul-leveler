"""The default data folder of the tests, set by importing this module before anything of `leveler`.

`leveler.paths` takes the folder from LEVELER_DATA_DIR when it is first imported. Here it becomes a
folder of this test process that holds the committed sources alone, so a test never reads the
private data of the checkout it runs in, nor writes among its caches. Processes that a test
starts get the same folder.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

COMMITTED_SOURCES = ("sources/topik_words.csv",)

if "leveler.paths" in sys.modules:
    raise RuntimeError("leveler was imported before its data folder was set for the tests")

_folder = tempfile.TemporaryDirectory(prefix="leveler-tests-data-")  # removed when the process ends
DATA_FOLDER = Path(_folder.name)
for _name in COMMITTED_SOURCES:
    (DATA_FOLDER / _name).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "data" / _name, DATA_FOLDER / _name)
os.environ["LEVELER_DATA_DIR"] = str(DATA_FOLDER)
