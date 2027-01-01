"""The tests read no private data, whatever the checkout holds (`committed_data.py`)."""

import subprocess
import sys

from committed_data import COMMITTED_SOURCES, DATA_FOLDER
from leveler.app.settings import AppSettings
from leveler.paths import DATA_DIR


def test_the_default_data_folder_holds_no_private_data():
    assert DATA_DIR == DATA_FOLDER
    assert [path.name for path in (DATA_DIR / "sources").iterdir()] == [
        source.split("/")[1] for source in COMMITTED_SOURCES
    ]
    assert not (DATA_DIR / "external").exists()
    settings = AppSettings()
    for path in (settings.private_repo, settings.data_dir, settings.facts, settings.cache_dir):
        assert path.is_relative_to(DATA_FOLDER)


def test_a_command_started_as_a_process_gets_the_same_folder():
    shown = "from leveler.paths import DATA_DIR; print(DATA_DIR)"
    run = subprocess.run([sys.executable, "-c", shown], capture_output=True, text=True, check=True)
    assert run.stdout.strip() == str(DATA_FOLDER)
