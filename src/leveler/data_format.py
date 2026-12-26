"""The version of the private data's stored formats, and the check that code and data agree.

The private repository holds a file `FORMAT_VERSION` (one integer and a newline). The code keeps
no readers for old formats, so it refuses to touch data of another version (see README,
"Changing a stored format").
"""

from __future__ import annotations

from pathlib import Path

DATA_FORMAT_VERSION = 10
FORMAT_VERSION_FILE = "FORMAT_VERSION"


class DataFormatMismatch(Exception):
    """The private data's format version is missing, unreadable or not the one the code expects."""


def check_data_format(private_repo: Path) -> None:
    """Raise `DataFormatMismatch` unless `private_repo` holds exactly `DATA_FORMAT_VERSION`."""
    path = private_repo / FORMAT_VERSION_FILE
    if not path.is_file():
        raise DataFormatMismatch(
            f"{path} is missing: this code expects data format version {DATA_FORMAT_VERSION}"
        )
    content = path.read_text(encoding="utf-8").strip()
    try:
        data_version = int(content)
    except ValueError:
        raise DataFormatMismatch(
            f"{path} must hold a single integer, but holds {content!r}: this code expects "
            f"data format version {DATA_FORMAT_VERSION}"
        ) from None
    if data_version < DATA_FORMAT_VERSION:
        raise DataFormatMismatch(
            f"the data in {private_repo} is format version {data_version} but this code expects "
            f"{DATA_FORMAT_VERSION}: the data is older than the code and must be migrated "
            f"(see README, 'Changing a stored format')"
        )
    if data_version > DATA_FORMAT_VERSION:
        raise DataFormatMismatch(
            f"the data in {private_repo} is format version {data_version} but this code expects "
            f"{DATA_FORMAT_VERSION}: this code is older than the data, update the code"
        )


def check_data_format_or_exit(private_repo: Path) -> None:
    """`check_data_format` for command-line tools: a mismatch ends the process with its message."""
    try:
        check_data_format(private_repo)
    except DataFormatMismatch as error:
        raise SystemExit(str(error)) from None
