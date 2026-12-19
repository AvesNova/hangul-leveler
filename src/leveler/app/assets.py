"""The version of the app's own pages: one short hash over its scripts, styles and templates.

Every page names its scripts and styles by an address that carries this version, so a browser
can never reuse an older copy (a phone kept old scripts in memory across page loads, whatever
the cache headers said), and a page left open learns from `/app-version` that it is out of
date and reloads itself. The files are read from disk on every request, so the version follows
them as soon as they change. The commit the server started from is part of it, so a page left
open also reloads after a restart on new code, and its version line is the server's.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from leveler.app.code_version import STARTED_FROM

PACKAGE_DIR = Path(__file__).parent
STATIC_DIR = PACKAGE_DIR / "static"
TEMPLATE_DIR = PACKAGE_DIR / "templates"
VERSION_LENGTH = 12  # hexadecimal characters of the hash kept


def versioned_files() -> list[Path]:
    """The scripts, styles and templates a page is made of, in a fixed order."""
    files = [path for path in STATIC_DIR.iterdir() if path.suffix in {".js", ".css"}]
    files += TEMPLATE_DIR.glob("*.html")
    return sorted(files)


def asset_version() -> str:
    """A hash of the names, sizes and change times of `versioned_files()`, and of the commit
    the server started from."""
    digest = hashlib.sha256(STARTED_FROM.short_hash.encode())
    for path in versioned_files():
        status = path.stat()
        digest.update(f"{path.name}:{status.st_size}:{status.st_mtime_ns};".encode())
    return digest.hexdigest()[:VERSION_LENGTH]


def asset_url(name: str) -> str:
    """The address of the static file `name` at the current version."""
    return f"/static/{name}?v={asset_version()}"


def import_map() -> str:
    """The JSON of an import map that sends every script's plain address, as the scripts
    import each other by, to its address at the current version."""
    version = asset_version()
    scripts = sorted(path.name for path in STATIC_DIR.glob("*.js"))
    imports = {f"/static/{name}": f"/static/{name}?v={version}" for name in scripts}
    return json.dumps({"imports": imports})
