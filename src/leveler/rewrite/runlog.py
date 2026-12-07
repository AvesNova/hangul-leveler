"""One run = one directory:

  config.json      everything needed to reproduce or compare the run
  attempts.jsonl   one line per model call (append-only)
  chunks.jsonl     one line per finished chunk: the chosen attempt (append-only)
  output.txt       the assembled rewrite (rewritten each time a chunk finishes;
                   chunks not done yet appear as their source text)

Resuming: a chunk is done when it has a line in chunks.jsonl. Attempts of a
chunk that was interrupted stay in attempts.jsonl (they were paid for) and the
chunk is redone.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

# config keys that must match to resume a run in the same directory
RESUME_KEYS = (
    "learner_fingerprint",
    "file_sha256",
    "chunking",
    "known_model",
    "condition",
    "provider",
    "model",
    "criteria",
    "rounds",
    "samples",
    "teach",
    "keep",
    "prompt_version",
)


def default_run_dir(base: Path, label: str | None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^\w.-]+", "-", label).strip("-") if label else ""
    return base / (f"{stamp}-{slug}" if slug else stamp)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


class RunLog:
    def __init__(self, directory: Path):
        self.dir = Path(directory)

    @property
    def config_path(self) -> Path:
        return self.dir / "config.json"

    def config(self) -> dict:
        return json.loads(self.config_path.read_text(encoding="utf-8"))

    def start(self, config: dict) -> None:
        """Create the directory and config.json, or check that an existing run
        is compatible with `config` (then it is resumed)."""
        if self.config_path.exists():
            old = self.config()
            diff = [k for k in RESUME_KEYS if old.get(k) != config.get(k)]
            if diff:
                raise SystemExit(
                    f"{self.dir} holds a run with different {', '.join(diff)}; "
                    "use a new --run-dir or --label"
                )
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def _append(self, name: str, record: dict) -> None:
        with open(self.dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_attempt(self, record: dict) -> None:
        self._append("attempts.jsonl", record)

    def log_chunk(self, record: dict) -> None:
        self._append("chunks.jsonl", record)

    def attempts(self) -> list[dict]:
        return _read_jsonl(self.dir / "attempts.jsonl")

    def chunks(self) -> dict[str, dict]:
        """chunk id -> its final record (the last one wins)."""
        return {r["chunk_id"]: r for r in _read_jsonl(self.dir / "chunks.jsonl")}

    def write_output(self, texts: list[str], separator: str) -> None:
        (self.dir / "output.txt").write_text(separator.join(texts) + "\n", encoding="utf-8")
