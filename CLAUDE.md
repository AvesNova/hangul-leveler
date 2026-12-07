# hangul-leveler: notes for coding agents

Rewrites Korean books to one learner's level so they can be read with enjoyment, and measures that
learner's vocabulary. The owner is learning the ML/LLM side through this project: explain methods,
don't just report results.

## Working with the owner

- In a conversation with the owner, read `data/external/notes/working-with-owner.md` if present.
- Before building anything non-trivial, propose the approach, the alternatives and their trade-offs,
  and a recommendation; wait for agreement.
- After building, explain the method (key code, the maths, assumptions and how they could be wrong),
  not only the outcome.
- Name things clearly in discussion too (e.g. "the dictionary-feature model", not "model B").

## Code style

- Full, descriptive names for functions, variables and modules. No hidden abbreviations
  (`frequency_rank`, not `fr` or `rk`); well-known ones are fine (`cos`, `id`, `url`, `json`).
- Comments where they add something a reader can't see from the code: why, units, assumptions,
  references. No essays. Needing many inline comments usually means the code should be simpler.
- Short docstrings on public functions and modules saying what they do and what they assume.
- Small, readable modules over clever ones. Type hints on public functions.
- Older code may not follow this yet; follow it in new code and when touching old code.
- No backwards compatibility: replace and delete old code (no shims, deprecations or parallel
  versions); reuse one implementation everywhere. Old data is converted once, not read forever.

## Tooling

- Python >= 3.12, managed with **uv** (`uv sync`, `uv run ...`, `uv run --with <package>` for
  one-off tools). No venv/conda instructions.
- `uv run ruff check . && uv run ruff format --check .` and `uv run pytest -q` must pass.
- Tests use committed data only; they must pass without `data/external/`.
- Branch names are short and say what the work is (`m2-learner-model`, `fix-quiz-viewport`),
  not generated names.
- `main` is always clean, working and pushed. Work on a short-lived branch (WIP commits fine),
  then land it on `main` as one squashed commit with a descriptive message; delete the branch.
- Push every commit right away (the laptop is the only other copy).
- No `Co-Authored-By` or other AI attribution trailers in commits or PR descriptions; the README
  states once that the project is built with AI assistance.

## Architecture (agreed direction)

- One Python codebase holds all logic: text analysis, scoring, the learner model, quiz selection,
  rewriting. A FastAPI server exposes it; observations (answers, taps) are an append-only JSONL
  log in the private repo.
- The frontend is a web app for phone and laptop: server-rendered HTML with htmx, plus a small
  amount of plain JavaScript only where something must be instant or work offline (the reader).
  Never re-implement model or scoring logic in JavaScript: the server sends precomputed results.
- First deployment: the owner's laptop, reached from the phone over Tailscale.

## Data and privacy

- This repository is public. Never commit: anything from `data/external/` or derived from it
  (Kimchi Reader lists), book texts or rewrites of copyrighted books, personal test answers.
- Those live in the private repository `AvesNova/hangul-leveler-data`, checked out at
  `data/external/` (see README). Before committing, list the staged files and check none come from
  `data/external/`, `data/user/` or the private repo.
