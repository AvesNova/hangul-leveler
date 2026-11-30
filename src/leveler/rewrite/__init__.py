"""Rewrite pipeline v0: ask an LLM to rewrite a text chunk by chunk, check every
attempt with the scorer, and log everything so prompting conditions and model
tiers can be compared.

  chunking.py   text -> chunks at paragraph boundaries
  plan.py       per-chunk plan from the scorer (unknown words, names, baseline)
  prompts.py    every prompt the pipeline sends, in one place
  check.py      deterministic acceptance check and the ranking score
  providers.py  anthropic / openai-compatible / fake behind one interface
  pipeline.py   the conditions (level-only, plan, feedback, best-of-n)
  runlog.py     run directory: config.json, attempts.jsonl, chunks.jsonl, output.txt
  report.py     summarise and compare runs
  cli.py        `leveler rewrite plan|run|report`
"""
