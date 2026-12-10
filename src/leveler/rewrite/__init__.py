"""The rewrite loop: a book's chapters, section by section, rewritten to the learner's level.

sections.py    chapter -> sections of about 800 eojeol at paragraph breaks
difficulty.py  expected taps of a section and the budget (band, dense windows)
library.py     books, names list and learner model, through the reader
prompts.py     every prompt and reply schema
roles.py       the model of each role; every call made and logged
questions.py   fact checks and the held-out quiz: written, filtered, answered
loop.py        one section: draft, checks, repairs, the best attempt
run.py         a run: sections in order, run directory, the rewritten book
providers.py   anthropic / openai-compatible / fake behind one interface
cli.py         `leveler rewrite sections|run`
"""
