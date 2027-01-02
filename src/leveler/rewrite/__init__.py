"""The rewrite loop: a book's chapters, section by section, rewritten to the learner's level.

breaks.py      a model rates each paragraph break as a stopping point; stored with the book
sections.py    chapter -> sections of 500-1,000 eojeol, cut at scene breaks and strong breaks
difficulty.py  expected taps of a section and the budget (band, dense windows)
library.py     books, names list and learner model, through the reader
prompts.py     every prompt and reply schema
roles.py       the default model of each role; every call made and logged
step_settings.py  the model and settings of every step as the owner set them
questions.py   fact checks and quiz questions: written, checked or filtered, answered
chapter_quiz.py  the held-out quiz of a chapter: its chain, the questions asked, its file
loop.py        one section: facts, the retelling's passes and checks, the attempt that stands
run.py         a run: sections in order, run directory, the rewritten book
providers.py   anthropic / openai-compatible / fake behind one interface
cli.py         `leveler rewrite breaks|sections|run|meanings`
"""
