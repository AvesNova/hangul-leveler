"""Adaptive yes/no vocabulary test.

model.py     P(know | rank) = sigmoid(a * (theta - ln rank)), MAP fit, summaries
bank.py      which lexicon words are testable, their glosses, the pseudoword pool
pseudo.py    make and validate pseudowords (one jamo/syllable changed)
session.py   item selection and one test session (append-only JSONL log)
storage.py   read all session logs back: merged fit + directly observed words
server.py    the local web app (standard library http.server)
simulate.py  the same procedure against synthetic learners
"""
