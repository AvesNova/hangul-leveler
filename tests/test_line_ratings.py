"""Sentences one to a line, each rated for the reader (rewrite/line_ratings.py)."""

import numpy as np

from leveler.rewrite.difficulty import Difficulty, WordTap
from leveler.rewrite.line_ratings import rated_lines, sentences

SOURCE = ["난해한 낱말이 있었다. 쉬운 말도 있었다.", "“난해한 말이야.” 그가 말했다."]


class Scorer:
    """Every use of 난해한 is one expected tap; nothing else costs anything."""

    def difficulty(self, paragraphs, before):
        words, taps, starts = [], [], []
        for number, paragraph in enumerate(paragraphs):
            starts.append(len(taps))
            for eojeol in paragraph.split():
                tap = 1.0 if "난해한" in eojeol else 0.0
                words.append(WordTap(number, len(taps), eojeol, eojeol.strip("“”."), tap, tap))
                taps.append(tap)
        return Difficulty(list(paragraphs), starts, np.array(taps), words)


def test_lines_are_rated_by_their_taps_outside_the_keep_words():
    lines = [sentences(paragraph) for paragraph in SOURCE]
    view = rated_lines(Scorer(), lines, frozenset(), True, ())
    assert view.splitlines()[0] == "1 MUCH TOO HARD: 난해한 낱말이 있었다."
    assert view.splitlines()[1] == "2 EASY: 쉬운 말도 있었다."
    assert "\n\n3 MUCH TOO HARD: “난해한 말이야.”\n4 EASY: 그가 말했다." in view
    kept = rated_lines(Scorer(), lines, frozenset({"난해한"}), False, ())
    assert kept.splitlines()[0] == "EASY: 난해한 낱말이 있었다."


def test_a_closing_quote_stays_with_its_sentence():
    assert sentences(SOURCE[1]) == ["“난해한 말이야.”", "그가 말했다."]
