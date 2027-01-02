"""Made-up chapter quizzes stored as the preparation stores them."""

from pathlib import Path
from types import SimpleNamespace

from leveler.rewrite.chapter_quiz import ChapterQuiz, store_chapter_quiz
from leveler.rewrite.questions import FilteredQuiz, OptionRepair, Question
from leveler.rewrite.roles import DEFAULT_ROLES
from leveler.rewrite.sections import book_chapters


def store_quiz(source: Path, chapter: int, answers: str = "CA") -> None:
    """The quiz of `chapter` of the book at `source`: a question for each letter of `answers`,
    which is its right option."""
    questions = [
        Question(f"question {number}?", tuple("vwxyz"), answer, (1,))
        for number, answer in enumerate(answers)
    ]
    repair = OptionRepair(questions, questions, [], [], [])
    quiz = ChapterQuiz(questions, FilteredQuiz([], {}), repair, [], 0.0)
    paragraphs = book_chapters(source)[chapter].paragraphs
    calls = SimpleNamespace(roles=DEFAULT_ROLES)
    store_chapter_quiz(source.parent, chapter, paragraphs, quiz, calls, "a commit")
