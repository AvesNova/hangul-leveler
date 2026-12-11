"""Names masked for the closed-book quiz filter (invented questions)."""

from leveler.rewrite.masking import capitalised_names, mask_names
from leveler.rewrite.questions import Question


def question(text, *options):
    return Question(text, tuple(options), "A", (1,))


def test_names_are_masked_consistently_with_plural_and_possessive_endings():
    quiz = [
        question("Why did Mira Sol visit the Tobbins?", "Mira's aunt was ill", "A Tobbin called"),
        question("What did 미라 give Sol?", "Sol's book", "Miracle water"),
    ]
    masked, masks = mask_names(quiz, ["Mira Sol", "Mira", "Sol", "Tobbin", "미라"])
    assert masks == {
        "Mira Sol": "Orvel",
        "Tobbin": "Semra",
        "Mira": "Dukan",
        "Sol": "Filo",
        "미라": "Marrek",
    }
    assert masked[0].question == "Why did Orvel visit the Semras?"
    assert masked[0].options == ("Dukan's aunt was ill", "A Semra called")
    assert masked[1].question == "What did Marrek give Filo?"
    # a name inside a longer word is left alone
    assert masked[1].options == ("Filo's book", "Miracle water")


def test_names_are_guessed_from_capitalised_words_for_older_runs():
    quiz = [
        question("Why did Mira Sol leave?", "The Tobbins came", "According to Mira's note"),
        question("How old was Tobbin?", "Nine", "Ten"),
    ]
    assert capitalised_names(quiz) == ["Mira Sol", "Mira", "Tobbin"]
