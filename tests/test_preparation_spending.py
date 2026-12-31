"""Which piece a ledger line was paid for (preparation/spending.py)."""

import pytest

from leveler.preparation.parts import BREAKS, QUESTIONS, RECORD, TERM_LIST
from leveler.preparation.spending import ledger_piece


def test_a_ledger_line_is_counted_for_its_piece():
    sections = ["ch01-s01-aaaa", "ch01-s02-bbbb"]
    assert ledger_piece({"part": QUESTIONS, "label": "ch01-s02-bbbb/quiz"}, sections) == (
        "ch01-s02-bbbb"
    )
    # both calls of a record (its words and its grammar) name the section's number
    for call in ("words", "grammar"):
        line = {"part": RECORD, "label": f"book-rewrite/1/{call}"}
        assert ledger_piece(line, sections) == "ch01-s02-bbbb"
    assert ledger_piece({"part": BREAKS, "label": "book/3/breaks"}, sections) == 3
    # a term list's step is a piece of its run: its tries add up whatever chapter is due
    step = {"part": TERM_LIST, "label": "step-4", "log": "books/b/glossary/run-1/steps.jsonl"}
    assert ledger_piece(step, sections) == "run-1/step-4"
    logged = step | {"log": "books/b/glossary/run-1/calls/step-4.jsonl"}
    assert ledger_piece(logged, sections) == "run-1/step-4"
    recall = {"part": TERM_LIST, "label": "recall-3-ca1", "log": "books/b/glossary/run-1/x"}
    assert ledger_piece(recall, sections) is None  # counted for the book only


def test_a_record_call_of_an_unknown_kind_fails_loudly():
    with pytest.raises(ValueError, match="unknown label"):
        ledger_piece({"part": RECORD, "label": "book-rewrite/1/idioms"}, ["a", "b"])


def test_the_term_list_is_counted_as_the_step_it_goes_on_with(tmp_path):
    from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS
    from leveler.books.glossary.listing import pipeline_terms_settings
    from leveler.books.glossary.prompt import PROMPT_VERSION, SYSTEM_PROMPT
    from leveler.books.glossary.store import RunStore, glossary_dir, sha256_text
    from leveler.preparation.spending import Spending, next_term_step
    from leveler.text.names import normalise

    book = tmp_path / "books" / "story" / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text("# 첫 장\n\n민지가 학교에 갔다.\n", encoding="utf-8")
    assert next_term_step(book) is None  # no run yet: a new one, nothing spent on it
    store = RunStore(glossary_dir(book) / "run-1")
    text = sha256_text(normalise(book.read_text(encoding="utf-8")))
    made = {  # a run of the preparation's own settings and prompt
        "settings": pipeline_terms_settings(book),
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
    }
    settings = {**made["settings"], "step_characters": DEFAULT_STEP_CHARACTERS}
    store.create({"run_id": "run-1", "book_sha256": text, **made, "settings": settings})
    for step, status in ((1, "ok"), (2, "ok"), (3, "failed")):
        store.append({"step": step, "status": status, **made})
    assert next_term_step(book) == "run-1/step-3"  # the failed step is asked again
    spent = Spending(term_step="run-1/step-3")
    spent.by_piece[TERM_LIST, "run-1/step-3"] = 0.2
    assert spent.of(TERM_LIST, 5) == spent.of(TERM_LIST, 9) == 0.2  # whichever chapter is due
    passed = [spent.term_step_passed(piece) for piece in ("run-1/step-2", "run-1/step-3", None)]
    assert passed == [True, False, False] and not spent.term_step_passed("run-0/step-2")


def test_a_possibly_paid_failure_is_charged_to_its_own_piece_and_room_leaves_out_the_ledger(
    tmp_path,
):
    from leveler.preparation.ledger import Booking, book_call
    from leveler.preparation.outcomes import note_failure
    from leveler.preparation.spending import spending
    from leveler.rewrite.providers import POSSIBLY_PAID

    for step in range(1, 11):  # ten steps of the list, each lost one call
        note_failure(
            tmp_path, "story", TERM_LIST, POSSIBLY_PAID, "lost", chapter=step,
            charged_usd=0.1, step=f"run-1/step-{step}",
        )  # fmt: skip
    booking = Booking(tmp_path, "story", QUESTIONS)
    book_call(
        booking, label="ch01-s01-aaaa/facts", role="fact_writer", model="m", usage={},
        cost_usd=0.3, batch=False, started="2026-12-26T00:00:00+00:00",
        finished="2026-12-26T00:00:01+00:00",
        log=tmp_path / "calls" / "ch01-s01-aaaa" / "facts.jsonl", request_id=None,
    )  # fmt: skip
    note_failure(
        tmp_path, "story", QUESTIONS, POSSIBLY_PAID, "lost", section="ch01-s01-aaaa",
        charged_usd=0.05,
    )  # fmt: skip
    spent = spending(tmp_path, "story", ["ch01-s01-aaaa"], term_step="run-1/step-11")
    assert spent.total == pytest.approx(1.35)
    # a new step starts with nothing charged, however many earlier steps lost a call
    assert spent.of(TERM_LIST, 12) == 0.0 and spent.room(TERM_LIST, 12, 0.5) == 0.5
    again = spending(tmp_path, "story", ["ch01-s01-aaaa"], term_step="run-1/step-4")
    assert again.of(TERM_LIST, 4) == pytest.approx(0.1)
    # the ledger's replies are replayed at their cost by the work itself: only the charge of
    # what has no stored reply is taken off the piece's ceiling
    assert spent.of(QUESTIONS, "ch01-s01-aaaa") == pytest.approx(0.35)
    assert spent.room(QUESTIONS, "ch01-s01-aaaa", 0.15) == pytest.approx(0.10)
