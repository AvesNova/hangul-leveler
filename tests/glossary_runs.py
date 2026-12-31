"""Test helpers for the glossary passes: a book, a scripted fake model that answers the terms
pass and the recall check, the whole making of a list, and a run's store."""

import json
import re
from pathlib import Path

from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS, last_chapter
from leveler.books.glossary.listing import (
    RecallModel,
    list_book_terms,
    pipeline_recall_settings,
    pipeline_terms_settings,
)
from leveler.books.glossary.recall_prompt import RECALL_SYSTEM_PROMPT
from leveler.books.glossary.run import RunRequest
from leveler.books.glossary.store import (
    RunStore,
    active_run,
    book_text_sha256,
    glossary_dir,
    set_active,
)
from leveler.books.glossary.terms import KIND_NAME, Term, TermList
from leveler.rewrite import roles
from leveler.rewrite.providers import FakeProvider
from leveler.text.names import normalise


def activate_for_whole_book(book_path: Path, run_id: str) -> None:
    """Make run `run_id` the book's active list through the last chapter of its present text."""
    markdown = normalise(book_path.read_text(encoding="utf-8"))
    set_active(glossary_dir(book_path), run_id, last_chapter(markdown))


def write_active_run(
    book_path: Path, terms: list[str], kind: str = KIND_NAME, through_chapter: int | None = None
) -> RunStore:
    """A run directory next to `book_path` whose terms.json lists `terms`, made active through
    chapter `through_chapter` (default: the book's last), made from the book's present text."""
    directory = glossary_dir(book_path)
    store = RunStore(directory / "20260101-000000-test")
    store.create(
        {
            "run_id": store.run_id,
            "book_sha256": book_text_sha256(book_path),
            "settings": {"step_characters": DEFAULT_STEP_CHARACTERS},
        }
    )
    store.write_terms(TermList([Term(term, kind, "a test term", 1, 0) for term in terms]))
    if through_chapter is None:
        activate_for_whole_book(book_path, store.run_id)
    else:
        set_active(directory, store.run_id, through_chapter)
    return store


def list_of_present_text(book_path: Path) -> None:
    """Mark the book's active run (`write_active_run`) as made from the book's present text, for
    a test that changes the text after making its list."""
    directory = glossary_dir(book_path)
    store = RunStore(directory / active_run(directory))
    store.update_run(book_sha256=book_text_sha256(book_path))


BOOK = """# 첫 장

도윤은 푸른달 서점에서 일했다. 도윤이 루미나크를 보았다.

# 둘째 장

도윤에게 벨리니가 왔다. 푸른달이 밝았다.

# 셋째 장

루미나크가 날았다. 도윤은 웃었다.
"""
EMPTY = {"names": [], "invented": [], "titles": [], "aliases": [], "updates": []}
# what the scripted model answers, by the chapter title found in the passage
REPLIES = {
    "첫 장": {
        "names": [
            {"term": "도윤", "description": "young man who runs a bakery"},
            {"term": "푸른달 서점", "description": "a bookshop"},
            {"term": "나무", "description": "not in the passage"},
        ],
        "invented": [
            {"term": "루미나크", "gloss": "glow moth", "description": "lights the market"}
        ],
    },
    "둘째 장": {
        "names": [{"term": "벨리니", "description": "a visitor"}],
        "aliases": [{"term": "푸른달", "of": "푸른달 서점"}],
    },
    "셋째 장": {"updates": [{"term": "도윤", "description": "head baker of the town"}]},
}


# the same replies without the name the recall check is to find (written four times in BOOK)
MISSING_NAME = {
    **REPLIES,
    "첫 장": {
        **REPLIES["첫 장"],
        "names": [item for item in REPLIES["첫 장"]["names"] if item["term"] != "도윤"],
    },
    "셋째 장": {},
}
NOTHING = {title: {} for title in REPLIES}
FORM_LINE = re.compile(r"^\d+\. (\S+) \(written \d+ times\)$", re.MULTILINE)


def never(text: str) -> tuple[str, ...]:
    """No word of a title is unmatched: a title gives no names."""
    return ()


def reply_for(passage: str, replies: dict = REPLIES) -> str:
    """The scripted terms-pass reply for a passage: by the chapter title on its first line, and
    nothing for a step that does not start a chapter."""
    first_line = passage.split("\n")[0]
    title = next((title for title in replies if title in first_line), None)
    return json.dumps({**EMPTY, **(replies[title] if title else {})}, ensure_ascii=False)


def passage_of(messages) -> str:
    return messages[0]["content"].split("\n\nPassage:\n", 1)[1]


def recall_reply(user: str, answers: dict) -> str:
    """The scripted recall reply to a request: for each form asked, the verdict `answers` gives
    (a verdict name, or a whole verdict dict), else `word`."""
    verdicts = []
    for form in FORM_LINE.findall(user):
        answer = answers.get(form, "word")
        if isinstance(answer, str):
            answer = {
                "is": answer,
                "gloss": "glow thing" if answer == "invented" else "",
                "description": "a described thing" if answer in ("name", "invented") else "",
            }
        verdicts.append({"form": form, **answer})
    return json.dumps({"verdicts": verdicts}, ensure_ascii=False)


def scripted(replies: dict | None = None, recall=None, **overrides):
    """A fake provider answering from `replies` (default REPLIES) for the terms pass and, for the
    recall check (recognised by its system prompt), from `recall`: a dict of form -> verdict (see
    `recall_reply`) or a function of the user message. `overrides` maps a chapter title to a
    Completion, an exception or a list of them (used in turn) for the terms pass."""
    replies = REPLIES if replies is None else replies
    seen: dict[str, int] = {}

    def answer(system, messages):
        if system == RECALL_SYSTEM_PROMPT:
            user = messages[0]["content"]
            return recall(user) if callable(recall) else recall_reply(user, recall or {})
        passage = passage_of(messages)
        title = next((t for t in replies if t in passage.split("\n")[0]), None)
        if title in overrides:
            options = overrides[title]
            options = options if isinstance(options, list) else [options]
            chosen = options[min(seen.get(title, 0), len(options) - 1)]
            seen[title] = seen.get(title, 0) + 1
            if isinstance(chosen, Exception):
                raise chosen
            return chosen
        return reply_for(passage, replies)

    return FakeProvider("fake/model", fn=answer)


def request(book, **kwargs) -> RunRequest:
    return RunRequest(book_path=book, model="fake/model", **kwargs)


def run(book, base, provider, recall_provider=None, recall_settings=None, **kwargs):
    """The whole making of a list (`list_book_terms`), with the preparation's settings unless
    `settings` or `recall_settings` says otherwise: its outcome and the run's store."""
    kwargs.setdefault("settings", pipeline_terms_settings(book))
    outcome = list_book_terms(
        request(book, **kwargs),
        RecallModel("fake/model", recall_settings or pipeline_recall_settings(book), {}),
        base,
        provider,
        recall_provider or provider,
        progress=lambda message: None,
    )
    return outcome, RunStore(glossary_dir(book) / outcome.terms.run_id)


def only_run(book, other: str | None = None) -> RunStore:
    """The store of the one run made in a book's glossary directory (but for run `other`)."""
    (directory,) = [
        path for path in glossary_dir(book).iterdir() if path.is_dir() and path.name != other
    ]
    return RunStore(directory)


def use_provider(monkeypatch, provider):
    """Every provider the CLI makes from role settings is `provider`; the (name, model) asked
    for are appended to the list returned."""
    made: list[tuple[str, str]] = []

    def make(name, model, **options):
        made.append((name, model))
        return provider

    monkeypatch.setattr(roles, "make_provider", make)
    return made
