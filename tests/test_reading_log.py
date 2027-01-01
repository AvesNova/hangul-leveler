"""Self-describing reading events: validation, alignment and the server's fields."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from leveler.learner.current_strength import FORECAST_MODEL, MODEL_VERSION
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import ResolvedSpan, align_occurrences, reading_evidence
from leveler.learner.reading_pages import page_snapshot
from leveler.learner.rolling_origin import book_texts, pairs_ahead, presents, window_counts
from leveler.text.lexicon.words import spelled
from private_repo import answer_read_before, current_format_repo
from reading_snapshots import page_snapshot_fields, word_per_token_resolver


def shown_event(**changes) -> ReadingEvent:
    fields = dict(
        id=uuid4(),
        visit=uuid4(),
        page_view=uuid4(),
        chapter=0,
        version="a" * 16,
        time=datetime(2026, 12, 1, tzinfo=UTC),
        elapsed_ms=0,
        kind="shown",
        start=0,
        end=2,
        baseline={"0:0": None, "0:3": None},
        **page_snapshot_fields({"0:0": "학교", "0:3": "친구"}),
    )
    return ReadingEvent(**{**fields, **changes})


def test_a_page_views_forecasts_name_the_version_of_their_model():
    assert shown_event(baseline_model=FORECAST_MODEL).baseline_model.endswith(f"_v{MODEL_VERSION}")
    # logged before the version was part of the name: kept as it is
    old = shown_event(baseline_model="shared_continuous_strength")
    assert old.baseline_model == "shared_continuous_strength"
    for unknown in ("shared_continuous_strength_v", "another_model_v10"):
        with pytest.raises(ValidationError):
            shown_event(baseline_model=unknown)


def test_a_page_view_keeps_the_forecast_of_a_name_and_refuses_one_of_grammar():
    def forecast_of_a(kind):
        return shown_event(
            baseline={"0:0": None, "0:3": 0.5},
            kinds={"0:0": "content", "0:3": kind},
            tappable_kinds=["content", kind],
        )

    assert forecast_of_a("name").baseline["0:3"] == 0.5
    with pytest.raises(ValidationError, match="has no baseline prediction"):
        forecast_of_a("grammar")


def test_shown_event_must_describe_the_page_consistently():
    event = shown_event()
    assert event.spans == {"0:0": (0, 2), "0:3": (3, 5)}
    # Context beyond the window is allowed, and a span only needs to overlap the window.
    wide = shown_event(
        context_text="앞 학교 친구 뒤", page_window=(3, 6), spans={"0:0": (2, 4), "0:3": (5, 7)}
    )
    assert wide.page_window == (3, 6)
    bad_snapshots = {  # description: the change that breaks the event
        "surface differs from its span": {"surfaces": {"0:0": "학교", "0:3": "자구"}},
        "span outside the text": {"spans": {"0:0": (0, 2), "0:3": (3, 9)}},
        "empty span": {"spans": {"0:0": (0, 2), "0:3": (3, 3)}},
        "lemmas missing an occurrence": {"lemmas": {"0:0": "학교"}},
        "kinds missing an occurrence": {"kinds": {"0:0": "content"}},
        "kind that was not tappable": {"kinds": {"0:0": "content", "0:3": "grammar"}},
        "unknown kind": {
            "kinds": {"0:0": "content", "0:3": "verb"},
            "tappable_kinds": ["content", "verb"],
        },
        "missing tappable kinds": {"tappable_kinds": None},
        "baseline for a word that is not forecast": {
            "kinds": {"0:0": "content", "0:3": "grammar"},
            "tappable_kinds": ["content", "grammar"],
            "baseline": {"0:0": None, "0:3": 0.5},
        },
        "spans for another occurrence": {"spans": {"0:0": (0, 2), "0:9": (3, 5)}},
        "missing context": {"context_text": None},
        "missing window": {"page_window": None},
        "empty window": {"page_window": (2, 2)},
        "window past the context": {"page_window": (0, 6)},
        "span entirely before the window": {
            "page_window": (2, 5),
            "spans": {"0:0": (0, 2), "0:3": (3, 5)},
        },
        "span entirely after the window": {
            "page_window": (0, 3),
            "spans": {"0:0": (0, 2), "0:3": (3, 5)},
        },
        "missing analysis version": {"analysis_version": None},
    }
    for change in bad_snapshots.values():
        with pytest.raises(ValidationError):
            shown_event(**change)


def test_only_page_views_carry_what_they_showed():
    with pytest.raises(ValidationError):
        shown_event(kind="advance", baseline=None)
    assert shown_event(kind="advance", baseline=None, **dict.fromkeys(_SNAPSHOT_FIELDS)).kind == (
        "advance"
    )


_SNAPSHOT_FIELDS = (
    "context_text",
    "page_window",
    "spans",
    "surfaces",
    "lemmas",
    "kinds",
    "tappable_kinds",
    "analysis_version",
)


def aligned(stored_span, resolved, stored_lemma="저장"):
    event = shown_event(
        baseline={"0:0": None},
        context_text="가나다라마",
        page_window=(0, 5),
        spans={"0:0": stored_span},
        surfaces={"0:0": "가나다라마"[stored_span[0] : stored_span[1]]},
        lemmas={"0:0": stored_lemma},
        kinds={"0:0": "content"},
    )
    # a (start, end, lemma) unit is a content word; one with a kind is not
    units = [
        ResolvedSpan.unresolved(*unit) if len(unit) == 3 else ResolvedSpan(*unit)
        for unit in resolved
    ]
    alignment = align_occurrences(event, units)
    unit = alignment.units.get("0:0")
    assert alignment.words.get("0:0") == (None if unit is None else spelled(unit.lemma))
    return (None if unit is None else unit.lemma), alignment.unaligned


def test_stored_span_is_matched_exactly_then_by_first_character_then_by_overlap():
    assert aligned((0, 2), [(0, 2, "새"), (2, 5, "다른")]) == ("새", [])
    # Now two words where one was stored: the word containing the first character wins.
    assert aligned((1, 5), [(0, 3, "앞"), (3, 5, "뒤")]) == ("앞", [])
    # The first character falls between words: the earliest overlapping word wins.
    assert aligned((1, 5), [(2, 3, "가운데"), (3, 5, "뒤")]) == ("가운데", [])
    # A stored span inside a larger word belongs to that word.
    assert aligned((1, 3), [(0, 5, "큰")]) == ("큰", [])


def test_occurrence_without_an_overlapping_unit_keeps_its_logged_lemma_and_is_counted():
    assert aligned((1, 3), [(3, 5, "멀리")]) == ("저장", ["0:0"])
    assert aligned((1, 3), []) == ("저장", ["0:0"])


def test_occurrence_that_is_not_content_now_is_left_out_and_never_mapped_to_a_content_word():
    assert aligned((1, 3), [(0, 1, "A", "name"), (1, 3, "양", "title")]) == (None, [])
    # The unit that wins the alignment decides, even if a content word also overlaps.
    assert aligned((0, 2), [(0, 2, "한테", "grammar"), (1, 5, "다른")]) == (None, [])
    assert aligned((1, 3), [(0, 1, "앞"), (1, 3, "에", "grammar")]) == (None, [])


def test_evidence_uses_the_current_analysis_of_the_stored_page_text():
    shown = shown_event()
    advance = shown_event(
        kind="advance", baseline=None, **dict.fromkeys(_SNAPSHOT_FIELDS), elapsed_ms=5000
    )
    same_page = dict(page_view=shown.page_view)
    shown = shown.model_copy(update=same_page)
    advance = advance.model_copy(update=same_page)

    def renamed(shown_page):
        assert shown_page == shown
        return [ResolvedSpan.unresolved(0, 2, "학교생활"), ResolvedSpan.unresolved(3, 5, "친구")]

    assert [row.word for row in reading_evidence([shown, advance], renamed)] == [
        spelled("학교생활"),
        spelled("친구"),
    ]
    assert [row.word for row in reading_evidence([shown, advance], word_per_token_resolver)] == [
        spelled("학교"),
        spelled("친구"),
    ]


def make_reader(
    tmp_path,
    lexicon_path,
    text="# 장\n\n나는 학교에 갔다. 친구를 만났다.\n\n집에 있었다.",
    data_dir=None,
):
    private = current_format_repo(tmp_path / "private")
    answer_read_before(private, "book")
    settings = AppSettings(
        lexicon=lexicon_path,
        private_repo=private,
        observations=tmp_path / "no-quizzes.jsonl",
        facts=tmp_path / "no-facts.json",
        cache_dir=tmp_path / "cache",
        prepare_plans_on_startup=False,
        **({} if data_dir is None else {"data_dir": data_dir}),
    )
    reader = create_app(settings).state.reader
    book = private / "books" / "book" / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text(text, encoding="utf-8")
    return reader, book


def shown_page(snapshot, units, book="book") -> ReadingEvent:
    """The "shown" event the reader logs for the page `snapshot` of a chapter of `book` whose
    analysis gave `units` (word id -> tappable unit)."""
    kinds = {word: units[word].kind for word in snapshot.spans}
    return shown_event(
        book=book,
        baseline=dict.fromkeys(snapshot.spans),
        context_text=snapshot.context_text,
        page_window=snapshot.page_window,
        spans=snapshot.spans,
        surfaces=snapshot.surfaces,
        lemmas={word: units[word].resolved.lemma for word in snapshot.spans},
        kinds=kinds,
        tappable_kinds=sorted(set(kinds.values())),
    )


def test_server_precomputes_whole_paragraph_context_window_and_spans(tmp_path, lexicon_path):
    reader, book = make_reader(
        tmp_path,
        lexicon_path,
        text="# 장\n\n나는 학교에 갔다. 친구를 만났다.\n한 줄 더.\n\n집에 있었다.",
    )
    title, body = reader.chapters(book)[0]
    data = reader.chapter_data(book, 0, title, body)
    assert data["analysis_version"] == reader.analysis_version
    layout = reader.rendered_chapter("book", 0)["layout"]
    # A line break inside a paragraph is kept and is not a paragraph break.
    assert [paragraph["text"] for paragraph in data["layout"]["paragraphs"]] == (
        ["나는 학교에 갔다. 친구를 만났다.\n한 줄 더.", "집에 있었다."]
    )
    assert data["layout"]["separator"] == "\n\n"
    assert data["layout"]["words"].keys() == data["words"].keys()
    everything = page_snapshot(layout, 0, len(layout.groups))
    assert everything.context_text.split("\n\n") == [
        paragraph["text"] for paragraph in data["layout"]["paragraphs"]
    ]
    assert everything.page_window == (0, len(everything.context_text))
    assert everything.spans.keys() == everything.surfaces.keys() == data["words"].keys()
    for word, (start, end) in everything.spans.items():
        assert everything.context_text[start:end] == everything.surfaces[word]
        assert data["layout"]["words"][word]["surface"] == everything.surfaces[word]
    # A page of one group still carries its whole paragraph as context; the window is the group.
    second = page_snapshot(layout, 1, 2)
    assert second.context_text == data["layout"]["paragraphs"][0]["text"]
    assert second.context_text[slice(*second.page_window)] == "학교에"
    assert all(word.startswith("0:") for word in second.spans)
    # A page across the paragraph break carries both paragraphs; the last group is in the second.
    last = len(layout.groups)
    across = page_snapshot(layout, last - 6, last)
    assert across.context_text == everything.context_text
    assert across.context_text[slice(*across.page_window)].endswith("집에 있었다.")
    # What a page-view event would carry round-trips through the validator.
    shown_event(
        baseline={word: None for word in everything.spans},
        context_text=everything.context_text,
        page_window=everything.page_window,
        spans=everything.spans,
        surfaces=everything.surfaces,
        lemmas={word: row["lemma"] for word, row in data["words"].items()},
        kinds={word: row["kind"] for word, row in data["words"].items()},
        tappable_kinds=sorted({row["kind"] for row in data["words"].values()}),
        analysis_version=data["analysis_version"],
    )


def test_stored_context_is_analysed_by_whole_paragraphs_like_the_chapter(tmp_path, lexicon_path):
    reader, book = make_reader(tmp_path, lexicon_path)
    analysed = reader.rendered_chapter("book", 0)
    layout = analysed["layout"]
    snapshot = page_snapshot(layout, 0, len(layout.groups))
    resolved = reader.units_of_shown_page(shown_page(snapshot, analysed["units"]))
    by_span = {(unit.start, unit.end): (unit.lemma, unit.word) for unit in resolved}
    assert by_span == {
        snapshot.spans[word]: (row.resolved.lemma, row.resolved.word)
        for word, row in analysed["units"].items()
    }
    # every content unit names the distinct word its evidence is booked under
    assert all(unit.word for unit in resolved if unit.kind == "content")
    # A page cut mid-paragraph resolves exactly as the whole first paragraph does.
    cut = page_snapshot(layout, 1, 2)
    first_paragraph = [unit for unit in resolved if unit.end <= len(cut.context_text)]
    assert reader.units_of_shown_page(shown_page(cut, analysed["units"])) == first_paragraph


def test_attachment_tap_alone_leaves_the_word_without_evidence():
    shown = shown_event()
    after = dict(page_view=shown.page_view, baseline=None, **dict.fromkeys(_SNAPSHOT_FIELDS))
    word_tap = shown_event(**after, kind="tap", word="0:0", elapsed_ms=1000)
    attachment_tap = shown_event(
        **after, kind="tap", word="0:3", attachment_tap=True, elapsed_ms=2000
    )
    later_tap = shown_event(**after, kind="tap", word="0:3", elapsed_ms=4000)
    advance = shown_event(**after, kind="advance", elapsed_ms=5000)

    outcomes = reading_evidence([shown, word_tap, advance], word_per_token_resolver)
    assert [(row.word, row.outcome) for row in outcomes] == [
        (spelled("학교"), "tap"),
        (spelled("친구"), "no_tap"),
    ]
    # An attachment tap alone leaves the word without evidence.
    outcomes = reading_evidence([shown, word_tap, attachment_tap, advance], word_per_token_resolver)
    assert [(row.word, row.outcome) for row in outcomes] == [(spelled("학교"), "tap")]
    # A later real tap on the same word still counts.
    outcomes = reading_evidence(
        [shown, word_tap, attachment_tap, later_tap, advance], word_per_token_resolver
    )
    assert [(row.word, row.outcome) for row in outcomes] == [
        (spelled("학교"), "tap"),
        (spelled("친구"), "tap"),
    ]


def test_a_word_shown_with_an_english_gloss_is_no_evidence_but_still_an_occurrence():
    snapshot = page_snapshot_fields({"0:0": "가운(gown)을", "0:10": "가운을", "0:14": "학교"})
    shown = shown_event(baseline={"0:0": None, "0:10": None, "0:14": None}, end=3, **snapshot)
    after = dict(page_view=shown.page_view, baseline=None, **dict.fromkeys(_SNAPSHOT_FIELDS))
    after["end"] = 3
    tap = shown_event(**after, kind="tap", word="0:0", elapsed_ms=1000)
    advance = shown_event(**after, kind="advance", elapsed_ms=5000)

    def resolve(shown_page):
        return [
            ResolvedSpan.unresolved(0, 2, "가운"),
            ResolvedSpan.unresolved(10, 12, "가운"),
            ResolvedSpan.unresolved(14, 16, "학교"),
        ]

    for events in ([shown, advance], [shown, tap, advance]):
        evidence = reading_evidence(events, resolve)
        # the glossed use, tapped or not, says nothing
        assert [(row.word, row.outcome) for row in evidence] == [
            (spelled("가운"), "no_tap"),
            (spelled("학교"), "no_tap"),
        ]
        # but it is an occurrence: the plain use has it in its repeat count
        (text,) = book_texts(events, resolve).values()
        present = presents({"book": text})[0]
        assert [o.outcome for o in text] == ["glossed", "no_tap", "no_tap"]
        assert pairs_ahead(text, present) == [1, 2]
        assert window_counts(text) == [0, 1, 0]
