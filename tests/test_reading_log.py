"""Self-describing reading events: validation, alignment, conversion and the server's fields."""

import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from leveler.app.main import create_app
from leveler.app.reading_log_conversion import ConversionError, convert_reading_log
from leveler.app.settings import AppSettings
from leveler.learner.reading_events import ReadingEvent, read_reading_events
from leveler.learner.reading_evidence import ResolvedSpan, align_occurrences, reading_evidence
from leveler.learner.reading_pages import page_snapshot
from leveler.learner.rolling_origin import book_texts, pairs_ahead, presents, window_counts
from private_repo import current_format_repo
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
        "baseline for a non-content word": {
            "kinds": {"0:0": "content", "0:3": "name"},
            "tappable_kinds": ["content", "name"],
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
    alignment = align_occurrences(event, [ResolvedSpan(*unit) for unit in resolved])
    return alignment.lemmas.get("0:0"), alignment.unaligned, alignment.excluded


def test_stored_span_is_matched_exactly_then_by_first_character_then_by_overlap():
    assert aligned((0, 2), [(0, 2, "새"), (2, 5, "다른")]) == ("새", [], {})
    # Now two words where one was stored: the word containing the first character wins.
    assert aligned((1, 5), [(0, 3, "앞"), (3, 5, "뒤")]) == ("앞", [], {})
    # The first character falls between words: the earliest overlapping word wins.
    assert aligned((1, 5), [(2, 3, "가운데"), (3, 5, "뒤")]) == ("가운데", [], {})
    # A stored span inside a larger word belongs to that word.
    assert aligned((1, 3), [(0, 5, "큰")]) == ("큰", [], {})


def test_occurrence_without_an_overlapping_unit_keeps_its_logged_lemma_and_is_counted():
    assert aligned((1, 3), [(3, 5, "멀리")]) == ("저장", ["0:0"], {})
    assert aligned((1, 3), []) == ("저장", ["0:0"], {})


def test_occurrence_that_is_not_content_now_is_excluded_and_never_mapped_to_a_content_word():
    assert aligned((0, 1), [(0, 1, "A", "name"), (1, 3, "양", "title")]) == (
        None,
        [],
        {"0:0": "name"},
    )
    # The unit that wins the alignment decides, even if a content word also overlaps.
    assert aligned((0, 2), [(0, 2, "한테", "grammar"), (1, 5, "다른")]) == (
        None,
        [],
        {"0:0": "grammar"},
    )
    assert aligned((1, 3), [(0, 1, "앞"), (1, 3, "에", "grammar")]) == (
        None,
        [],
        {"0:0": "grammar"},
    )


def test_evidence_uses_the_current_analysis_of_the_stored_page_text():
    shown = shown_event()
    advance = shown_event(
        kind="advance", baseline=None, **dict.fromkeys(_SNAPSHOT_FIELDS), elapsed_ms=5000
    )
    same_page = dict(page_view=shown.page_view)
    shown = shown.model_copy(update=same_page)
    advance = advance.model_copy(update=same_page)

    def renamed(book, page_text):
        return [ResolvedSpan(0, 2, "학교생활"), ResolvedSpan(3, 5, "친구")]

    assert [row.word for row in reading_evidence([shown, advance], renamed)] == [
        "학교생활",
        "친구",
    ]
    assert [row.word for row in reading_evidence([shown, advance], word_per_token_resolver)] == [
        "학교",
        "친구",
    ]


def make_reader(
    tmp_path,
    lexicon_path,
    text="# 장\n\n나는 학교에 갔다. 친구를 만났다.\n\n집에 있었다.",
    data_dir=None,
):
    private = current_format_repo(tmp_path / "private")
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
    resolved = reader.resolve_page_in_book("book", snapshot.context_text)
    by_span = {(unit.start, unit.end): unit.lemma for unit in resolved}
    assert by_span == {
        snapshot.spans[word]: row.resolved.lemma for word, row in analysed["units"].items()
    }
    # A page cut mid-paragraph resolves exactly as the whole first paragraph does.
    cut = page_snapshot(layout, 1, 2)
    first_paragraph = [unit for unit in resolved if unit.end <= len(cut.context_text)]
    assert reader.resolve_page_in_book("book", cut.context_text) == first_paragraph


def log_line(kind, **fields):
    return json.dumps(
        dict(
            id=str(uuid4()),
            visit="00000000-0000-0000-0000-000000000001",
            book="book",
            chapter=0,
            version="a" * 16,
            time=f"2026-12-01T00:00:0{fields.pop('second')}+00:00",
            elapsed_ms=fields.pop("elapsed_ms"),
            kind=kind,
            page_view=fields.pop("page_view", "00000000-0000-0000-0000-000000000002"),
            start=0,
            end=3,
            **fields,
        ),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def old_page_view(second, **fields):
    """A page view as logged before kinds were recorded (but already self-describing)."""
    snapshot = page_snapshot_fields({"0:0": "학교", "0:3": "친구"})
    for name in ("kinds", "tappable_kinds"):
        del snapshot[name]
    return log_line(
        "shown", second=second, elapsed_ms=0, baseline={"0:0": None, "0:3": None}, **snapshot
    )


def test_conversion_adds_kinds_marks_attachment_taps_and_keeps_every_other_line(tmp_path):
    lines = [
        old_page_view(0),
        log_line("tap", second=1, elapsed_ms=1000, word="0:0", tap_area="word"),
        log_line("tap", second=2, elapsed_ms=2000, word="0:3", tap_area="attachment"),
        log_line("gloss", second=3, elapsed_ms=3000, word="0:3", meaning_shown=True),
        log_line("tap", second=4, elapsed_ms=4000, word="0:3"),
        log_line("advance", second=5, elapsed_ms=5000),
    ]
    source = tmp_path / "old.jsonl"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    destination = tmp_path / "new.jsonl"

    report = convert_reading_log(source, destination)
    assert (report.converted_page_views, report.attachment_taps, report.word_taps_unmarked) == (
        1,
        1,
        1,
    )
    converted = destination.read_text(encoding="utf-8").splitlines()
    assert [converted[3], converted[4], converted[5]] == [lines[3], lines[4], lines[5]]
    shown = json.loads(converted[0])
    assert shown["kinds"] == {"0:0": "content", "0:3": "content"}
    assert shown["tappable_kinds"] == ["content"]
    assert "tap_area" not in converted[1] and "attachment_tap" not in converted[1]
    assert json.loads(converted[2])["attachment_tap"] is True
    assert "tap_area" not in converted[2]
    events = read_reading_events(destination)  # every converted line passes the validator
    assert [event.attachment_tap for event in events if event.kind == "tap"] == [None, True, None]

    # The attachment tap is neither evidence the word was unknown nor that it was known.
    outcomes = reading_evidence([events[0], events[1], events[5]], word_per_token_resolver)
    assert [(row.word, row.outcome) for row in outcomes] == [("학교", "tap"), ("친구", "no_tap")]
    # A later real tap on the same word still counts.
    outcomes = reading_evidence(events, word_per_token_resolver)
    assert [(row.word, row.outcome) for row in outcomes if row.outcome != "gloss"] == [
        ("학교", "tap"),
        ("친구", "tap"),
    ]


def test_attachment_tap_alone_leaves_the_word_without_evidence(tmp_path):
    lines = [
        old_page_view(0),
        log_line("tap", second=2, elapsed_ms=2000, word="0:3", tap_area="attachment"),
        log_line("advance", second=5, elapsed_ms=5000),
    ]
    source = tmp_path / "old.jsonl"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    convert_reading_log(source, tmp_path / "new.jsonl")
    events = read_reading_events(tmp_path / "new.jsonl")
    outcomes = reading_evidence(events, word_per_token_resolver)
    assert [(row.word, row.outcome) for row in outcomes] == [("학교", "no_tap")]


def test_conversion_never_writes_over_its_source_or_guesses_a_page_view(tmp_path):
    source = tmp_path / "old.jsonl"
    source.write_text(old_page_view(0) + "\n", encoding="utf-8")
    with pytest.raises(ConversionError, match="never modified"):
        convert_reading_log(source, source)
    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(
        log_line("shown", second=0, elapsed_ms=0, baseline={"0:0": None}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ConversionError, match="does not describe itself"):
        convert_reading_log(legacy, tmp_path / "new.jsonl")


def test_a_word_shown_with_an_english_gloss_is_no_evidence_but_still_an_occurrence():
    snapshot = page_snapshot_fields({"0:0": "가운(gown)을", "0:10": "가운을", "0:14": "학교"})
    shown = shown_event(baseline={"0:0": None, "0:10": None, "0:14": None}, **snapshot)
    after = dict(page_view=shown.page_view, baseline=None, **dict.fromkeys(_SNAPSHOT_FIELDS))
    tap = shown_event(**after, kind="tap", word="0:0", elapsed_ms=1000)
    advance = shown_event(**after, kind="advance", elapsed_ms=5000)

    def resolve(book, text):
        return [
            ResolvedSpan(0, 2, "가운"),
            ResolvedSpan(10, 12, "가운"),
            ResolvedSpan(14, 16, "학교"),
        ]

    for events in ([shown, advance], [shown, tap, advance]):
        evidence = reading_evidence(events, resolve)
        # the glossed use, tapped or not, says nothing
        assert [(row.word, row.outcome) for row in evidence] == [
            ("가운", "no_tap"),
            ("학교", "no_tap"),
        ]
        # but it is an occurrence: the plain use has it in its repeat count
        (text,) = book_texts(events, resolve).values()
        present = presents({"book": text})[0]
        assert [o.outcome for o in text] == ["glossed", "no_tap", "no_tap"]
        assert pairs_ahead(text, present) == [1, 2]
        assert window_counts(text) == [0, 1, 0]
