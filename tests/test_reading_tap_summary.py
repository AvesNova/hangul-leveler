"""Per-kind tap counts, undo rate and the separate row for converted attachment taps."""

from datetime import UTC, datetime
from uuid import uuid4

from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_tap_summary import format_tap_summary, reading_tap_summary


def events(taps):
    """One page view of four occurrences, then `taps`: (kind, word, extra fields)."""
    view = uuid4()
    base = dict(
        id=uuid4(), visit=uuid4(), page_view=view, chapter=0, version="a" * 16,
        time=datetime(2026, 12, 1, tzinfo=UTC), start=0, end=2,
    )  # fmt: skip
    kinds = {"0:0": "content", "0:2": "grammar", "0:4": "title", "0:6": "name"}
    spans = {word: (index * 2, index * 2 + 1) for index, word in enumerate(kinds)}
    shown = ReadingEvent(
        **base, elapsed_ms=0, kind="shown", baseline={w: None for w in kinds},
        context_text="가 나 다 라", page_window=(0, 7), spans=spans,
        surfaces={w: "가나다라"[i] for i, w in enumerate(kinds)}, lemmas=dict.fromkeys(kinds, "x"),
        kinds=kinds, tappable_kinds=list(dict.fromkeys(kinds.values())), analysis_version="t",
    )  # fmt: skip
    rows = [shown]
    for number, (kind, word, fields) in enumerate(taps, start=1):
        rows.append(
            ReadingEvent(
                **{**base, "id": uuid4()}, elapsed_ms=number, kind=kind, word=word, **fields
            )
        )
    return rows


def test_taps_undos_and_rates_per_kind_with_titles_as_their_own_row():
    rows = reading_tap_summary(
        events(
            [
                ("tap", "0:0", {}),
                ("tap", "0:2", {}),
                ("undo", "0:2", {}),
                ("tap", "0:4", {}),
                ("tap", "0:6", {}),
                ("tap", "0:0", {"attachment_tap": True}),
            ]
        )
    )
    by_kind = {row.kind: row for row in rows}
    assert [row.kind for row in rows] == [
        "content", "grammar", "title", "name", "attachment (converted)"
    ]  # fmt: skip
    assert (by_kind["grammar"].shown, by_kind["grammar"].taps, by_kind["grammar"].undos) == (
        1,
        1,
        1,
    )
    assert by_kind["grammar"].undo_rate == 1.0 and by_kind["title"].undo_rate == 0.0
    assert by_kind["title"].taps == 1 and by_kind["content"].taps == 1
    assert by_kind["attachment (converted)"].taps == 1
    assert "| title | 1 | 1 | 1.000 | 0 | 0.000 |" in format_tap_summary(rows)


def test_no_attachment_row_without_attachment_taps():
    assert [row.kind for row in reading_tap_summary(events([]))] == [
        "content", "grammar", "title", "name"
    ]  # fmt: skip


def test_taps_on_a_page_view_never_shown_are_skipped():
    """A view whose shown event was refused: its tapped kinds are unknown."""
    rows = events([("tap", "0:0", {})])[1:]
    assert all(row.taps == 0 for row in reading_tap_summary(rows))
