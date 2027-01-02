"""Which text of a section counts as read, whatever pages it was shown in (`page_views`)."""

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from leveler.app.reader import ReadingHistory
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import (
    GROUPS_FOR_OWN_PACE,
    page_alignment,
    page_views,
    reading_evidence,
)
from leveler.learner.reading_tap_summary import interruptions, reading_tap_summary
from leveler.study.reading_times import page_events
from leveler.text.lexicon.words import spelled
from reading_snapshots import page_snapshot_fields, word_per_token_resolver
from test_reading_log import _SNAPSHOT_FIELDS, shown_event

# One paragraph of six page groups; a word id is its paragraph and its offset in it.
WORDS = ["하나", "둘", "셋", "넷", "다섯", "여섯"]
WORD_IDS = [f"0:{sum(len(word) + 1 for word in WORDS[:index])}" for index in range(len(WORDS))]
START = datetime(2026, 12, 1, tzinfo=UTC)
VISIT = uuid4()  # one reading clock for all views, unless a test says otherwise


# How a view is left, as the kind of event the app logs then.
TURN, HIDE, SWIPE = "advance", "hidden", "nothing"


def view(
    start: int,
    end: int,
    seconds: float,
    at: float,
    left_by: str = TURN,
    taps: tuple[int, ...] = (),
    away: tuple[float, float] | None = None,
    chapter: int = 0,
    stored: dict[str, str] | None = None,
    tapped_ids: tuple[str, ...] = (),
    visit: UUID = VISIT,
) -> list[ReadingEvent]:
    """The events of one view of page groups `start` up to `end`, shown `at` seconds into the
    reading and left `seconds` later: turned forward (`TURN`), the app hidden for good (`HIDE`),
    or swiped away (`SWIPE`: back, or forward again), which logs nothing. `taps` are the indices
    of the words tapped; `away` a (from, to) stretch, in seconds after it was shown, with the app
    in the background. `stored` replaces the stored occurrences."""
    lemmas = stored or {WORD_IDS[index]: WORDS[index] for index in range(start, end)}
    page = dict(start=start, end=end, chapter=chapter, visit=visit)

    def event(kind: str, after: float, **fields) -> ReadingEvent:
        moment = dict(time=START + timedelta(seconds=at + after), elapsed_ms=(at + after) * 1000)
        return shown_event(kind=kind, page_view=shown.page_view, **page, **moment, **fields)

    shown = shown_event(
        **page,
        time=START + timedelta(seconds=at),
        elapsed_ms=at * 1000,
        baseline=dict.fromkeys(lemmas),
        **page_snapshot_fields(lemmas),
    )
    bare = dict(baseline=None, **dict.fromkeys(_SNAPSHOT_FIELDS))
    events = [shown]
    tapped = [WORD_IDS[index] for index in taps] + list(tapped_ids)
    for number, word in enumerate(tapped, start=1):
        events.append(event("tap", seconds * number / (len(tapped) + 1), word=word, **bare))
    if away:
        events += [event("hidden", away[0], **bare), event("visible", away[1], **bare)]
    if left_by != SWIPE:
        events.append(event(left_by, seconds, **bare))
    return events


def outcomes(*views: list[ReadingEvent]) -> list[tuple[str, str]]:
    events = [event for one in views for event in one]
    return [(row.word, row.outcome) for row in reading_evidence(events, word_per_token_resolver)]


def test_a_page_flipped_past_counts_nothing_until_it_is_read():
    flipped = view(0, 3, seconds=0.3, at=0)
    assert outcomes(flipped) == []
    # Read later, in a view the app logged no page turn for: its words count now, once.
    read = view(0, 3, seconds=6, at=10, left_by=HIDE, taps=(1,))
    assert outcomes(flipped, read) == [
        (spelled("둘"), "tap"),
        (spelled("하나"), "no_tap"),
        (spelled("셋"), "no_tap"),
    ]
    again = view(0, 3, seconds=6, at=30)
    assert outcomes(flipped, read, again) == outcomes(flipped, read)


def test_text_never_turned_forward_is_not_read():
    assert outcomes(view(0, 3, seconds=60, at=0, left_by=HIDE)) == []
    swiped_back = view(3, 6, seconds=60, at=0, left_by=SWIPE)
    assert outcomes(swiped_back, view(0, 3, seconds=0.1, at=60, left_by=SWIPE)) == []


def test_each_page_group_counts_once_whatever_the_page_boundaries():
    first = view(0, 4, seconds=8, at=0)
    # Another screen cuts the pages elsewhere: only the two groups not read before are new.
    # A tap on a word read before still counts for it.
    second = view(2, 6, seconds=8, at=20, taps=(2,))
    assert [one.counted_groups for one in page_views(first + second)] == [4, 2]
    assert outcomes(first, second) == [  # in time order
        (spelled("하나"), "no_tap"),
        (spelled("둘"), "no_tap"),
        (spelled("넷"), "no_tap"),
        (spelled("셋"), "tap"),
        (spelled("다섯"), "no_tap"),
        (spelled("여섯"), "no_tap"),
    ]


def test_time_on_screen_adds_up_over_the_views_of_a_text():
    # Half a second a group is enough at first; each view alone gives a quarter.
    first = view(0, 4, seconds=1, at=0)
    second = view(0, 4, seconds=1, at=10, left_by=HIDE)
    assert outcomes(first) == []
    views = page_views(first + second)
    assert [one.counted_groups for one in views] == [0, 4]
    assert views[1].completed_at == START + timedelta(seconds=11)


def test_time_in_the_background_is_not_time_on_screen():
    events = view(0, 3, seconds=100.4, at=0, away=(0.2, 100.2))
    assert page_views(events)[0].seconds_on_screen == pytest.approx(0.4)
    assert outcomes(events) == []


def test_a_view_ended_by_a_swipe_lasts_until_the_next_page_is_shown():
    flipped = view(0, 3, seconds=0.3, at=0)
    back = view(0, 3, seconds=6, at=10, left_by=SWIPE, taps=(1,), away=(4, 5))
    following = view(3, 6, seconds=0.1, at=16)
    views = page_views(flipped + back + following)
    assert [one.seconds_on_screen for one in views] == pytest.approx([0.3, 5, 0.1])
    assert [one.counted_groups for one in views] == [0, 3, 0]
    assert views[1].completed_at == following[0].time
    assert outcomes(flipped, back, following) == [
        (spelled("둘"), "tap"),
        (spelled("하나"), "no_tap"),
        (spelled("셋"), "no_tap"),
    ]


def test_the_next_page_may_be_in_another_section():
    flipped = view(0, 3, seconds=0.3, at=0)
    back = view(0, 3, seconds=6, at=10, left_by=SWIPE)
    other_section = view(0, 3, seconds=0.1, at=16, chapter=1)
    views = page_views(flipped + back + other_section)
    assert [one.counted_groups for one in views] == [0, 3, 0]
    # Its time belongs to the text it showed: the same places of the other section got none.
    assert views[2].seconds_on_screen == pytest.approx(0.1)


def test_a_page_shown_in_another_visit_ends_nothing():
    # Another visit has another reading clock: the view lasts until its own last event.
    flipped = view(0, 3, seconds=0.3, at=0)
    back = view(0, 3, seconds=6, at=10, left_by=SWIPE, taps=(0,))
    later_visit = view(3, 6, seconds=0.1, at=16, visit=uuid4())
    views = page_views(flipped + back + later_visit)
    assert views[1].seconds_on_screen == pytest.approx(3)
    # and the last view of all, with no event but its "shown", has no time yet
    assert page_views(view(0, 3, seconds=6, at=0, left_by=SWIPE))[0].seconds_on_screen == 0


def test_a_page_hidden_until_the_next_is_shown_has_no_time_after_it_was_hidden():
    hidden = view(0, 3, seconds=2, at=0, left_by=HIDE)
    views = page_views(hidden + view(3, 6, seconds=5, at=600))
    assert views[0].seconds_on_screen == pytest.approx(2)


def test_time_after_the_first_forward_turn_is_not_reading_time():
    # The quiz at the end of a section lay over its last page: the next page came much later.
    last_page = view(3, 6, seconds=0.3, at=0)
    views = page_views(last_page + view(0, 3, seconds=5, at=300, chapter=1))
    assert views[0].seconds_on_screen == pytest.approx(0.3)
    assert views[0].counted_groups == 0


def test_a_second_logged_turn_makes_nothing_count_and_nothing_count_twice():
    # The app forgot which pages were turned and logs the turns again while flipping through.
    flipped_twice = view(0, 3, seconds=0.3, at=0) + view(0, 3, seconds=0.3, at=10, visit=uuid4())
    assert outcomes(flipped_twice) == []
    read = view(0, 3, seconds=6, at=20)
    flipped_again = view(0, 3, seconds=0.3, at=40, visit=uuid4())
    views = page_views(read + flipped_again)
    assert [one.counted_groups for one in views] == [3, 0]
    assert outcomes(read, flipped_again) == outcomes(read)


DAYS = 86_400


def test_marks_count_after_another_section_was_only_opened():
    read = view(0, 3, seconds=6, at=0, taps=(0,))
    only_opened = view(0, 3, seconds=0.1, at=10, chapter=1)
    back = view(0, 3, seconds=2, at=20, left_by=HIDE, taps=(1,))
    assert sorted(outcomes(read, only_opened, back)) == sorted(
        [(spelled("하나"), "tap"), (spelled("둘"), "tap"), (spelled("셋"), "no_tap")]
    )


def first_section_outcomes(*views: list[ReadingEvent]) -> dict[str, str]:
    rows = reading_evidence([e for one in views for e in one], word_per_token_resolver)
    return {row.word: row.outcome for row in rows if row.chapter == 0}


def test_a_tap_days_later_counts_and_a_later_view_without_marks_changes_nothing():
    read = view(0, 3, seconds=6, at=0)
    other_section = view(0, 3, seconds=6, at=10, chapter=1)
    untapped = view(0, 3, seconds=6, at=4 * DAYS)
    assert outcomes(read, other_section, untapped) == outcomes(read, other_section)
    tapped = view(0, 3, seconds=6, at=5 * DAYS, taps=(1,))
    assert first_section_outcomes(read, other_section, tapped) == {
        spelled("하나"): "no_tap",
        spelled("둘"): "tap",
        spelled("셋"): "no_tap",
    }
    lookup, afterwards = view(0, 3, seconds=6, at=0, taps=(1,)), view(0, 3, seconds=6, at=DAYS)
    assert outcomes(lookup, afterwards) == outcomes(lookup)


def test_an_undo_takes_back_every_earlier_mark_on_its_word_in_whatever_view():
    looked_up = view(0, 3, seconds=6, at=0, taps=(0, 1))
    other_section = view(0, 3, seconds=6, at=10, chapter=1)
    again = view(0, 3, seconds=6, at=5 * DAYS, taps=(1,))
    tap = [event for event in again if event.kind == "tap"][-1]
    moment = dict(time=tap.time + timedelta(seconds=1), elapsed_ms=tap.elapsed_ms + 1000)
    undone = [*again, tap.model_copy(update=dict(id=uuid4(), kind="undo", **moment))]
    rows = reading_evidence([*looked_up, *other_section, *undone], word_per_token_resolver)
    read_at = START + timedelta(seconds=6)
    assert {row.word: (row.outcome, row.time) for row in rows if row.chapter == 0} == {
        spelled("하나"): ("tap", START + timedelta(seconds=2)),
        spelled("둘"): ("no_tap", read_at),
        spelled("셋"): ("no_tap", read_at),
    }
    # A tap after the undo stands again.
    later = view(0, 3, seconds=6, at=6 * DAYS, taps=(1,))
    assert first_section_outcomes(looked_up, other_section, undone, later)[spelled("둘")] == "tap"


def test_a_late_mark_delays_only_its_own_words_outcome():
    read = view(0, 3, seconds=6, at=0)
    back = view(0, 3, seconds=6, at=3600, left_by=HIDE, taps=(1,))
    rows = reading_evidence(read + back, word_per_token_resolver)
    tapped_at = START + timedelta(seconds=3603)
    assert {row.word: row.available_at for row in rows} == {
        spelled("하나"): START + timedelta(seconds=6),
        spelled("둘"): tapped_at,
        spelled("셋"): START + timedelta(seconds=6),
    }


def marked(page: list[ReadingEvent], kind: str, index: int, at: float, units=()) -> ReadingEvent:
    """A mark on the word `index` in a view, `at` seconds into the reading; `units`: the words of
    the grammar point it was made on."""
    shown = page[0]
    return shown_event(
        **{key: getattr(shown, key) for key in ("visit", "page_view", "chapter", "start", "end")},
        kind=kind,
        word=WORD_IDS[index],
        construction=[WORD_IDS[unit] for unit in units] or None,
        time=START + timedelta(seconds=at),
        elapsed_ms=at * 1000,
        baseline=None,
        **dict.fromkeys(_SNAPSHOT_FIELDS),
    )


@pytest.mark.parametrize("units", [(), (0, 1)])  # the word itself, or a grammar point it is in
def test_a_late_undo_is_not_known_before_it_was_made(units):
    page = view(0, 3, seconds=6, at=0)
    back = view(0, 3, seconds=20, at=3600, left_by=HIDE)
    marks = [marked(page, "tap", 0, 3, units), marked(back, "undo", 0, 3606, units)]
    rows = reading_evidence([*page, *back, *marks], word_per_token_resolver)
    read_at, undone_at = START + timedelta(seconds=6), START + timedelta(seconds=3606)
    assert {row.word: (row.outcome, row.time, row.available_at) for row in rows} == {
        spelled("하나"): ("no_tap", read_at, undone_at),
        spelled("둘"): ("no_tap", read_at, undone_at if units else read_at),
        spelled("셋"): ("no_tap", read_at, read_at),
    }


def test_an_undo_clears_the_units_it_names_of_a_grammar_point():
    page = view(0, 3, seconds=6, at=0)
    tap = marked(page, "tap", 0, 1, units=(0, 1))

    def after(*marks: ReadingEvent) -> dict[str, str]:
        return first_section_outcomes([*page, *marks])

    first, second, third = (spelled(word) for word in WORDS[:3])
    # The second word was looked up only as part of the point: no evidence about it.
    assert after(tap) == {first: "tap", third: "no_tap"}
    # Undone as a whole, through its other unit.
    whole = marked(page, "undo", 1, 2, units=(0, 1))
    assert after(tap, whole) == {first: "no_tap", second: "no_tap", third: "no_tap"}
    # One unit undone on its own: the other stays as it was.
    assert after(tap, marked(page, "undo", 1, 2)) == {
        first: "tap",
        second: "no_tap",
        third: "no_tap",
    }
    assert after(tap, marked(page, "undo", 0, 2)) == {first: "no_tap", third: "no_tap"}


def test_the_last_mark_is_the_last_in_time_not_in_the_order_of_the_views():
    # Two devices: the page stays open on the first while it is opened and tapped on the second.
    page = view(0, 3, seconds=6, at=0)
    other = view(0, 3, seconds=1, at=3, left_by=HIDE, visit=uuid4())
    marks = [marked(page, "check", 1, 5), marked(other, "tap", 1, 4)]
    assert first_section_outcomes(page, other, marks)[spelled("둘")] == "check"


def test_a_page_without_its_shown_event_keeps_its_own_time(caplog):
    flipped = view(0, 3, seconds=0.3, at=0)
    back = view(0, 3, seconds=0.5, at=10, left_by=SWIPE)
    # The server refused this page's "shown": its first event here is a tap at 10.5 seconds.
    lost = view(3, 6, seconds=100, at=10.5, left_by=SWIPE, taps=(3,))
    tap = lost[1].model_copy(update=dict(elapsed_ms=10_500, time=START + timedelta(seconds=10.5)))
    following = view(0, 1, seconds=0.1, at=110, chapter=1)
    views = page_views([*flipped, *back, tap, *following])
    assert [one.seconds_on_screen for one in views] == pytest.approx([0.3, 0.5, 0.1])
    assert not any(one.first_reading for one in views)
    assert "1 page views without a shown event" in caplog.text


def test_a_tap_after_the_forward_turn_of_the_last_page_counts():
    # At the end of the written text the app stays on the page it was turned from.
    page = view(0, 3, seconds=6, at=0, taps=(1,))
    turn = page.pop()
    tap = page.pop()
    moment = dict(time=START + timedelta(seconds=8), elapsed_ms=8000)
    late = tap.model_copy(update=moment)
    assert outcomes([*page, turn, late]) == [
        (spelled("하나"), "no_tap"),
        (spelled("셋"), "no_tap"),
        (spelled("둘"), "tap"),
    ]


def test_a_mark_made_on_another_analysis_goes_to_the_word_holding_its_position():
    # An earlier view stored 하나 as two occurrences, 0:0 and 0:1; the second was tapped.
    split = view(0, 1, seconds=0.1, at=0, stored={"0:0": "하", "0:1": "나"}, tapped_ids=("0:1",))
    whole = view(0, 1, seconds=5, at=10)
    assert outcomes(split, whole) == [(spelled("하나"), "tap")]


def test_enough_time_follows_the_readers_own_pace():
    quick = view(0, 3, seconds=2.4, at=5000, chapter=1)  # 0.8 seconds a group
    assert len(outcomes(quick)) == 3
    # After a thousand groups at four seconds each, a quarter of the usual pace is a second.
    long = view(
        0, GROUPS_FOR_OWN_PACE, seconds=4 * GROUPS_FOR_OWN_PACE, at=0, stored={"0:0": "하나"}
    )
    views = page_views(long + quick)
    assert [one.counted_groups for one in views] == [GROUPS_FOR_OWN_PACE, 0]


def test_the_closing_of_a_gloss_changes_nothing_that_is_read_from_the_log():
    bare = dict(baseline=None, **dict.fromkeys(_SNAPSHOT_FIELDS))
    turned = view(0, 2, seconds=6, at=0, taps=(0, 1))
    swiped = view(2, 4, seconds=6, at=10, left_by=SWIPE, taps=(3,))
    again = view(2, 4, seconds=6, at=20, taps=(2,))
    # the last view: its last event but the closing is a tap, half way
    last = view(0, 2, seconds=6, at=30, left_by=SWIPE, taps=(1,))
    events, closings = [], []
    for event in [*turned, *swiped, *again, *last]:
        events.append(event)
        if event.kind != "tap":
            continue
        at_once = dict(kind="gloss", meaning_shown=True, construction=None)
        events.append(event.model_copy(update={**at_once, "id": uuid4()}))
        for after, kind in ((1, "undo" if event.word == WORD_IDS[3] else "check"), (1.5, "closed")):
            moment = dict(
                time=event.time + timedelta(seconds=after),
                elapsed_ms=event.elapsed_ms + after * 1000,
            )
            page = dict(start=event.start, end=event.end, visit=VISIT, page_view=event.page_view)
            made = shown_event(kind=kind, word=event.word, **page, **moment, **bare)
            (closings if kind == "closed" else events).append(made)
    assert len(closings) == 5
    with_closings = [*events, *closings]  # also the last event of the log

    def read_from(log: list[ReadingEvent]) -> dict:
        views, history = page_views(log), ReadingHistory()
        for event in log:
            history.apply(event)
        return {
            "views": views,
            "seconds": [one.seconds_on_screen for one in views],
            "evidence": reading_evidence(log, word_per_token_resolver),
            "memories": [
                page_events(one, page_alignment(one.shown, word_per_token_resolver))
                for one in views
            ],
            "taps": reading_tap_summary(log),
            "interruptions": interruptions(log),
            "bookmark and marks": history.chapter(events[0].book, 0, events[0].version),
        }

    without = read_from(events)
    assert without["evidence"] and sum(without["seconds"]) > 0
    assert read_from(with_closings) == without


def test_a_closing_names_the_word_of_its_gloss():
    bare = dict(baseline=None, **dict.fromkeys(_SNAPSHOT_FIELDS))
    assert shown_event(kind="closed", word="0:0", **bare).word == "0:0"
    for refused in ({}, {"word": "0:0", "meaning_shown": True}):
        with pytest.raises(ValueError):
            shown_event(kind="closed", **refused, **bare)
