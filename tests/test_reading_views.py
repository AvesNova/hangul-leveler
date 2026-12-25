"""Which text of a section counts as read, whatever pages it was shown in (`page_views`)."""

from datetime import UTC, datetime, timedelta

from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import (
    GROUPS_FOR_OWN_PACE,
    page_views,
    reading_evidence,
    seconds_on_screen,
)
from leveler.text.lexicon.words import spelled
from reading_snapshots import page_snapshot_fields, word_per_token_resolver
from test_reading_log import _SNAPSHOT_FIELDS, shown_event

# One paragraph of six page groups; a word id is its paragraph and its offset in it.
WORDS = ["하나", "둘", "셋", "넷", "다섯", "여섯"]
WORD_IDS = [f"0:{sum(len(word) + 1 for word in WORDS[:index])}" for index in range(len(WORDS))]
START = datetime(2026, 12, 1, tzinfo=UTC)


def view(
    start: int,
    end: int,
    seconds: float,
    at: float,
    turned: bool = True,
    taps: tuple[int, ...] = (),
    away: tuple[float, float] | None = None,
    chapter: int = 0,
    stored: dict[str, str] | None = None,
    tapped_ids: tuple[str, ...] = (),
) -> list[ReadingEvent]:
    """The events of one view of page groups `start` up to `end`, shown `at` seconds into the
    reading and left `seconds` later: turned forward, or (not `turned`) hidden for good. `taps`
    are the indices of the words tapped; `away` a (from, to) stretch, in seconds after it was
    shown, with the app in the background. `stored` replaces the stored occurrences."""
    lemmas = stored or {WORD_IDS[index]: WORDS[index] for index in range(start, end)}
    page = dict(start=start, end=end, chapter=chapter)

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
    events.append(event("advance" if turned else "hidden", seconds, **bare))
    return events


def outcomes(*views: list[ReadingEvent]) -> list[tuple[str, str]]:
    events = [event for one in views for event in one]
    return [(row.word, row.outcome) for row in reading_evidence(events, word_per_token_resolver)]


def test_a_page_flipped_past_counts_nothing_until_it_is_read():
    flipped = view(0, 3, seconds=0.3, at=0)
    assert outcomes(flipped) == []
    # Read later, in a view the app logged no page turn for: its words count now, once.
    read = view(0, 3, seconds=6, at=10, turned=False, taps=(1,))
    assert outcomes(flipped, read) == [
        (spelled("둘"), "tap"),
        (spelled("하나"), "no_tap"),
        (spelled("셋"), "no_tap"),
    ]
    again = view(0, 3, seconds=6, at=30)
    assert outcomes(flipped, read, again) == outcomes(flipped, read)


def test_text_never_turned_forward_is_not_read():
    assert outcomes(view(0, 3, seconds=60, at=0, turned=False)) == []


def test_each_page_group_counts_once_whatever_the_page_boundaries():
    first = view(0, 4, seconds=8, at=0)
    # Another screen cuts the pages elsewhere: only the two groups not read before are new.
    # A tap on a word read before still counts for it (the same chapter is still open).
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
    second = view(0, 4, seconds=1, at=10, turned=False)
    assert outcomes(first) == []
    views = page_views(first + second)
    assert [one.counted_groups for one in views] == [0, 4]
    assert views[1].completed_at == START + timedelta(seconds=11)


def test_time_in_the_background_is_not_time_on_screen():
    events = view(0, 3, seconds=100.4, at=0, away=(0.2, 100.2))
    assert seconds_on_screen(events) == 0.4
    assert outcomes(events) == []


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
