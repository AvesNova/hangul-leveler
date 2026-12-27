"""The look analysis of the card lead-time experiment, on made-up data only."""

import json
from datetime import UTC, datetime, timedelta
from itertools import count
from uuid import uuid4

import numpy as np
import pytest
from scipy.special import expit

from leveler.app.word_block import assignment_fields
from leveler.lanes.assignment import Candidate, draw_section
from leveler.lanes.lead_time_analysis import (
    LEADS,
    VERDICT_CONTINUE,
    VERDICT_DIFFERENCE,
    VERDICT_NO_DIFFERENCE,
    VERDICT_NOT_ESTIMABLE_AT_MAXIMUM,
    AssignedWord,
    FirstMeeting,
    check_units,
    first_meetings_from_reading,
    fit_offset_logit,
    format_report,
    lead_time_look,
    look_number,
    possible_leads,
    primary_analysis,
    stopping_bound,
    stratum_of,
    wilson_interval,
    words_not_in_their_record,
)
from leveler.lanes.memory import review
from leveler.lanes.settings import LaneSettings
from leveler.learner.reading_events import BOOK
from leveler.scheduling.fsrs7 import Grade
from leveler.text.lexicon.words import WordIndex, spelled
from reading_snapshots import alignment_of_page, page_snapshot_fields
from test_reading_log import _SNAPSHOT_FIELDS, shown_event

START = datetime(2026, 12, 21, 9, 0, tzinfo=UTC)
SETTINGS = LaneSettings()
BARE = dict(baseline=None, **dict.fromkeys(_SNAPSHOT_FIELDS))


# ---- made-up logs through the project's own writers ----------------------------------------


def section_events(chapter: int, before: int, seed: int) -> tuple[list[dict], list]:
    """The assignment and block-start events of one section (the assignment as
    `assignment_fields` writes it, from a real `draw_section`), and its tracked in-text words."""
    rng = np.random.default_rng(seed)

    def pool(prefix: str) -> list[Candidate]:
        return [
            Candidate(
                spelled(f"c{chapter}{prefix}{n}"),
                None,
                n + 1,
                float(rng.uniform(0.15, 0.65)),
                "g",
            )
            for n in range(30)
        ]

    draw = draw_section(pool("i"), pool("o"), SETTINGS, seed, before)
    moment = START + timedelta(hours=2 * chapter)
    assignment = {
        "id": uuid4().hex,
        "kind": "assignment",
        "time": (moment - timedelta(hours=1)).isoformat(),
        "book": BOOK,
        "chapter": chapter,
        "section": None,
        "sections_before": before,
        "seed": draw.seed,
        "settings": json.loads(json.dumps(SETTINGS.to_dict())),
        "learner_model": None,
        "rewrite_run": None,
        **json.loads(json.dumps(assignment_fields(draw, {}, moment))),
    }
    block = {
        "id": uuid4().hex,
        "kind": "block_start",
        "time": (moment + timedelta(minutes=5)).isoformat(),
        "block": uuid4().hex,
        "book": BOOK,
        "chapter": chapter,
        "trigger": "section_end",
        "expected_return_seconds": 1800.0,
        "reading_review_returns": [],
        "seed": "1",
        "settings": json.loads(json.dumps(SETTINGS.to_dict())),
    }
    tracked = [word for word in draw.words if word.pool == "in_text"]
    return [assignment, block], tracked


def reading_events_of(chapter: int, opened: dict[str, bool]) -> list:
    """One page of a section holding the given words (each written in its dictionary form):
    the opened ones are tapped, then the page is turned."""
    words = list(opened)
    ids = {}
    offset = 0
    for word in words:
        ids[word] = f"0:{offset}"
        offset += len(word) + 1
    lemmas = {ids[word]: word for word in words}
    moment = START + timedelta(hours=2 * chapter)
    view, page = uuid4(), dict(start=0, end=len(words), chapter=chapter)
    events = [
        shown_event(
            **page,
            page_view=view,
            time=moment,
            elapsed_ms=0,
            baseline=dict.fromkeys(lemmas),
            **page_snapshot_fields(lemmas),
        )
    ]
    for number, word in enumerate((w for w in words if opened[w]), start=1):
        at = number * 0.5
        events.append(
            shown_event(
                kind="tap",
                page_view=view,
                **page,
                time=moment + timedelta(seconds=at),
                elapsed_ms=at * 1000,
                word=ids[word],
                **BARE,
            )
        )
    events.append(
        shown_event(
            kind="advance",
            page_view=view,
            **page,
            time=moment + timedelta(seconds=30),
            elapsed_ms=30000,
            **BARE,
        )
    )
    return events


def first_meetings(reading: list) -> dict:
    """The first meetings of made-up reading events."""
    return first_meetings_from_reading(reading, alignment_of_page)


def made_up_experiment(
    sections: int, lead_effect: float, seed: int = 1, inverted: frozenset[int] = frozenset()
) -> tuple[list[dict], list]:
    """Lane events and reading events of `sections` counted sections whose words are opened
    with logit P = logit(p) + 0.2 + lead_effect * lead. `inverted`: chapters whose outcomes are
    all flipped."""
    rng = np.random.default_rng(seed)
    lane_events, reading_events = [], []
    for chapter in range(1, sections + 1):
        events, tracked = section_events(chapter, min(chapter - 1, 6), seed * 1000 + chapter)
        lane_events += events
        opened = {}
        for word in tracked:
            lead = word.lead_sections or 0
            forecast = word.candidate.tap_chance
            chance = expit(np.log(forecast / (1 - forecast)) + 0.2 + lead_effect * lead)
            spelling = WordIndex().headword(word.candidate.word)
            opened[spelling] = bool(rng.random() < chance) != (chapter in inverted)
        reading_events += reading_events_of(chapter, opened)
    return lane_events, reading_events


def test_a_meeting_with_another_word_of_the_same_spelling_is_no_first_meeting():
    reading = reading_events_of(1, {"눈": True, "가": False})  # 눈 is looked up
    eye, snow = "krdict:101", "krdict:102"

    def the_page_holds(word_of_the_spelling: str):
        """The alignment of a page whose 눈 is `word_of_the_spelling`."""
        return lambda shown: alignment_of_page(
            shown,
            {
                occurrence: word_of_the_spelling if lemma == "눈" else spelled(lemma)
                for occurrence, lemma in shown.lemmas.items()
            },
        )

    meetings = first_meetings_from_reading(reading, the_page_holds(eye))
    assert set(meetings) == {(BOOK, 1, eye), (BOOK, 1, spelled("가"))}  # the snow was not met
    assert meetings[BOOK, 1, eye].opened and not meetings[BOOK, 1, spelled("가")].opened
    assert (BOOK, 1, eye) not in first_meetings_from_reading(reading, the_page_holds(snow))
    # an occurrence the page's units do not hold as a content word is no meeting
    assert first_meetings_from_reading(reading, lambda shown: alignment_of_page(shown, {})) == {}


def never_read():
    raise AssertionError("an outcome was read")


# ---- simulated units ------------------------------------------------------------------------


def simulate_units(rng, sections: int, lead_effect: float, intercepts=(0.0, 0.0, 0.0, 0.0)):
    """Arrays (offset, opened, stratum, lead, section index) of directly simulated units: 12
    words a section, each with a lead with probability 0.8 (9.6 units on average), the lead
    uniform among those possible."""
    offsets, opened, strata, leads, section_of = [], [], [], [], []
    for section in range(sections):
        stratum = stratum_of(min(section, 6))
        units = rng.binomial(12, 0.8)
        lead = rng.choice(LEADS[: stratum + 1], units)
        forecast = rng.uniform(0.1, 0.7, units)
        offset = np.log(forecast / (1 - forecast))
        chance = expit(offset + np.array(intercepts)[stratum] + lead_effect * lead)
        offsets.append(offset)
        opened.append((rng.random(units) < chance).astype(float))
        strata.append(np.full(units, stratum))
        leads.append(lead.astype(float))
        section_of.append(np.full(units, section))
    return tuple(np.concatenate(part) for part in (offsets, opened, strata, leads, section_of))


# ---- the model ------------------------------------------------------------------------------


def test_the_fit_recovers_a_known_effect_and_intercepts():
    intercepts = (0.3, -0.2, 0.1, 0.4)
    offset, opened, stratum, lead, _ = simulate_units(
        np.random.default_rng(5), 3000, 0.12, intercepts
    )
    beta, covariance, strata = fit_offset_logit(offset, opened, stratum, lead)
    errors = np.sqrt(np.diag(covariance))
    assert strata == [0, 1, 2, 3]
    # Four of the fit's own standard errors: the fit is exactly the maximum likelihood, so
    # its sampling error is what the information says; with a fixed seed this cannot flake.
    assert abs(beta[-1] - 0.12) < 4 * errors[-1]
    assert np.all(np.abs(beta[:-1] - np.array(intercepts)) < 4 * errors[:-1])
    assert errors[-1] < 0.01  # and the sample is large enough for the check to mean something


def test_look_numbers_and_bounds():
    assert [look_number(n) for n in (0, 14, 15, 29, 30, 45, 59, 60, 99)] == [
        0, 0, 1, 1, 2, 3, 3, 4, 4,
    ]  # fmt: skip
    assert [round(stopping_bound(k), 2) for k in (1, 2, 3, 4)] == [4.05, 2.86, 2.34, 2.02]


def test_strata_follow_sections_before():
    assert [stratum_of(n) for n in range(9)] == [0, 0, 1, 1, 2, 2, 3, 3, 3]
    assert possible_leads(1) == (0,)
    assert possible_leads(3) == (0, 2)
    assert possible_leads(5) == (0, 2, 4)
    assert possible_leads(40) == (0, 2, 4, 6)


def no_records(book: str, chapter: int) -> None:
    """No section has a per-word record: no word is left out for not being in one."""
    return None


def word(**changes) -> AssignedWord:
    fields = dict(
        book="b", chapter=1, word="w", lane="B", first_card="lead", lead_sections=2,
        forecast=0.4, sections_before=3, in_text=True,
    )  # fmt: skip
    return AssignedWord(**{**fields, **changes})


def test_an_impossible_lead_or_a_forecast_outside_zero_one_raises():
    assert check_units([word(), word(first_card="after", lead_sections=None, forecast=0.0)])
    with pytest.raises(ValueError, match="not possible"):
        check_units([word(lead_sections=4)])
    for forecast in (0.0, 1.0, 1.2):
        with pytest.raises(ValueError, match="not in"):
            check_units([word(forecast=forecast)])


def test_an_impossible_lead_in_the_log_raises():
    lane_events, _ = made_up_experiment(15, 0.0)
    lane_events[0]["words"][0].update(lane="B", first_card="lead", lead_sections=6)
    with pytest.raises(ValueError, match="not possible"):
        lead_time_look(lane_events, never_read, no_records)


def test_separation_is_not_estimable_and_continues():
    rng = np.random.default_rng(2)
    offset, _, stratum, lead, _ = simulate_units(rng, 15, 0.0)
    result = primary_analysis(offset, (lead > 0).astype(float), stratum, lead, 1)
    assert result["estimable"] is False
    assert result["verdict"] == VERDICT_CONTINUE
    assert "separation" in result["reason"]
    at_the_end = primary_analysis(offset, (lead > 0).astype(float), stratum, lead, 4)
    assert at_the_end["verdict"] == VERDICT_NOT_ESTIMABLE_AT_MAXIMUM
    # One lead among the units that can inform g.
    only_lead_zero = primary_analysis(
        offset, (rng.random(len(lead)) < 0.5).astype(float), stratum, np.zeros(len(lead)), 1
    )
    assert only_lead_zero["estimable"] is False
    assert "one lead" in only_lead_zero["reason"]


def test_a_stratum_with_one_outcome_is_left_out_of_the_fit_and_named():
    offset, opened, stratum, lead, _ = simulate_units(np.random.default_rng(5), 30, 0.1)
    without = stratum != 1
    expected = primary_analysis(
        offset[without], opened[without], stratum[without], lead[without], 2
    )
    opened[stratum == 1] = 1.0
    result = primary_analysis(offset, opened, stratum, lead, 2)
    assert result["strata_with_one_outcome"] == {
        "1": {"units": int((stratum == 1).sum()), "opened": True}
    }
    assert result["units"] == len(opened)
    assert result["units_in_the_fit"] == int(without.sum())
    for name in ("g_hat", "g_se", "z", "difference_hat", "difference_se", "verdict"):
        assert result[name] == expected[name]
    assert "stratum 1 left out of the fit" in format_report(
        {
            "counted_sections": 30,
            "look": 2,
            "sections_in_the_look": 30,
            "counts": {
                "units_per_stratum": {},
                "units_per_lead": {},
                "words_per_lane_and_first_card": {},
                "words_left_out_not_in_their_sections_record": 0,
            },
            "health": {},
            "primary": result,
            "secondary": {
                "opened_by_card_before_the_meeting": [],
                "opened_by_arm": [],
                "opened_by_lane": [],
                "delayed_probe_known_by_arm": [],
                "card_seconds_by_arm": [],
            },
        }
    )


def test_the_difference_rule_fires_for_a_large_effect():
    offset, opened, stratum, lead, _ = simulate_units(np.random.default_rng(3), 30, 0.25)
    result = primary_analysis(offset, opened, stratum, lead, 2)
    assert result["verdict"] == VERDICT_DIFFERENCE
    assert abs(result["z"]) >= stopping_bound(2)


def test_the_no_difference_rule_fires_when_the_interval_is_inside_the_margin():
    offset, opened, stratum, lead, _ = simulate_units(np.random.default_rng(4), 400, 0.0)
    result = primary_analysis(offset, opened, stratum, lead, 3)
    assert abs(result["z"]) < stopping_bound(3)
    assert result["verdict"] == VERDICT_NO_DIFFERENCE
    low, high = result["difference_interval"]
    assert -0.10 <= low and high <= 0.10


def test_the_four_look_procedure_rarely_stops_for_a_difference_when_there_is_none():
    rng = np.random.default_rng(20261221)
    experiments, stopped = 2000, 0
    for _ in range(experiments):
        offset, opened, stratum, lead, section = simulate_units(rng, 60, 0.0)
        for look in range(1, 5):
            used = section < 15 * look
            verdict = primary_analysis(offset[used], opened[used], stratum[used], lead[used], look)[
                "verdict"
            ]
            if verdict.startswith("Stop"):
                stopped += verdict == VERDICT_DIFFERENCE
                break
    rate = stopped / experiments
    print(f"false stop rate over {experiments} experiments: {rate:.4f}")
    assert 0.03 <= rate <= 0.075


def test_wilson_interval():
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)
    assert wilson_interval(0, 0) is None


# ---- the guard against peeking -------------------------------------------------------------


def test_before_the_first_look_no_outcome_is_read_and_nothing_is_computed_from_one():
    lane_events, _ = made_up_experiment(14, 0.0)
    report = lead_time_look(lane_events, never_read, no_records)
    assert report["look"] == 0 and report["counted_sections"] == 14
    assert report["primary"] is None and report["secondary"] is None
    assert sum(report["counts"]["units_per_stratum"].values()) == sum(
        report["counts"]["units_per_lead"].values()
    )
    assert set(report["counts"]["words_per_lane_and_first_card"]) <= {
        "B/lead", "B/after", "C/lead", "C/after", "D/None", "A/None", "E/None",
    }  # fmt: skip
    assert report["health"]["of_those_with_forecast_and_probabilities"] > 0
    json.dumps(report)
    assert "no outcome is read" in format_report(report)


def test_sections_assigned_before_the_experiment_never_count():
    lane_events, _ = made_up_experiment(14, 0.0)
    earlier, _ = section_events(40, 0, seed=99)
    del earlier[0]["settings"]["lead_sections"]  # as the assignments before the experiment
    for word in earlier[0]["words"]:  # their first cards were drawn half and half
        if word["first_card"] is not None:
            word["first_card_probability"] = 0.5
    report = lead_time_look(earlier + lane_events, never_read, no_records)
    assert report["counted_sections"] == 14 and report["look"] == 0
    assert report["health"]["assignments"] == 15
    assert report["health"]["assignments_of_an_earlier_design"] == 1
    assert report["health"]["sections_finished"] == 15
    assert report["health"]["sections_of_this_design_finished"] == 14


def test_a_look_uses_exactly_its_first_sections_and_reruns_are_not_new_looks():
    lane_events, reading = made_up_experiment(17, 0.15)
    _, flipped_reading = made_up_experiment(17, 0.15, inverted=frozenset({16, 17}))
    at_15 = lead_time_look(lane_events[: 2 * 15], lambda: first_meetings(reading), no_records)
    at_17 = lead_time_look(lane_events, lambda: first_meetings(reading), no_records)
    at_17_changed = lead_time_look(lane_events, lambda: first_meetings(flipped_reading), no_records)
    assert at_15["look"] == at_17["look"] == 1
    assert at_15["primary"] == at_17["primary"] == at_17_changed["primary"]
    assert at_15["secondary"] == at_17["secondary"] == at_17_changed["secondary"]
    assert at_17["counted_sections"] == 17 and at_15["counted_sections"] == 15
    assert at_17["primary"]["units"] == at_15["primary"]["units"]
    assert "SECONDARY, never stops the experiment" in format_report(at_17)
    json.dumps(at_17)


def test_flag_events_are_in_the_log_and_change_nothing_in_the_look():
    lane_events, reading = made_up_experiment(17, 0.15)
    flag = {"kind": "item_flag", "block": "b", "showing": "s", "flag": "s-flag-1", "flagged": True}
    flags = [{"id": f"flag{i}", "time": lane_events[i]["time"], **flag} for i in range(0, 30, 3)]
    flagged_log = sorted([*lane_events, *flags], key=lambda e: e["time"])
    plain = lead_time_look(lane_events, lambda: first_meetings(reading), no_records)
    with_flags = lead_time_look(flagged_log, lambda: first_meetings(reading), no_records)
    assert with_flags["health"]["events_by_kind"]["item_flag"] == len(flags)
    del with_flags["health"]["events_by_kind"]["item_flag"]
    with_flags["health"]["events"] -= len(flags)
    assert with_flags == plain


def test_words_joined_to_another_are_not_in_the_look():
    lane_events, reading = made_up_experiment(17, 0.15)
    row = lane_events[0]["words"].pop()
    without = lead_time_look(lane_events, lambda: first_meetings(reading), no_records)
    lane_events[0]["words_joined"] = [{**row, "entry": row["word"], "joined_to": "krdict:1"}]
    assert lead_time_look(lane_events, lambda: first_meetings(reading), no_records) == without


def test_the_whole_pipeline_reads_a_made_up_log_with_a_known_effect():
    lane_events, reading = made_up_experiment(30, 0.3, seed=7)
    report = lead_time_look(lane_events, lambda: first_meetings(reading), no_records)
    primary = report["primary"]
    assert report["look"] == 2 and primary["estimable"]
    assert primary["g_hat"] == pytest.approx(0.3, abs=4 * primary["g_se"])
    assert primary["verdict"] == VERDICT_DIFFERENCE


# ---- the secondary tables by hand ----------------------------------------------------------

ids = count()


def event(kind: str, time: datetime, **fields) -> dict:
    return {"id": f"e{next(ids)}", "kind": kind, "time": time.isoformat(), **fields}


def hand_word(name: str, lane: str, first_card, lead, before: int) -> dict:
    if first_card == "lead":
        probability = 0.8 / len(possible_leads(before))
    else:
        probability = 0.2 if first_card == "after" else None
    return {
        "word": name, "part_of_speech": None, "gloss": "g", "lane": lane, "pool": "in_text",
        "first_card": first_card, "lead_sections": lead, "tap_chance": 0.4,
        "lane_probabilities": {"B": 1 / 3, "C": 1 / 3, "D": 1 / 3},
        "first_card_probability": probability,
        "probe_due": (START + timedelta(days=3)).isoformat(),
    }  # fmt: skip


def hand_built_log() -> tuple[list[dict], dict]:
    """15 sections of four words each: a (B, lead 0), b (C, lead 0), c (B, after), d (D)."""
    events, meetings = [], {}
    opened_when = {
        "a": lambda j: j % 2 == 0,  # 8 of 15
        "b": lambda j: j < 5,  # 5
        "c": lambda j: j < 3,  # 3
        "d": lambda j: False,
    }
    for j in range(15):
        chapter, before, moment = j + 1, min(j, 6), START + timedelta(hours=j)
        words = [
            hand_word(f"a{j}", "B", "lead", 0, before),
            hand_word(f"b{j}", "C", "lead", 0, before),
            hand_word(f"c{j}", "B", "after", None, before),
            hand_word(f"d{j}", "D", None, None, before),
        ]
        events.append(
            event(
                "assignment",
                moment,
                book=BOOK,
                chapter=chapter,
                sections_before=before,
                settings=SETTINGS.to_dict(),
                words=words,
            )  # fmt: skip
        )
        events.append(
            event(
                "block_start",
                moment + timedelta(minutes=30),
                block=f"b{j}",
                book=BOOK,
                chapter=chapter,
                trigger="section_end",
                expected_return_seconds=1800.0,
                seed="1",
                reading_review_returns=[],
            )  # fmt: skip
        )
        for letter, rule in opened_when.items():
            meetings[BOOK, chapter, f"{letter}{j}"] = FirstMeeting(rule(j), moment)
    memory = review(None, Grade.GOOD, START, 0.8, 0.5)[0].to_dict()
    shown = dict(block="b0", answer_scale="unknown_familiar_guess_known", with_reveal=False)

    def showing(name: str, item: str, at: timedelta, word: str, **answer) -> list[dict]:
        pre = dict(shown, showing=name, word=word, item=item, probe=False)
        taps = dict(answer_scale=shown["answer_scale"], screens=[{"duration_ms": 5000}])
        done_kind = "card_answer" if item == "card" else "probe_answer"
        extra = dict(grade="GOOD", memory_after=memory) if item == "card" else {}
        return [
            event("item_shown", START + at, **pre),
            event(
                done_kind, START + at, showing=name, word=word, block="b0",
                **taps, **extra, **answer,
            ),
        ]  # fmt: skip

    two_screens = [{"duration_ms": 3000}]
    events += showing("s1", "card", timedelta(hours=-1), "a0", answer="known", self_grade="known")
    events += showing("s2", "card", timedelta(hours=1), "a0", answer="known", self_grade="known")
    events[-1]["screens"] = two_screens  # the later card took 3 s
    events += showing("p1", "probe", timedelta(days=2), "a0", answer="known", self_grade=None)
    events += showing("p2", "probe", timedelta(days=2), "a1", answer="unknown", self_grade=None)
    events += showing("p3", "probe", timedelta(days=2), "d0", answer="known", self_grade=None)
    return events, meetings


def rows_of(table: list[dict]) -> dict[str, tuple[int, int]]:
    return {row["group"]: (row["successes"], row["n"]) for row in table}


def test_secondary_tables_on_a_hand_built_log():
    events, meetings = hand_built_log()
    report = lead_time_look(events, lambda: meetings, no_records)
    assert report["look"] == 1 and report["primary"]["units"] == 30
    secondary = report["secondary"]
    assert rows_of(secondary["opened_by_card_before_the_meeting"]) == {
        "card before the meeting (lane B/C lead)": (13, 30),
        "no card before (lane B/C after, lane D)": (3, 30),
    }
    assert rows_of(secondary["opened_by_arm"]) == {
        "lead 0": (13, 30), "after": (3, 15), "none": (0, 15),
    }  # fmt: skip
    assert rows_of(secondary["opened_by_lane"]) == {
        "lane B (lead units)": (8, 15),
        "lane C (lead units)": (5, 15),
    }
    assert rows_of(secondary["delayed_probe_known_by_arm"]) == {
        "lead 0": (1, 2), "after": (0, 0), "none": (1, 1),
    }  # fmt: skip
    seconds = {row["group"]: row for row in secondary["card_seconds_by_arm"]}
    assert seconds["lead 0"]["n"] == 30
    assert seconds["lead 0"]["mean_seconds_before_the_meeting"] == pytest.approx(5.0 / 30)
    assert seconds["lead 0"]["mean_seconds_in_all"] == pytest.approx(8.0 / 30)
    assert seconds["after"]["mean_seconds_in_all"] == 0.0
    first = secondary["opened_by_card_before_the_meeting"][0]
    assert first["proportion"] == pytest.approx(13 / 30)
    assert first["wilson_95"] == pytest.approx(list(wilson_interval(13, 30)))
    assert "Delayed probe" in format_report(report)


def test_a_word_that_is_not_in_its_sections_record_is_left_out_of_the_look_and_counted():
    def recorded_words(book: str, chapter: int) -> frozenset[str]:
        """Every section's record holds its four words, but section 3's does not hold a2."""
        return frozenset(f"{letter}{chapter - 1}" for letter in "abcd") - {"a2"}

    events, meetings = hand_built_log()
    with_its_meeting = lead_time_look(events, lambda: meetings, recorded_words)
    del meetings[BOOK, 3, "a2"]  # what the reading log has of such a word: nothing
    report = lead_time_look(events, lambda: meetings, recorded_words)
    assert report["counts"]["words_left_out_not_in_their_sections_record"] == 1
    assert report["primary"]["units"] == 29
    assert rows_of(report["secondary"]["opened_by_arm"]) == {
        "lead 0": (12, 29), "after": (3, 15), "none": (0, 15),
    }  # fmt: skip
    assert "all counted sections: 1 (drawn from their section's text" in format_report(report)
    # the rule reads the record and the assignment only: whatever the reading log holds of the
    # word, it is left out the same
    assert with_its_meeting == report
    # a word that is in its section's record and has no meeting still raises
    del meetings[BOOK, 4, "b3"]
    with pytest.raises(ValueError, match="no determinable outcome"):
        lead_time_look(events, lambda: meetings, recorded_words)


def test_only_a_word_of_a_recorded_sections_text_can_be_left_out_for_not_being_in_its_record():
    def absent(book: str, chapter: int) -> frozenset[str]:
        return frozenset()

    assert words_not_in_their_record([word()], absent) == {("b", 1, "w")}
    assert words_not_in_their_record([word()], lambda book, chapter: frozenset({"w"})) == set()
    # a word from outside the book is in no section's text, and a section without a record
    # says nothing of its words
    assert words_not_in_their_record([word(in_text=False)], absent) == set()
    assert words_not_in_their_record([word()], no_records) == set()


def test_a_unit_without_a_determinable_outcome_raises():
    events, meetings = hand_built_log()
    del meetings[BOOK, 3, "a2"]
    with pytest.raises(ValueError, match="no determinable outcome"):
        lead_time_look(events, lambda: meetings, no_records)
