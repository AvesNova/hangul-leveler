"""The look analysis of the card lead-time experiment (`docs/card_lead_time_plan.md`).

Inputs: the lanes log (`word_lanes.jsonl` events), the distinct words of each section's per-word
record and, as a function that is called only at a look, where each word's first meeting in its
own section is read from the reading log.

A word of a section's text that stands at no position of its section's record is left out of
the primary analysis and of every secondary table, and counted (`words_not_in_their_record`):
its card taught a word that does not stand in its section, so there is no meeting to measure.
That is decided from the record and the assignment alone, never from an answer, a tap or any
other outcome (owner's decision of 2026-12-25, before any look).

A section counts once it was assigned under this design (its assignment's settings hold
`lead_sections`; the assignments before the experiment do not) with a lead possible
(`sections_before` not null) and the reader finished it: the first `block_start` with trigger
`section_end` of its section (the block opens when the last page is turned and the
comprehension quiz is done). Counted sections are ordered by that time. With N counted sections
the look number is k = min(4, N // 15) and the outcome analysis uses exactly the first 15 k of
them, so a later run with a few more sections repeats the same look and is never another one.
With k = 0 nothing is read from the reading log at all: the report holds counts and health
checks of the lanes log only.

The primary model is a logistic regression with an offset, fitted by Newton's method:
    logit P(opened) = logit(p) + a_stratum + g * lead
with p the forecast logged at assignment. A stratum whose units all have one outcome is left
out of the fit: its intercept runs to infinity and it says nothing about g. The first meeting
of a word in its section comes from `page_reading_reviews` (the reviews the reading gives the
scheduler): the occurrence whose earliest review is first, opened when any of its reviews is a
tap or a check.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from scipy.special import expit

from leveler.lanes.settings import (
    FIRST_CARD_AFTER,
    FIRST_CARD_LEAD,
    LANE_B,
    LANE_C,
    LANE_D,
    POOL_IN_TEXT,
    TIMED_LANES,
)
from leveler.lanes.state import (
    ITEM_CARD,
    ITEM_PROBE,
    KIND_ASSIGNMENT,
    KIND_BLOCK_START,
    TRIGGER_SECTION_END,
    LaneState,
)
from leveler.learner.observations import FOUR_BUTTON_SCALE
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import NO_TAP, page_views

LEADS = (0, 2, 4, 6)
SECTIONS_PER_LOOK = 15
LOOKS = 4
BOUND_CONSTANT = 2.024  # O'Brien-Fleming, four looks, 5% two-sided
WORTH_HAVING = 0.10  # half-width of "no difference worth having", in opening probability
LONGEST_LEAD = max(LEADS)
# A fitted coefficient this large (in logits per section or intercept) means the likelihood has
# no maximum: perfect or quasi-perfect separation.
SEPARATION_COEFFICIENT = 15.0
NEWTON_ITERATIONS = 100
NEWTON_TOLERANCE = 1e-9
MAXIMUM_CONDITION_NUMBER = 1e12

VERDICT_DIFFERENCE = "Stop: a difference"
VERDICT_NO_DIFFERENCE = "Stop: no difference worth having"
VERDICT_MAXIMUM = "Stop: the maximum of 60 counted sections, no other rule met"
VERDICT_NOT_ESTIMABLE_AT_MAXIMUM = "Stop: not estimable at the maximum"
VERDICT_CONTINUE = "Continue"

# (book, chapter, word)
WordKey = tuple[str, int, str]


class NotEstimable(Exception):
    """The maximum-likelihood estimate of the lead effect does not exist or is not identified."""


@dataclass(frozen=True)
class FirstMeeting:
    """A word's first meeting in its own section, from the reading log."""

    opened: bool  # its gloss was opened (a lookup or a check)
    time: datetime  # the first review of that occurrence


@dataclass(frozen=True)
class CountedSection:
    book: str
    chapter: int
    sections_before: int
    finished_at: datetime


@dataclass(frozen=True)
class AssignedWord:
    """A tracked word of a counted section, as its assignment logged it."""

    book: str
    chapter: int
    word: str
    lane: str
    first_card: str | None
    lead_sections: int | None
    forecast: float  # the logged chance its gloss is opened at a first meeting
    sections_before: int
    in_text: bool  # drawn from the section's text (not from outside the book)

    @property
    def key(self) -> WordKey:
        return self.book, self.chapter, self.word

    @property
    def is_unit(self) -> bool:
        return self.lane in TIMED_LANES and self.first_card == FIRST_CARD_LEAD

    @property
    def stratum(self) -> int:
        return stratum_of(self.sections_before)

    @property
    def arm(self) -> str:
        """The lead, "after" (a first card after the section) or "none" (lane D)."""
        if self.is_unit:
            return f"lead {self.lead_sections}"
        return "after" if self.lane in TIMED_LANES else "none"


def stratum_of(sections_before: int) -> int:
    """0 for sections_before 0-1, 1 for 2-3, 2 for 4-5, 3 for 6 or more."""
    if sections_before < 0:
        raise ValueError(f"sections_before {sections_before} is negative")
    return min(sections_before // 2, len(LEADS) - 1)


def possible_leads(sections_before: int) -> tuple[int, ...]:
    return LEADS[: stratum_of(sections_before) + 1]


def look_number(counted_sections: int) -> int:
    return min(LOOKS, counted_sections // SECTIONS_PER_LOOK)


def stopping_bound(look: int) -> float:
    return BOUND_CONSTANT * math.sqrt(LOOKS / look)


# ---- reading the log -----------------------------------------------------------------------


def is_this_design(assignment: dict) -> bool:
    """Whether an assignment was drawn under the lead-time design: its settings hold the
    leads. The assignments made before the experiment have no such setting and never count."""
    return "lead_sections" in assignment["settings"]


def _required(record: dict, name: str, context: str):
    if name not in record or (record[name] is None and name in ("word", "lane", "tap_chance")):
        raise ValueError(f"{context}: missing {name!r}")
    return record[name]


def _check_assignment_word(word: dict, event: dict) -> None:
    """Raise unless a logged word is consistent with the design of `assignment.draw_section`."""
    context = f"assignment {event['id']} word {word.get('word')!r}"
    lane = _required(word, "lane", context)
    forecast = _required(word, "tap_chance", context)
    if not isinstance(forecast, int | float) or not 0.0 <= forecast <= 1.0:
        raise ValueError(f"{context}: forecast {forecast!r} is not a probability")
    lane_probabilities = _required(word, "lane_probabilities", context)
    if lane not in lane_probabilities or not math.isclose(sum(lane_probabilities.values()), 1.0):
        raise ValueError(f"{context}: lane probabilities {lane_probabilities!r} do not fit")
    first_card, lead = (
        _required(word, "first_card", context),
        _required(word, "lead_sections", context),
    )
    probability = _required(word, "first_card_probability", context)
    before = event["sections_before"]
    settings = event["settings"]
    if tuple(settings["lead_sections"]) != LEADS:
        raise ValueError(f"{context}: the leads {settings['lead_sections']} are not {LEADS}")
    if lane not in TIMED_LANES:
        if (first_card, lead, probability) != (None, None, None):
            raise ValueError(f"{context}: lane {lane} has a first card draw")
        return
    after = settings["first_card_after_probability"]
    if first_card == FIRST_CARD_AFTER:
        expected = 1.0 if before is None else after
        if lead is not None:
            raise ValueError(f"{context}: an 'after' first card has a lead")
    elif first_card == FIRST_CARD_LEAD:
        if before is None or lead not in possible_leads(before):
            raise ValueError(f"{context}: lead {lead} is not possible with {before} before")
        expected = (1 - after) / len(possible_leads(before))
    else:
        raise ValueError(f"{context}: unknown first card {first_card!r}")
    if probability is None or not math.isclose(probability, expected):
        raise ValueError(f"{context}: first card probability {probability!r}, expected {expected}")


def check_log(events: Sequence[dict]) -> dict:
    """The health of the lanes log: raises on anything malformed, else returns what was
    checked. Replays the log into `LaneState` (an unknown kind or a missing field raises)."""
    ids = [event["id"] for event in events]
    if len(set(ids)) != len(ids):
        raise ValueError("the lanes log has a repeated event id")
    state = LaneState()
    for event in events:
        datetime.fromisoformat(event["time"])
        state.apply(event)
    assignments = [event for event in events if event["kind"] == KIND_ASSIGNMENT]
    sections = [(event["book"], event["chapter"]) for event in assignments]
    if len(set(sections)) != len(sections):
        raise ValueError("a section has more than one assignment")
    of_this_design = [event for event in assignments if is_this_design(event)]
    words = 0
    for event in of_this_design:
        for word in event["words"]:
            _check_assignment_word(word, event)
            words += 1
    ends = {
        (event["book"], event["chapter"])
        for event in events
        if event["kind"] == KIND_BLOCK_START and event["trigger"] == TRIGGER_SECTION_END
    }
    return {
        "events": len(events),
        "events_by_kind": dict(sorted(Counter(event["kind"] for event in events).items())),
        "assignments": len(assignments),
        "assignments_of_an_earlier_design": len(assignments) - len(of_this_design),
        "assignments_of_this_design_with_a_lead_possible": sum(
            event["sections_before"] is not None for event in of_this_design
        ),
        "assigned_words_of_this_design": words,
        "of_those_with_forecast_and_probabilities": words,
        "sections_finished": len(ends),
        "sections_finished_without_assignment": len(ends - set(sections)),
        "sections_of_this_design_finished": len(
            ends & {(event["book"], event["chapter"]) for event in of_this_design}
        ),
        # decided one ahead and sent, then never on screen: the block ended first
        "items_held_ahead_never_shown": sum(s.withdrawn for s in state.showings.values()),
    }


def counted_sections(events: Sequence[dict]) -> list[CountedSection]:
    """The counted sections in the order they were finished (ties: log order)."""
    assigned = {
        (event["book"], event["chapter"]): event
        for event in events
        if event["kind"] == KIND_ASSIGNMENT
    }
    finished: dict[tuple[str, int], datetime] = {}
    for event in events:
        section = (event.get("book"), event.get("chapter"))
        if (
            event["kind"] == KIND_BLOCK_START
            and event["trigger"] == TRIGGER_SECTION_END
            and section not in finished
        ):
            finished[section] = datetime.fromisoformat(event["time"])
    counted = [
        CountedSection(book, chapter, event["sections_before"], finished[book, chapter])
        for (book, chapter), event in assigned.items()
        if is_this_design(event)
        and event["sections_before"] is not None
        and (book, chapter) in finished
    ]
    return sorted(counted, key=lambda section: section.finished_at)


def assigned_words(
    events: Sequence[dict], sections: Sequence[CountedSection]
) -> list[AssignedWord]:
    """Every tracked word of the given counted sections, in section order."""
    assigned = {
        (event["book"], event["chapter"]): event
        for event in events
        if event["kind"] == KIND_ASSIGNMENT
    }
    words = []
    for section in sections:
        for word in assigned[section.book, section.chapter]["words"]:
            words.append(
                AssignedWord(
                    section.book,
                    section.chapter,
                    word["word"],
                    word["lane"],
                    word["first_card"],
                    word["lead_sections"],
                    float(word["tap_chance"]),
                    section.sections_before,
                    word["pool"] == POOL_IN_TEXT,
                )
            )
    return words


def check_units(words: Sequence[AssignedWord]) -> list[AssignedWord]:
    """The units among `words`; raises for a forecast not strictly between 0 and 1 or a lead
    that was not possible in the unit's stratum."""
    units = [word for word in words if word.is_unit]
    for unit in units:
        if not 0.0 < unit.forecast < 1.0:
            raise ValueError(f"unit {unit.key}: forecast {unit.forecast} is not in (0, 1)")
        if unit.lead_sections not in possible_leads(unit.sections_before):
            raise ValueError(
                f"unit {unit.key}: lead {unit.lead_sections} is not possible with "
                f"{unit.sections_before} sections before"
            )
    return units


def first_meetings_from_reading(
    reading_events: Sequence[ReadingEvent],
    words_of_page: Callable[[ReadingEvent], Mapping[str, str]],
) -> dict[WordKey, FirstMeeting]:
    """Each word's first meeting in its own section, from the reviews the reading gives the
    scheduler (`page_reading_reviews`: glossed words and grammar-point members yield none).
    `words_of_page`: a page's "shown" event -> word id -> the distinct word of each content
    occurrence (`reading_evidence.page_words`): a word is the distinct word its card teaches,
    so a meeting with another word of the same spelling is no meeting with it.
    The first meeting is the occurrence whose earliest review is first; it is opened when
    any of its reviews is a tap or a check."""
    from leveler.lanes.reading_reviews import page_reading_reviews

    occurrences: dict[WordKey, dict[tuple[str, str], list]] = {}
    for view in page_views(reading_events):
        for review in page_reading_reviews(view, words_of_page(view.shown)):
            key = review.book, review.chapter, review.word
            occurrences.setdefault(key, {}).setdefault(
                (review.page_view, review.occurrence), []
            ).append(review)
    meetings = {}
    for key, by_occurrence in occurrences.items():
        first = min(by_occurrence.values(), key=lambda reviews: min(r.time for r in reviews))
        meetings[key] = FirstMeeting(
            any(review.outcome != NO_TAP for review in first), min(r.time for r in first)
        )
    return meetings


def words_not_in_their_record(
    words: Sequence[AssignedWord],
    recorded_words: Callable[[str, int], frozenset[str] | None],
) -> set[WordKey]:
    """The words drawn from a section's text that stand at no position of that section's
    per-word record: the code's analysis at the assignment read a word there that the record
    says is another (or cut the text otherwise), so the card taught a word the section does not
    hold and there is no meeting with it to measure. They are left out of every analysis of a
    look and counted (owner's decision of 2026-12-25, before any look).

    `recorded_words(book, chapter)`: the distinct words of the section's per-word records, of
    its present text and of every earlier text it has had; None for a section without a record,
    of which nothing is said here (its words stay in, and a word without a meeting raises).

    The rule reads the record and the assignment only. It never reads an answer, a tap, a
    reading or any other outcome, so it cannot select on what it is used to measure."""
    left_out = set()
    for word in words:
        recorded = recorded_words(word.book, word.chapter) if word.in_text else None
        if recorded is not None and word.word not in recorded:
            left_out.add(word.key)
    return left_out


def _meetings_of(
    words: Sequence[AssignedWord], meetings: Mapping[WordKey, FirstMeeting]
) -> dict[WordKey, FirstMeeting]:
    missing = [word.key for word in words if word.key not in meetings]
    if missing:
        raise ValueError(f"no determinable outcome for {len(missing)} words, first {missing[0]}")
    return {word.key: meetings[word.key] for word in words}


# ---- the primary model ---------------------------------------------------------------------


def _log_likelihood(beta, design, offset, opened) -> float:
    eta = offset + design @ beta
    return float(np.sum(opened * eta - np.logaddexp(0.0, eta)))


def fit_offset_logit(
    offset: np.ndarray, opened: np.ndarray, stratum: np.ndarray, lead_sections: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Maximum likelihood of logit P(opened) = offset + a_stratum + g * lead, by Newton's
    method with step halving. Returns (coefficients, covariance, strata): one intercept per
    stratum in `strata` (sorted), then g last; the covariance is the inverse observed
    information. Raises NotEstimable when the maximum does not exist or g is not identified."""
    strata = sorted(set(stratum.tolist()))
    for level in strata:
        in_stratum = opened[stratum == level]
        if in_stratum.min() == in_stratum.max():
            raise NotEstimable(f"perfect separation: every unit of stratum {level} has one outcome")
    informative = stratum >= 1
    if len(set(lead_sections[informative].tolist())) < 2:
        raise NotEstimable("g is not identified: one lead among the units that can inform it")
    design = np.zeros((len(opened), len(strata) + 1))
    for column, level in enumerate(strata):
        design[stratum == level, column] = 1.0
    design[:, -1] = lead_sections
    beta = np.zeros(design.shape[1])
    likelihood = _log_likelihood(beta, design, offset, opened)
    for _ in range(NEWTON_ITERATIONS):
        probability = expit(offset + design @ beta)
        weights = probability * (1.0 - probability)
        information = design.T @ (design * weights[:, None])
        if np.linalg.cond(information) > MAXIMUM_CONDITION_NUMBER:
            raise NotEstimable("the information matrix is singular")
        step = np.linalg.solve(information, design.T @ (opened - probability))
        scale = 1.0
        while True:
            candidate = _log_likelihood(beta + scale * step, design, offset, opened)
            if candidate >= likelihood - 1e-12 or scale < 1e-8:
                break
            scale /= 2.0
        beta = beta + scale * step
        likelihood = candidate
        if np.abs(beta).max() > SEPARATION_COEFFICIENT:
            raise NotEstimable("the likelihood has no maximum: separation")
        if np.abs(scale * step).max() < NEWTON_TOLERANCE:
            break
    else:
        raise NotEstimable("Newton's method did not converge")
    probability = expit(offset + design @ beta)
    information = design.T @ (design * (probability * (1.0 - probability))[:, None])
    if np.linalg.cond(information) > MAXIMUM_CONDITION_NUMBER:
        raise NotEstimable("the information matrix is singular")
    return beta, np.linalg.inv(information), strata


def primary_analysis(
    offset: np.ndarray,
    opened: np.ndarray,
    stratum: np.ndarray,
    lead_sections: np.ndarray,
    look: int,
) -> dict:
    """The primary analysis of a look from arrays, one entry per unit: z for g, D (lead 6
    against lead 0, over the fitted units of strata with more than one possible lead) with
    its delta-method standard error, and the verdict by the stopping rules."""
    bound = stopping_bound(look)
    result: dict = {"look": look, "bound": bound, "units": int(len(opened))}
    # A stratum whose units all have one outcome: the likelihood only grows as its intercept
    # runs to infinity, where its units say nothing about g. It is left out, and named.
    one_outcome = {
        int(level): {
            "units": int((stratum == level).sum()),
            "opened": bool(opened[stratum == level][0]),
        }
        for level in sorted(set(stratum.tolist()))
        if opened[stratum == level].min() == opened[stratum == level].max()
    }
    fitted = ~np.isin(stratum, list(one_outcome))
    offset, opened, stratum, lead_sections = (
        offset[fitted], opened[fitted], stratum[fitted], lead_sections[fitted]
    )  # fmt: skip
    result |= {
        "units_in_the_fit": int(fitted.sum()),
        "strata_with_one_outcome": {str(level): entry for level, entry in one_outcome.items()},
    }
    try:
        beta, covariance, strata = fit_offset_logit(offset, opened, stratum, lead_sections)
    except NotEstimable as problem:
        result |= {"estimable": False, "reason": str(problem)}
        result["verdict"] = VERDICT_NOT_ESTIMABLE_AT_MAXIMUM if look == LOOKS else VERDICT_CONTINUE
        return result
    slope = beta[-1]
    slope_error = math.sqrt(covariance[-1, -1])
    z = slope / slope_error
    informative = stratum >= 1
    column = np.searchsorted(strata, stratum[informative])
    eta_zero = offset[informative] + beta[column]
    eta_six = eta_zero + 6.0 * slope
    difference = float(np.mean(expit(eta_six) - expit(eta_zero)))
    density_zero = expit(eta_zero) * (1 - expit(eta_zero))
    density_six = expit(eta_six) * (1 - expit(eta_six))
    gradient = np.zeros(len(beta))
    np.add.at(gradient, column, density_six - density_zero)
    gradient /= informative.sum()
    gradient[-1] = 6.0 * density_six.mean()
    difference_error = math.sqrt(float(gradient @ covariance @ gradient))
    interval = (difference - bound * difference_error, difference + bound * difference_error)
    if abs(z) >= bound:
        verdict = VERDICT_DIFFERENCE
    elif -WORTH_HAVING <= interval[0] and interval[1] <= WORTH_HAVING:
        verdict = VERDICT_NO_DIFFERENCE
    else:
        verdict = VERDICT_MAXIMUM if look == LOOKS else VERDICT_CONTINUE
    return result | {
        "estimable": True,
        "reason": None,
        "intercepts": {
            str(level): float(value) for level, value in zip(strata, beta[:-1], strict=True)
        },
        "g_hat": float(slope),
        "g_se": slope_error,
        "z": float(z),
        "difference_hat": difference,
        "difference_se": difference_error,
        "difference_interval": [interval[0], interval[1]],
        "verdict": verdict,
    }


# ---- secondary tables ----------------------------------------------------------------------


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """The Wilson score interval of a proportion; None for no observations."""
    if total == 0:
        return None
    share = successes / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    half /= 1 + z * z / total
    return centre - half, centre + half


def _proportion_row(label: str, successes: int, total: int) -> dict:
    interval = wilson_interval(successes, total)
    return {
        "group": label,
        "n": total,
        "successes": successes,
        "proportion": successes / total if total else None,
        "wilson_95": list(interval) if interval else None,
    }


def _arm_order(arm: str) -> tuple[int, int]:
    if arm.startswith("lead "):
        return 0, int(arm.split()[1])
    return {"after": (1, 0), "none": (2, 0)}[arm]


def _probe_results(state: LaneState, words: Sequence[AssignedWord]) -> dict[WordKey, bool]:
    """For each word with a probe answer, whether its earliest one was known on every tap."""
    wanted = {word.word: word.key for word in words}
    earliest = {}
    for showing in state.showings.values():
        is_probe = showing.item == ITEM_PROBE or (showing.item == ITEM_CARD and showing.probe)
        if not (is_probe and showing.done and showing.word in wanted):
            continue
        if showing.answer_scale != FOUR_BUTTON_SCALE:
            raise ValueError(f"probe {showing.id} of {showing.word!r} is on a retired scale")
        if showing.word not in earliest or showing.shown_at < earliest[showing.word].shown_at:
            earliest[showing.word] = showing
    return {
        wanted[word]: showing.answer == "known" and showing.self_grade in (None, "known")
        for word, showing in earliest.items()
    }


def secondary_tables(
    words: Sequence[AssignedWord],
    meetings: Mapping[WordKey, FirstMeeting],
    state: LaneState,
) -> dict:
    """The secondary tables of a look, over the words of its sections (all lanes B, C, D)."""
    words = [word for word in words if word.lane in (*TIMED_LANES, LANE_D)]
    by_key = _meetings_of(words, meetings)
    arms = sorted({word.arm for word in words}, key=_arm_order)

    def opened_row(label: str, group: Sequence[AssignedWord]) -> dict:
        return _proportion_row(label, sum(by_key[word.key].opened for word in group), len(group))

    units = [word for word in words if word.is_unit]
    without = [word for word in words if not word.is_unit]
    card_before = [
        opened_row("card before the meeting (lane B/C lead)", units),
        opened_row("no card before (lane B/C after, lane D)", without),
    ]
    by_arm = [opened_row(arm, [word for word in words if word.arm == arm]) for arm in arms]
    by_lane = [
        opened_row(f"lane {lane} (lead units)", [unit for unit in units if unit.lane == lane])
        for lane in (LANE_B, LANE_C)
    ]
    probes = _probe_results(state, words)
    probe_rows = []
    for arm in arms:
        answered = [word.key for word in words if word.arm == arm and word.key in probes]
        probe_rows.append(_proportion_row(arm, sum(probes[key] for key in answered), len(answered)))
    seconds = _seconds_rows(
        [word for word in words if word.lane in TIMED_LANES], by_key, state, arms
    )
    return {
        "opened_by_card_before_the_meeting": card_before,
        "opened_by_arm": by_arm,
        "opened_by_lane": by_lane,
        "delayed_probe_known_by_arm": probe_rows,
        "card_seconds_by_arm": seconds,
    }


def _seconds_rows(
    words: Sequence[AssignedWord],
    meetings: Mapping[WordKey, FirstMeeting],
    state: LaneState,
    arms: Sequence[str],
) -> list[dict]:
    """Mean seconds on the word's cards (finished showings) before the first meeting and in all."""
    showings: dict[str, list] = {}
    for showing in state.showings.values():
        if showing.item == ITEM_CARD and showing.done:
            showings.setdefault(showing.word, []).append(showing)
    rows = []
    for arm in arms:
        group = [word for word in words if word.arm == arm]
        if not group:
            continue
        before, total = [], []
        for word in group:
            cards = showings.get(word.word, [])
            met = meetings[word.key].time
            before.append(sum(s.seconds_on_screen for s in cards if s.shown_at < met))
            total.append(sum(s.seconds_on_screen for s in cards))
        rows.append(
            {
                "group": arm,
                "n": len(group),
                "mean_seconds_before_the_meeting": float(np.mean(before)),
                "mean_seconds_in_all": float(np.mean(total)),
            }
        )
    return rows


# ---- one look ------------------------------------------------------------------------------


def lead_time_look(
    lane_events: Sequence[dict],
    read_first_meetings: Callable[[], Mapping[WordKey, FirstMeeting]],
    recorded_words: Callable[[str, int], frozenset[str] | None],
) -> dict:
    """The report of the experiment as it stands. `read_first_meetings` is called only when
    the look number is at least 1, never for the counts and health checks of look 0.
    `recorded_words`: see `words_not_in_their_record`; the words it leaves out are in none of
    the look's analyses, and the report says how many they are over all counted sections."""
    health = check_log(lane_events)
    sections = counted_sections(lane_events)
    look = look_number(len(sections))
    everything = assigned_words(lane_events, sections)
    left_out = words_not_in_their_record(everything, recorded_words)
    units_everywhere = check_units(everything)
    counts = {
        "units_per_stratum": dict(
            sorted(Counter(str(unit.stratum) for unit in units_everywhere).items())
        ),
        "units_per_lead": dict(
            sorted(Counter(str(unit.lead_sections) for unit in units_everywhere).items())
        ),
        "words_per_lane_and_first_card": dict(
            sorted(Counter(f"{word.lane}/{word.first_card}" for word in everything).items())
        ),
        "words_left_out_not_in_their_sections_record": len(left_out),
    }
    report: dict = {
        "counted_sections": len(sections),
        "look": look,
        "sections_in_the_look": SECTIONS_PER_LOOK * look,
        "counts": counts,
        "health": health,
        "primary": None,
        "secondary": None,
    }
    if look == 0:
        return report
    looked_at = sections[: SECTIONS_PER_LOOK * look]
    words = [word for word in assigned_words(lane_events, looked_at) if word.key not in left_out]
    units = check_units(words)
    meetings = read_first_meetings()
    unit_meetings = _meetings_of(units, meetings)
    report["primary"] = primary_analysis(
        np.array([math.log(unit.forecast / (1 - unit.forecast)) for unit in units]),
        np.array([float(unit_meetings[unit.key].opened) for unit in units]),
        np.array([unit.stratum for unit in units]),
        np.array([float(unit.lead_sections) for unit in units]),
        look,
    )
    state = LaneState()
    for event in lane_events:
        state.apply(event)
    report["secondary"] = secondary_tables(words, meetings, state)
    return report


# ---- text ----------------------------------------------------------------------------------


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(str(cell)) for cell in column) for column in zip(headers, *rows, strict=True)]
    lines = [
        "  ".join(
            str(cell).ljust(width) if index == 0 else str(cell).rjust(width)
            for index, (cell, width) in enumerate(zip(row, widths, strict=True))
        )
        for row in (headers, *rows)
    ]
    lines.insert(1, "  ".join("-" * width for width in widths))
    return "\n".join(lines)


def _number(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _proportion_table(rows: Sequence[dict]) -> str:
    return _table(
        ["group", "n", "count", "proportion", "95% Wilson low", "high"],
        [
            [
                row["group"],
                str(row["n"]),
                str(row["successes"]),
                _number(row["proportion"]),
                _number(row["wilson_95"][0]) if row["wilson_95"] else "-",
                _number(row["wilson_95"][1]) if row["wilson_95"] else "-",
            ]
            for row in rows
        ],
    )


def format_report(report: dict) -> str:
    """The report as plain text with aligned tables."""
    counts = report["counts"]
    out = [
        "Card lead-time experiment: look report",
        f"counted sections N = {report['counted_sections']}",
        f"look number k = min(4, N // 15) = {report['look']}"
        f" (outcomes of the first {report['sections_in_the_look']} counted sections)",
        "",
        "Units (lane B or C words with a lead), all counted sections",
        _table(
            ["stratum (sections_before)", "units"],
            [
                [f"{key} ({('0-1', '2-3', '4-5', '6+')[int(key)]})", str(n)]
                for key, n in counts["units_per_stratum"].items()
            ],
        ),
        "",
        _table(
            ["lead (sections)", "units"], [[k, str(n)] for k, n in counts["units_per_lead"].items()]
        ),
        "",
        "Tracked words per lane and first card, all counted sections",
        _table(
            ["lane/first_card", "words"],
            [[k, str(n)] for k, n in counts["words_per_lane_and_first_card"].items()],
        ),
        "",
        "Words left out of every analysis of a look, all counted sections: "
        f"{counts['words_left_out_not_in_their_sections_record']} (drawn from their section's "
        "text but at no position of its per-word record: no meeting to measure; decided from "
        "the record and the assignment alone)",
        "",
        "Health checks of the lanes log (all passed; a failure raises)",
        _table(
            ["check", "value"],
            [[k, str(v)] for k, v in report["health"].items() if k != "events_by_kind"],
        ),
        "",
        _table(
            ["event kind", "events"],
            [[k, str(n)] for k, n in report["health"].get("events_by_kind", {}).items()],
        ),
    ]
    primary = report["primary"]
    if primary is None:
        out += ["", "Look 0: no outcome is read or computed."]
        return "\n".join(out) + "\n"
    out += [
        "",
        f"PRIMARY: logit P(opened) = logit(p) + a_stratum + g * lead, look {primary['look']}",
        f"units = {primary['units']}, of which in the fit = {primary['units_in_the_fit']}, "
        f"stopping bound b_k = {primary['bound']:.3f}",
    ]
    for level, entry in primary["strata_with_one_outcome"].items():
        out.append(
            f"stratum {level} left out of the fit: all {entry['units']} units "
            f"{'opened' if entry['opened'] else 'did not open'} the gloss (no information on g)"
        )
    if primary["estimable"]:
        low, high = primary["difference_interval"]
        out += [
            _table(
                ["quantity", "value"],
                [
                    ["g_hat (logit per section)", _number(primary["g_hat"], 4)],
                    ["SE(g_hat)", _number(primary["g_se"], 4)],
                    ["z = g_hat / SE", _number(primary["z"])],
                    [
                        "D_hat (lead 6 minus lead 0, probability)",
                        _number(primary["difference_hat"], 4),
                    ],
                    ["SE(D_hat), delta method", _number(primary["difference_se"], 4)],
                    ["D_hat -/+ b_k * SE", f"[{low:.4f}, {high:.4f}]"],
                ]
                + [[f"intercept a_{k}", _number(v, 4)] for k, v in primary["intercepts"].items()],
            ),
        ]
    else:
        out.append(f"not estimable at this look: {primary['reason']}")
    out += [f"verdict: {primary['verdict']}", ""]
    secondary = report["secondary"]
    out.append("SECONDARY, never stops the experiment (same sections as the primary analysis)")
    for title, name in (
        (
            "Gloss opened at the first meeting: a card before the meeting against none",
            "opened_by_card_before_the_meeting",
        ),
        ("Gloss opened at the first meeting, by arm (lane D words are 'none')", "opened_by_arm"),
        ("Gloss opened at the first meeting: lane B against lane C", "opened_by_lane"),
        (
            "Delayed probe known on every tap (earliest probe answer), by arm",
            "delayed_probe_known_by_arm",
        ),
    ):
        out += ["", title, _proportion_table(secondary[name])]
    out += [
        "",
        "Seconds on the word's cards (mean per word of the arm; lane B and C words)",
        _table(
            ["arm", "words", "before the meeting", "in all"],
            [
                [
                    row["group"],
                    str(row["n"]),
                    _number(row["mean_seconds_before_the_meeting"], 1),
                    _number(row["mean_seconds_in_all"], 1),
                ]
                for row in secondary["card_seconds_by_arm"]
            ],
        ),
    ]
    return "\n".join(out) + "\n"
