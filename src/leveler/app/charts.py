"""Vega-Lite chart specifications for the results page, built from plain numbers.

One function per chart; the rows come from `results.py` and `progress.py`. Everything is computed on
the server; the browser only draws these specifications. Look and feel (colours, legend, fonts, tap
behaviour) come from `chart_theme`, not from here.
"""

from __future__ import annotations

from datetime import datetime

from leveler.app.chart_theme import (
    ACCENT,
    MUTED,
    SCALE_LABELS,
    answer_colour_encoding,
    log_rank_axis,
    tappable_points,
    themed,
)

RANK_LIMIT = 100_000
DOMAIN_MARGIN = 0.7  # the x axis starts at this share of the lowest answered rank
SMALL_HEIGHT = 200


def chance_known_chart(curve: list[dict], answered: list[dict]) -> dict:
    """The chance known against frequency rank (log axis).

    `curve` rows: rank, chance (binned means over the dictionary words of the page). `answered`
    rows: rank, answer (the label of the latest answer on its own scale), scale (that scale's
    label), height (the word's chance known plus a little jitter), details (text shown when a dot
    is tapped). A dot is a circle for an answer on four buttons and a square for one on three, so
    the two scales are never one mark.
    """
    lowest = min((row["rank"] for row in answered), default=100)
    rank_axis = log_rank_axis(max(1.0, DOMAIN_MARGIN * lowest), RANK_LIMIT)
    chance_axis = {
        "type": "quantitative",
        "scale": {"domain": [-0.04, 1.04]},
        "axis": {"values": [0, 0.25, 0.5, 0.75, 1], "format": ".2~f", "title": "chance known"},
    }
    dots = tappable_points(
        "answered",
        answered,
        {
            "x": rank_axis,
            "y": {"field": "height", **chance_axis},
            "color": answer_colour_encoding({row["answer"] for row in answered}),
            "shape": {
                "field": "scale",
                "type": "nominal",
                "scale": {"domain": list(SCALE_LABELS.values()), "range": ["circle", "square"]},
                "legend": None,
            },
        },
    )
    line = {
        "data": {"values": curve},
        "mark": {"type": "line", "color": ACCENT, "clip": True},
        "encoding": {"x": rank_axis, "y": {"field": "chance", **chance_axis}},
    }
    return themed({**dots, "layer": [line, *dots["layer"]]})


def band_counts_chart(rows: list[dict]) -> dict:
    """Stacked counts of answers per rank band, one stack per answer scale side by side (four
    buttons left, three right), so answers of the two scales are never stacked together. Rows:
    band (short label), scale (label), answer (label on its scale), count, answer_order."""
    scales = [label for label in SCALE_LABELS.values() if any(r["scale"] == label for r in rows)]
    return themed(
        {
            "data": {"values": rows},
            "mark": "bar",
            "encoding": {
                "x": {
                    "field": "band",
                    "type": "ordinal",
                    "sort": list(dict.fromkeys(row["band"] for row in rows)),
                    "axis": {"title": "frequency rank band", "labelAngle": -35},
                },
                "xOffset": {"field": "scale", "type": "nominal", "sort": scales},
                "y": {"field": "count", "type": "quantitative", "title": "answers"},
                "color": answer_colour_encoding({row["answer"] for row in rows}),
                "order": {"field": "answer_order", "type": "quantitative"},
            },
        },
        height=240,
    )


def _day_axis(rows: list[dict]) -> dict:
    """x encoding for the `day` of `rows`, in order of time, ticked by days, weeks or months so that
    no date comes twice."""
    first, last = (datetime.fromisoformat(row["day"]) for row in (rows[0], rows[-1]))
    length = (last - first).days
    interval = "day" if length <= 10 else "week" if length <= 90 else "month"
    return {
        "field": "day",
        "type": "temporal",
        "axis": {
            "title": "study day",
            "format": "%-d %b",
            "tickCount": {"interval": interval, "step": 1},
            "grid": False,
        },
    }


def day_bars_chart(rows: list[dict], field: str, title: str) -> dict:
    """One bar a study day. Rows: day, `field`; `title` says what one counted thing is."""
    day = {**_day_axis(rows), "timeUnit": "yearmonthdate"}
    return themed(
        {
            "data": {"values": rows},
            "mark": {"type": "bar", "color": ACCENT},
            "encoding": {"x": day, "y": {"field": field, "type": "quantitative", "title": title}},
        },
        height=SMALL_HEIGHT,
    )


def day_line_chart(rows: list[dict], field: str, title: str, from_zero: bool) -> dict:
    """A line over the study days, with a dot on each day that has a row."""
    amount = {
        "field": field,
        "type": "quantitative",
        "title": title,
        "scale": {"zero": from_zero},
    }
    return themed(
        {
            "data": {"values": rows},
            "mark": {"type": "line", "color": ACCENT, "point": {"color": ACCENT}},
            "encoding": {"x": _day_axis(rows), "y": amount},
        },
        height=SMALL_HEIGHT,
    )


def view_lengths_chart(rows: list[dict]) -> dict:
    """A histogram of seconds on screen. Rows: start, end (seconds), views; the last one holds the
    longer ones too, and its label says so."""
    last = rows[-1]["start"]
    seconds = {
        "field": "start",
        "type": "quantitative",
        "bin": "binned",
        "scale": {"domain": [0, rows[-1]["end"]], "nice": False},
        "axis": {
            "title": "seconds a page was on screen",
            "values": list(range(0, last + 1, 30)),
            "labelExpr": f"datum.value === {last} ? '{last}+' : datum.value",
            "grid": False,
        },
    }
    return themed(
        {
            "data": {"values": rows},
            "mark": {"type": "bar", "color": ACCENT},
            "encoding": {
                "x": seconds,
                "x2": {"field": "end"},
                "y": {"field": "views", "type": "quantitative", "title": "page views"},
            },
        },
        height=SMALL_HEIGHT,
    )


def test_calibration_chart(rows: list[dict]) -> dict:
    """The share of tests answered known against the chance known forecast, with its 95% interval;
    on the dashed line the two are equal. Rows: forecast, known, low, high."""

    def share(field: str, title: str) -> dict:
        axis = {"values": [0, 0.25, 0.5, 0.75, 1], "format": ".2~f", "title": title}
        return {"field": field, "type": "quantitative", "scale": {"domain": [0, 1]}, "axis": axis}

    forecast = share("forecast", "chance known, forecast before the test")
    known = "share of tests answered known"
    equal = {
        "data": {"values": [{"forecast": end, "known": end} for end in (0, 1)]},
        "mark": {"type": "line", "color": MUTED, "strokeDash": [4, 4], "strokeWidth": 1},
        "encoding": {"x": forecast, "y": share("known", known)},
    }
    interval = {
        "mark": {"type": "rule", "color": ACCENT},
        "encoding": {"x": forecast, "y": share("low", known), "y2": {"field": "high"}},
    }
    dots = {
        "mark": {"type": "point", "color": ACCENT, "opacity": 1, "size": 70},
        "encoding": {"x": forecast, "y": share("known", known)},
    }
    return themed({"data": {"values": rows}, "layer": [equal, interval, dots]})


def words_by_band_chart(rows: list[dict]) -> dict:
    """Words known per rank band. Rows: band (short label), words."""
    band = {
        "field": "band",
        "type": "ordinal",
        "sort": [row["band"] for row in rows],
        "axis": {"title": "frequency rank band", "labelAngle": -35},
    }
    return themed(
        {
            "data": {"values": rows},
            "mark": {"type": "bar", "color": ACCENT},
            "encoding": {
                "x": band,
                "y": {"field": "words", "type": "quantitative", "title": "words known"},
            },
        },
        height=SMALL_HEIGHT,
    )
