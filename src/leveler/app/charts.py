"""Vega-Lite chart specifications for the results page, built from plain numbers.

Everything is computed on the server; the browser only draws these specifications. Look and
feel (colours, legend, fonts, tap behaviour) come from `chart_theme`, not from here.
"""

from __future__ import annotations

from leveler.app.chart_theme import (
    ACCENT,
    ANSWER_COLOUR,
    MUTED,
    log_rank_axis,
    tappable_points,
    themed,
)

RANK_LIMIT = 100_000
DOMAIN_MARGIN = 0.7  # the x axis starts at this share of the lowest answered rank


def prior_curve_chart(curve: list[dict], answered: list[dict]) -> dict:
    """P(known) against frequency rank (log axis).

    `curve` rows: rank, probability (binned mean of the model's prior). `answered` rows: rank,
    answer (label), probability (the word's posterior P(known)), height (probability plus a
    little jitter), details (text shown when a dot is tapped).
    """
    lowest = min((row["rank"] for row in answered), default=100)
    rank_axis = log_rank_axis(max(1.0, DOMAIN_MARGIN * lowest), RANK_LIMIT)
    probability_axis = {
        "type": "quantitative",
        "scale": {"domain": [-0.04, 1.04]},
        "axis": {"values": [0, 0.25, 0.5, 0.75, 1], "format": ".2~f", "title": "P(known)"},
    }
    dots = tappable_points(
        "answered",
        answered,
        {
            "x": rank_axis,
            "y": {"field": "height", **probability_axis},
            "color": ANSWER_COLOUR,
        },
    )
    line = {
        "data": {"values": curve},
        "mark": {"type": "line", "color": ACCENT, "clip": True},
        "encoding": {"x": rank_axis, "y": {"field": "probability", **probability_axis}},
    }
    return themed({**dots, "layer": [line, *dots["layer"]]})


def band_counts_chart(rows: list[dict]) -> dict:
    """Stacked counts of answers per rank band. Rows: band (short label), answer (label), count,
    answer_order."""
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
                "y": {"field": "count", "type": "quantitative", "title": "answers"},
                "color": ANSWER_COLOUR,
                "order": {"field": "answer_order", "type": "quantitative"},
            },
        },
        height=240,
    )


def calibration_chart(rows: list[dict]) -> dict:
    """Predicted against observed share of "know" answers per band.

    Rows: predicted, observed, n, details (text shown when a dot is tapped)."""
    axis = {"type": "quantitative", "scale": {"domain": [0, 1]}}
    diagonal = {
        "data": {"values": [{"value": 0}, {"value": 1}]},
        "mark": {"type": "line", "color": MUTED, "strokeDash": [4, 4], "strokeWidth": 1.5},
        "encoding": {"x": {"field": "value", **axis}, "y": {"field": "value", **axis}},
    }
    dots = tappable_points(
        "bands",
        rows,
        {
            "x": {"field": "predicted", **axis, "title": "predicted share answering know"},
            "y": {"field": "observed", **axis, "title": "observed share"},
            "size": {"field": "n", "type": "quantitative", "legend": None},
            "color": {"value": ACCENT},
        },
    )
    return themed({**dots, "layer": [diagonal, *dots["layer"]]})
