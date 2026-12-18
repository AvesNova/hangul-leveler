"""Vega-Lite chart specifications for the results page, built from plain numbers.

Everything is computed on the server; the browser only draws these specifications. Look and
feel (colours, legend, fonts, tap behaviour) come from `chart_theme`, not from here.
"""

from __future__ import annotations

from leveler.app.chart_theme import (
    ACCENT,
    MUTED,
    SCALE_LABELS,
    answer_colour,
    answer_colour_encoding,
    log_rank_axis,
    tappable_points,
    themed,
)

# The colour of each calibration reading (model_checks.top_tap_readings and
# channel_predictions.self_grade_readings name them): the four-button readings, then the
# three-button ones of older answers.
CALIBRATION_COLOURS = {
    'four-button first tap "known"': ACCENT,
    'second tap "Known"': answer_colour("guess"),
    'first tap "know"': MUTED,
    'reveal "Match"': answer_colour("know"),
    'reveal "Recognized"': answer_colour("familiar"),
}
RANK_LIMIT = 100_000
DOMAIN_MARGIN = 0.7  # the x axis starts at this share of the lowest answered rank


def recall_curve_chart(curve: list[dict], answered: list[dict]) -> dict:
    """theta against frequency rank (log axis), with the three class probabilities.

    `curve` rows: rank, recall (theta), unknown, learning, known (binned means over the top
    100,000 words). `answered` rows: rank, answer (the label of the latest answer on its own
    scale), scale (that scale's label), probability (the word's theta), height (probability plus
    a little jitter), details (text shown when a dot is tapped). A dot is a circle for an answer
    on four buttons and a square for one on three, so the two scales are never one mark. The
    class lines use the answer colours: known like "known", learning like "familiar", unknown
    like "unknown".
    """
    lowest = min((row["rank"] for row in answered), default=100)
    rank_axis = log_rank_axis(max(1.0, DOMAIN_MARGIN * lowest), RANK_LIMIT)
    probability_axis = {
        "type": "quantitative",
        "scale": {"domain": [-0.04, 1.04]},
        "axis": {"values": [0, 0.25, 0.5, 0.75, 1], "format": ".2~f", "title": "probability"},
    }
    dots = tappable_points(
        "answered",
        answered,
        {
            "x": rank_axis,
            "y": {"field": "height", **probability_axis},
            "color": answer_colour_encoding({row["answer"] for row in answered}),
            "shape": {
                "field": "scale",
                "type": "nominal",
                "scale": {"domain": list(SCALE_LABELS.values()), "range": ["circle", "square"]},
                "legend": None,
            },
        },
    )
    lines = [
        {
            "data": {"values": curve},
            "mark": {"type": "line", "color": colour, "clip": True, **style},
            "encoding": {"x": rank_axis, "y": {"field": field, **probability_axis}},
        }
        for field, colour, style in (
            ("unknown", answer_colour("new"), {"strokeDash": [5, 3], "strokeWidth": 1.5}),
            ("learning", answer_colour("familiar"), {"strokeDash": [5, 3], "strokeWidth": 1.5}),
            ("known", answer_colour("know"), {"strokeDash": [5, 3], "strokeWidth": 1.5}),
            ("recall", ACCENT, {}),
        )
    ]
    return themed({**dots, "layer": [*lines, *dots["layer"]]})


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


def calibration_chart(rows: list[dict]) -> dict:
    """Predicted against observed share per band for the first tap and the taps after the
    reveal, each reading of each scale in its own colour.

    Rows: reading, predicted, observed, n, details (text shown when a dot is tapped)."""
    present = {row["reading"] for row in rows}
    colours = {reading: c for reading, c in CALIBRATION_COLOURS.items() if reading in present}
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
            "x": {"field": "predicted", **axis, "title": "predicted share"},
            "y": {"field": "observed", **axis, "title": "observed share"},
            "size": {"field": "n", "type": "quantitative", "legend": None},
            "color": {
                "field": "reading",
                "type": "nominal",
                "scale": {"domain": list(colours), "range": list(colours.values())},
                # One column and room for the longest reading: it fits a phone in full.
                "legend": {"columns": 1, "labelLimit": 260},
            },
        },
    )
    return themed({**dots, "layer": [diagonal, *dots["layer"]]})
