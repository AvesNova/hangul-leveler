"""Vega-Lite chart specifications for the results page, built from plain numbers.

Everything is computed on the server; the browser only draws these specifications. Look and
feel (colours, legend, fonts, tap behaviour) come from `chart_theme`, not from here.
"""

from __future__ import annotations

from leveler.app.chart_theme import (
    ACCENT,
    SCALE_LABELS,
    answer_colour_encoding,
    log_rank_axis,
    tappable_points,
    themed,
)

RANK_LIMIT = 100_000
DOMAIN_MARGIN = 0.7  # the x axis starts at this share of the lowest answered rank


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
