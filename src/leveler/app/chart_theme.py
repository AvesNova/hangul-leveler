"""The one look of the app: colours, font, and the Vega-Lite theme every chart uses.

Edit here to change it everywhere. `css_variables()` hands the palettes to the page stylesheet
(injected in the base template), so charts and quiz buttons never disagree; both light and dark
are defined here. Legend position: `CHART_CONFIG["legend"]["orient"]`. Answer colours and labels:
`PALETTES` and `ANSWER_LABELS`.
"""

from __future__ import annotations

from leveler.learner.occasions import ANSWER_CLASSES

VEGA_LITE_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"

FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"

# Both palettes, defined once. The page stylesheet gets them as CSS variables (light by default,
# dark under the phone's `prefers-color-scheme: dark`); chart specifications refer to colours by
# the same variable names (`INK` = "var(--ink)") and `resolve_colours` fills in the scheme.
PALETTES = {
    "light": {
        "ink": "#1d2b36",
        "paper": "#fbfaf7",
        "surface": "#ffffff",  # cards and option buttons
        "accent": "#264653",
        "on-accent": "#ffffff",
        "muted": "#6b7780",
        "line": "#d9d6cf",
        "know": "#2a9d8f",
        "unsure": "#e9c46a",
        "dont-know": "#e76f51",
        "made-up": "#7b6fa8",
        "on-answer": "#ffffff",  # text on the know / don't know buttons
        "on-unsure": "#1d2b36",
    },
    "dark": {
        "ink": "#e8e6e1",
        "paper": "#14181c",
        "surface": "#1f262c",
        "accent": "#6fb0c4",
        "on-accent": "#10181c",
        "muted": "#9aa5ad",
        "line": "#343d44",
        "know": "#2f9e90",
        "unsure": "#d9b24f",
        "dont-know": "#d9604a",
        "made-up": "#9b8fd0",
        "on-answer": "#ffffff",
        "on-unsure": "#14181c",
    },
}
SCHEMES = tuple(PALETTES)


def colour(name: str) -> str:
    """A palette colour as a token that `resolve_colours` replaces and CSS understands."""
    return f"var(--{name})"


INK, ACCENT, MUTED, LINE = (colour(name) for name in ("ink", "accent", "muted", "line"))

# Answer name (as in the observation log) -> label shown to the learner.
ANSWER_LABELS = {
    "know": "know",
    "unsure": "familiar",
    "dont_know": "new",
    "made_up": "made up",
}


# The reveal shows the two responses for the question actually asked.
SELF_GRADE_LABELS = {
    "match": "Match",
    "miss": "Miss",
    "recognized": "Recognized",
    "unrecognized": "New",
}


def answer_label(answer: str) -> str:
    return ANSWER_LABELS[answer]


def answer_colour(answer: str) -> str:
    return colour(answer.replace("_", "-"))


ANSWER_COLOUR_SCALE = {
    "domain": [answer_label(a) for a in ANSWER_CLASSES],
    "range": [answer_colour(a) for a in ANSWER_CLASSES],
}
# Encoding for a field holding answer labels (`answer_label`).
ANSWER_COLOUR = {"field": "answer", "type": "nominal", "scale": ANSWER_COLOUR_SCALE}

CHART_CONFIG = {
    "font": FONT,
    "background": None,
    "padding": {"left": 4, "right": 10, "top": 26, "bottom": 4},  # top: the details line
    "view": {"stroke": None},
    "axis": {
        "labelFontSize": 11,
        "titleFontSize": 12,
        "titleFontWeight": "normal",
        "labelColor": MUTED,
        "titleColor": INK,
        "gridColor": LINE,
        "domainColor": LINE,
        "tickColor": LINE,
        "labelOverlap": True,
    },
    "legend": {
        "orient": "bottom",
        "direction": "horizontal",
        "title": None,
        "labelFontSize": 12,
        "labelColor": INK,
        "symbolType": "circle",
        "symbolSize": 90,
        "columnPadding": 10,
        "padding": 0,
        "offset": 8,
    },
    "line": {"color": ACCENT, "strokeWidth": 2.5},
    "text": {"color": INK},
    "point": {"filled": True, "size": 40, "opacity": 0.7},
    "bar": {"binSpacing": 2},
}
CHART_SIZE = {
    "width": "container",
    "height": 280,
    "autosize": {"type": "fit", "contains": "padding"},
}


def css_variables() -> str:
    """The palettes and font as CSS variables: light on `:root`, dark when the phone asks."""

    def rule(scheme: str) -> str:
        variables = "".join(f"--{name}:{value};" for name, value in PALETTES[scheme].items())
        return f":root{{{variables}color-scheme:{scheme}}}"

    return (
        f":root{{--font:{FONT}}}{rule('light')}"
        f"@media (prefers-color-scheme: dark){{{rule('dark')}}}"
    )


def resolve_colours(specification, scheme: str):
    """A copy of a chart specification with every colour token replaced by `scheme`'s colour."""
    palette = PALETTES[scheme]
    if isinstance(specification, dict):
        return {key: resolve_colours(value, scheme) for key, value in specification.items()}
    if isinstance(specification, list):
        return [resolve_colours(value, scheme) for value in specification]
    if isinstance(specification, str) and specification.startswith("var(--"):
        return palette[specification[len("var(--") : -1]]
    return specification


def themed(spec: dict, height: int | None = None) -> dict:
    """A complete specification: `spec` with the schema, container width and the shared config."""
    full = {"$schema": VEGA_LITE_SCHEMA, **CHART_SIZE, "config": CHART_CONFIG, **spec}
    if height is not None:
        full["height"] = height
    return full


def short_number(value: int) -> str:
    """1000 -> '1k', 100000 -> '100k', 250 -> '250' (the Python twin of RANK_LABEL_EXPRESSION)."""
    return f"{value // 1000}k" if value >= 1000 and value % 1000 == 0 else str(value)


RANK_LABEL_EXPRESSION = "datum.value >= 1000 ? (datum.value / 1000) + 'k' : datum.value"


def log_rank_axis(low: float, high: float, title: str = "frequency rank") -> dict:
    """x encoding for frequency rank on a log scale from `low` to `high`, labelled at powers of
    ten only (100, 1k, 10k, 100k)."""
    powers = []
    power = 1
    while power <= high:
        if power >= low:
            powers.append(power)
        power *= 10
    return {
        "field": "rank",
        "type": "quantitative",
        "scale": {"type": "log", "domain": [low, high], "nice": False},
        "axis": {"values": powers, "labelExpr": RANK_LABEL_EXPRESSION, "title": title},
    }


def tappable_points(
    name: str, rows: list[dict], encoding: dict, details_field: str = "details"
) -> dict:
    """Dots that a tap (or click) selects, for any scatter chart.

    Tapping anywhere selects the nearest dot (not only a dot under the finger); the selected dot
    is outlined and its `details_field` text is shown on a fixed line above the plot, instead of
    a hover tooltip hidden under the finger. The page's `chart_taps.js` does the selecting (it
    sets the `picked` parameter to a row's `dot_id`). Returns {"datasets": ..., "layer": [...]}
    to merge into a specification; `encoding` holds x, y and optionally colour and size.
    """
    selected = {"test": "datum.dot_id === picked"}
    highlight = {
        "stroke": {"condition": {**selected, "value": INK}, "value": None},
        "strokeWidth": {"condition": {**selected, "value": 3}, "value": 0},
        "opacity": {"condition": {**selected, "value": 1}, "value": 0.7},
    }
    dots = {
        "data": {"name": name},
        "mark": {"type": "point", "filled": True},
        "encoding": {**encoding, **highlight},
    }
    details = {
        "data": {"name": name},
        "transform": [{"filter": selected["test"]}],
        "mark": {"type": "text", "align": "left", "baseline": "bottom", "fontSize": 12},
        "encoding": {
            "x": {"value": 0},
            "y": {"value": -8},
            "text": {"field": details_field},
            "color": {"value": INK},
        },
    }
    numbered = [{**row, "dot_id": number} for number, row in enumerate(rows)]
    return {
        "datasets": {name: numbered},
        "params": [{"name": "picked", "value": -1}],
        "layer": [dots, details],
    }
