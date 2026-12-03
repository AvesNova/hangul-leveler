"""The Jinja2 environment shared by every page; it injects the theme's CSS variables."""

from __future__ import annotations

from pathlib import Path

from fastapi.templating import Jinja2Templates

from leveler.app.chart_theme import ANSWER_LABELS, SELF_GRADE_LABELS, css_variables

templates = Jinja2Templates(directory=Path(__file__).parent / "templates")
templates.env.globals["theme_css"] = css_variables()
templates.env.globals["answer_labels"] = ANSWER_LABELS
templates.env.globals["self_grade_labels"] = SELF_GRADE_LABELS
