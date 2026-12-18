"""The Jinja2 environment shared by every page; it injects the theme's CSS variables."""

from __future__ import annotations

from pathlib import Path

from fastapi.templating import Jinja2Templates

from leveler.app.assets import asset_url, asset_version, import_map
from leveler.app.chart_theme import PALETTES, SELF_GRADE_LABELS, css_variables
from leveler.lanes.memory import RECALL_ANSWER_LABELS
from leveler.learner.observations import THREE_BUTTON_ANSWERS

templates = Jinja2Templates(directory=Path(__file__).parent / "templates")
templates.env.globals["theme_css"] = css_variables()
templates.env.globals["palettes"] = PALETTES  # for the theme-color meta tags
# Called in the templates, so each page gets the version of the files as they are now.
templates.env.globals["asset_url"] = asset_url
templates.env.globals["asset_version"] = asset_version
templates.env.globals["import_map"] = import_map
templates.env.globals["answers"] = THREE_BUTTON_ANSWERS
templates.env.globals["self_grade_labels"] = SELF_GRADE_LABELS
templates.env.globals["recall_answer_labels"] = RECALL_ANSWER_LABELS
