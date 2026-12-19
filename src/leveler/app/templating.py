"""The Jinja2 environment shared by every page; it injects the theme's CSS variables."""

from __future__ import annotations

from pathlib import Path

from fastapi.templating import Jinja2Templates

from leveler.app.assets import asset_url, asset_version, import_map
from leveler.app.chart_theme import PALETTES, css_variables
from leveler.app.code_version import version_line
from leveler.learner.observations import FOUR_BUTTON_ANSWERS, SECOND_TAPS

templates = Jinja2Templates(directory=Path(__file__).parent / "templates")
templates.env.globals["theme_css"] = css_variables()
templates.env.globals["palettes"] = PALETTES  # for the theme-color meta tags
# Called in the templates, so each page gets the version of the files as they are now.
templates.env.globals["asset_url"] = asset_url
templates.env.globals["asset_version"] = asset_version
templates.env.globals["import_map"] = import_map
templates.env.globals["version_line"] = version_line
# The buttons of an item's two screens, left to right (templates/item_screens.html).
templates.env.globals["answers"] = FOUR_BUTTON_ANSWERS
templates.env.globals["second_taps"] = SECOND_TAPS
