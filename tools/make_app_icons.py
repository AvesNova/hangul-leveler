"""Draw the installable app's icons: the syllable 한 in the accent colour on the paper colour.

Colours come from the light palette in leveler/app/chart_theme.py. Writes PNGs into
src/leveler/app/static/icons/ (committed; rerun after changing the palette or the design):

    uv run --with pillow python tools/make_app_icons.py [--font PATH]

Needs a font with Hangul; the default is Noto Sans CJK Bold (`fc-list :lang=ko` lists others).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from leveler.app.chart_theme import PALETTES

ICON_DIR = Path(__file__).resolve().parents[1] / "src" / "leveler" / "app" / "static" / "icons"
DEFAULT_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
SYLLABLE = "한"
DRAWING_SIZE = 1024  # drawn large once, then downscaled, for smooth edges

# Glyph height as a fraction of the icon. A maskable icon may be cropped to a circle of
# radius 40% of its width, so its glyph is kept smaller to stay inside that safe zone.
GLYPH_FRACTION = {"any": 0.62, "maskable": 0.46}

# (file name, pixel size, purpose, rounded corners). Android and desktop show "any" icons
# as drawn, so they get rounded corners; maskable and Apple icons must be full-bleed squares
# because the system applies its own mask.
ICONS = (
    ("icon-192.png", 192, "any", True),
    ("icon-512.png", 512, "any", True),
    ("icon-maskable-512.png", 512, "maskable", False),
    ("apple-touch-icon.png", 180, "maskable", False),
    ("favicon-32.png", 32, "any", True),
)


def korean_font(font_path: Path, pixel_height: int) -> ImageFont.FreeTypeFont:
    """The font's Korean face (a .ttc holds one face per region) at `pixel_height`."""
    for index in range(16):
        try:
            font = ImageFont.truetype(str(font_path), pixel_height, index=index)
        except OSError:
            break
        if "KR" in font.getname()[0]:
            return font
    return ImageFont.truetype(str(font_path), pixel_height)


def draw_icon(font_path: Path, purpose: str, rounded: bool) -> Image.Image:
    """One icon at DRAWING_SIZE: the syllable centred by its ink, not by the font's line box."""
    palette = PALETTES["light"]
    size = DRAWING_SIZE
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    if rounded:
        draw.rounded_rectangle((0, 0, size - 1, size - 1), radius=size // 5, fill=palette["paper"])
    else:
        draw.rectangle((0, 0, size, size), fill=palette["paper"])
    glyph_height = int(size * GLYPH_FRACTION[purpose])
    font = korean_font(font_path, glyph_height)
    left, top, right, bottom = draw.textbbox((0, 0), SYLLABLE, font=font)
    position = ((size - (right - left)) / 2 - left, (size - (bottom - top)) / 2 - top)
    draw.text(position, SYLLABLE, font=font, fill=palette["accent"])
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT)
    arguments = parser.parse_args()
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    for name, pixel_size, purpose, rounded in ICONS:
        icon = draw_icon(arguments.font, purpose, rounded)
        icon = icon.resize((pixel_size, pixel_size), Image.Resampling.LANCZOS)
        if not rounded:
            icon = icon.convert("RGB")  # Apple and maskable icons must be opaque
        icon.save(ICON_DIR / name, optimize=True)
        print(f"wrote {ICON_DIR / name}")


if __name__ == "__main__":
    main()
