"""The web app manifest, its icons and the head tags that make the app installable."""

from fastapi.testclient import TestClient

from leveler.app.chart_theme import PALETTES
from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from private_repo import current_format_repo


def test_manifest_icons_and_home_page_links(tmp_path, lexicon_path):
    app = create_app(
        AppSettings(
            lexicon=lexicon_path,
            private_repo=current_format_repo(tmp_path / "external"),
            data_dir=tmp_path,
            observations=tmp_path / "no-observations.jsonl",
            prepare_plans_on_startup=False,
        )
    )
    client = TestClient(app)

    response = client.get("/manifest.webmanifest")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/manifest+json")
    manifest = response.json()
    assert manifest["name"] == "Hangul Leveler"
    assert manifest["short_name"]
    assert manifest["display"] == "standalone"
    assert manifest["orientation"] == "portrait"  # the installed app does not turn with the phone
    assert manifest["start_url"] == "/"
    assert manifest["scope"] == "/"
    # both dark: Android paints the installed app's button bar from one of them
    assert manifest["theme_color"] == manifest["background_color"] == PALETTES["dark"]["paper"]

    sizes = {(icon["sizes"], icon.get("purpose", "any")) for icon in manifest["icons"]}
    assert {("192x192", "any"), ("512x512", "any"), ("512x512", "maskable")} <= sizes
    for icon in manifest["icons"]:
        served = client.get(icon["src"])
        assert served.status_code == 200, icon["src"]
        assert served.headers["content-type"] == icon["type"]
        assert served.content.startswith(b"\x89PNG")

    home = client.get("/").text
    assert '<link rel="manifest" href="/manifest.webmanifest">' in home
    assert 'name="theme-color"' in home
    apple_icon = "/static/icons/apple-touch-icon.png"
    assert f'rel="apple-touch-icon" href="{apple_icon}"' in home
    assert client.get(apple_icon).status_code == 200
