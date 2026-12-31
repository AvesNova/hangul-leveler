"""Pages and endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from leveler.app.chart_theme import PALETTES, SCHEMES, resolve_colours
from leveler.app.templating import templates

router = APIRouter()

# The installable app (Add to Home Screen / Install). No service worker on purpose: new book
# sections are published while the app is open, and a stale offline cache would hide them.
# The manifest holds one colour each, and both are the dark paper: the reader is used in dark
# mode, and Android paints the installed app's button bar from the manifest (from the theme
# colour or the background colour, depending on the Chrome version), never from the page. With
# the light paper as the theme colour that bar stayed white under a dark page. The status bar
# at the top follows the pages' theme-color meta tags, which switch with the phone's mode.
# The installed app stays upright ("orientation"), so that reading lying down does not turn the
# page while the phone's other apps still turn. It is fixed here and not a setting in the app:
# Chrome on Android refuses a page's own request to hold the screen (screen.orientation.lock)
# unless the page is shown full screen, in the installed app too (tried on a phone, 2026-12-22).
# A change to the manifest reaches an installed app when it is installed again.
WEB_APP_MANIFEST = {
    "id": "/",
    "name": "Hangul Leveler",
    "short_name": "Leveler",
    "description": "Korean books rewritten to your level, and a measure of your vocabulary.",
    "lang": "en",
    "start_url": "/",
    "scope": "/",
    "display": "standalone",
    "orientation": "portrait",
    "theme_color": PALETTES["dark"]["paper"],
    "background_color": PALETTES["dark"]["paper"],
    "icons": [
        {"src": "/static/icons/icon-192.png", "sizes": "192x192", "type": "image/png"},
        {"src": "/static/icons/icon-512.png", "sizes": "512x512", "type": "image/png"},
        {
            "src": "/static/icons/icon-maskable-512.png",
            "sizes": "512x512",
            "type": "image/png",
            "purpose": "maskable",
        },
    ],
}


@router.get("/manifest.webmanifest")
def web_app_manifest() -> JSONResponse:
    """The web app manifest that makes the app installable."""
    return JSONResponse(WEB_APP_MANIFEST, media_type="application/manifest+json")


@router.get("/", response_class=HTMLResponse)
def home(request: Request):
    request.app.state.study_blocks.warm_up()  # sections written since: before the block is opened
    trouble = {
        "preparation_trouble": request.app.state.preparer.trouble(),  # as it last published it
        "backup_trouble": request.app.state.backup.status().trouble(),
    }
    return templates.TemplateResponse(request, "home.html", trouble)


@router.get("/results", response_class=HTMLResponse)
def results_page(request: Request):
    snapshot = request.app.state.results.snapshot()
    return templates.TemplateResponse(request, "results.html", {"snapshot": snapshot})


@router.get("/results/body", response_class=HTMLResponse)
def results_body(request: Request):
    """The numbers and charts of the latest finished computation (empty before the first)."""
    snapshot = request.app.state.results.snapshot()
    return templates.TemplateResponse(request, "results_body.html", {"snapshot": snapshot})


@router.get("/results/status", response_class=HTMLResponse)
def results_status(request: Request, shown: str = ""):
    """The one line that polls while results are computing. `shown` is the version the page
    displays; when a newer one is ready the response tells the page to fetch it once."""
    snapshot = request.app.state.results.snapshot()
    response = templates.TemplateResponse(request, "results_status.html", {"snapshot": snapshot})
    if not snapshot.computing and snapshot.results and str(snapshot.version) != shown:
        response.headers["HX-Trigger"] = "resultsChanged"
    return response


@router.get("/results/charts/{name}.json")
def chart_specification(request: Request, name: str, scheme: str = SCHEMES[0]):
    """A chart specification with the colours of `scheme` ("light" or "dark")."""
    results = request.app.state.results.snapshot().results
    if results is None or name not in results.chart_specs:
        raise HTTPException(status_code=404, detail=f"no chart {name!r} (yet)")
    if scheme not in SCHEMES:
        raise HTTPException(status_code=422, detail=f"unknown colour scheme {scheme!r}")
    return JSONResponse(resolve_colours(results.chart_specs[name], scheme))


@router.post("/backup", status_code=202)
def backup(request: Request):
    """Start a background backup of the learner logs and the books (returns at once)."""
    request.app.state.backup.request()
    return request.app.state.backup.status().to_dict()


@router.get("/backup/status")
def backup_status(request: Request):
    return request.app.state.backup.status().to_dict()


@router.get("/dictionary")
def dictionary_of(request: Request, lemma: str):
    """KRDict's breakdown of `lemma` for the card's Definitions and Examples sections:
    `{"lemma", "entries": [{"krdict_id", "pos", "homonym", "senses": [{"sense", "equivalent",
    "definition", "phrases"}]}]}`, `entries` empty for a word KRDict does not have. One path
    for the quiz pages and both readers."""
    entries = request.app.state.reader.dictionary.lookup(lemma)
    return JSONResponse({"lemma": lemma, "entries": entries}, headers={"Cache-Control": "no-store"})
