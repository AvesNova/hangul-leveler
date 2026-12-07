"""Pages and endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from leveler.app.chart_theme import SCHEMES, resolve_colours
from leveler.app.templating import templates

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "home.html")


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
    """Start a background backup of the quiz and reading logs (returns at once)."""
    request.app.state.backup.request()
    return request.app.state.backup.status().to_dict()


@router.get("/backup/status")
def backup_status(request: Request):
    return request.app.state.backup.status().to_dict()
