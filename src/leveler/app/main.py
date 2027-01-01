"""The FastAPI application factory."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from leveler.app.assets import asset_version
from leveler.app.backup_scheduler import BackgroundBackup
from leveler.app.comparisons import Comparisons
from leveler.app.comparisons import router as comparisons_router
from leveler.app.computing import ResultsCache
from leveler.app.preparation_routes import router as preparation_router
from leveler.app.preparer import PROBE_LOOK_SECONDS, Preparer
from leveler.app.quiz import PLANS_FOLDER, QuizService, default_bank_loader
from leveler.app.quiz_routes import router as quiz_router
from leveler.app.reader import Reader, last_shown
from leveler.app.reader import router as reader_router
from leveler.app.results import compute_results
from leveler.app.routes import router
from leveler.app.settings import AppSettings
from leveler.app.study_blocks import REFUSED_FILE, StudyBlocks
from leveler.app.study_routes import router as study_router
from leveler.data_format import check_data_format
from leveler.learner.quiz_session import QuizBank
from leveler.rewrite.step_settings import step_settings_path

PACKAGE_DIR = Path(__file__).parent


class RevalidatedStaticFiles(StaticFiles):
    """Static files the browser must revalidate before each use (a cheap 304 when unchanged),
    so a phone never keeps running an old version of the reader's scripts."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(
    settings: AppSettings,
    load_quiz_bank: Callable[[], QuizBank] | None = None,
    probe_look_seconds: float = PROBE_LOOK_SECONDS,
) -> FastAPI:
    """The app. Results, the quiz bank and the next quiz plans are prepared in the background
    from startup (`load_quiz_bank` replaces the default bank loader, for tests); the learner
    logs and the books are backed up in the background too, and the wanted books are prepared
    for reading (app/preparer.py; `probe_look_seconds`: how often a provider waited for may be
    probed).
    Raises `DataFormatMismatch` before reading any data unless the private repository is in the
    format this code expects."""
    check_data_format(settings.private_repo)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.results.snapshot()  # start computing now, so the page is ready sooner
        if settings.prepare_plans_on_startup:
            app.state.quiz.warm_up()  # bank and plans are ready before the first tap
            app.state.reader.warm_up()  # model fitted, current section built, before a page opens
            app.state.study_blocks.warm_up()  # the numbers of the book being read are at hand
        app.state.backup.start_periodic()
        reader = app.state.reader
        app.state.preparer.start(lambda: last_shown(reader), probe_look_seconds)
        yield
        await asyncio.to_thread(app.state.preparer.stop)  # waits for a probe under way
        app.state.backup.stop(final_backup=settings.backup_on_shutdown)

    app = FastAPI(title="hangul-leveler", lifespan=lifespan)
    # Replies are compressed for a client that accepts it: a section's page JSON is several
    # hundred kilobytes, and the phone reaches the laptop over a link that is sometimes slow.
    # Starlette's middleware leaves event streams and small replies (under a kilobyte) alone.
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.state.settings = settings
    app.state.results = ResultsCache(settings.observations, lambda: compute_results(settings))
    app.state.reader = Reader(settings)
    app.state.study_blocks = StudyBlocks(app.state.reader)
    app.state.comparisons = Comparisons(settings.private_repo / "reader")
    app.state.preparer = Preparer(settings)
    app.state.backup = BackgroundBackup(
        settings.private_repo,
        (
            settings.observations,
            app.state.reader.reading_log.path,
            app.state.reader.reading_log.quizzes.log,
            app.state.reader.reading_log.ratings.log,
            app.state.reader.reading_log.flags.log,
            app.state.reader.read_before.path,
            app.state.reader.dev_log.path,
            app.state.reader.dev_log.quizzes.log,
            app.state.reader.dev_log.ratings.log,
            app.state.reader.dev_log.flags.log,
            app.state.comparisons.log,
            app.state.study_blocks.log,
            app.state.study_blocks.settings.path,
            step_settings_path(settings.private_repo),
            app.state.study_blocks.log.parent / REFUSED_FILE,
            settings.private_repo / PLANS_FOLDER,
        ),
        settings.backup_interval_seconds,
    )
    app.state.quiz = QuizService(
        settings,
        load_quiz_bank or default_bank_loader(settings),
        app.state.reader,
        lambda: app.state.study_blocks.words_in_study(),
    )

    @app.exception_handler(RequestValidationError)
    async def log_rejected_request(request: Request, error: RequestValidationError):
        """Say in the server log why a request was refused (field and reason, not its content):
        a refused reading batch stays queued on the phone, so the reason must be findable."""
        reasons = "; ".join(
            f"{'.'.join(str(part) for part in detail['loc'])}: {detail['msg']}"
            for detail in error.errors()[:5]
        )
        fields = ""
        location = error.errors()[0]["loc"] if error.errors() else ()
        if location[:2] == ("body", "events") and len(location) > 2:
            try:
                event = json.loads(await request.body())["events"][location[2]]
                present = sorted(key for key, value in event.items() if value is not None)
                fields = f" (fields sent: {', '.join(present)})"
            except (ValueError, KeyError, IndexError, TypeError):
                pass
        print(f"refused {request.method} {request.url.path}: {reasons}{fields}", file=sys.stderr)
        return await request_validation_exception_handler(request, error)

    app.mount("/static", RevalidatedStaticFiles(directory=PACKAGE_DIR / "static"), name="static")

    @app.get("/app-version")
    def app_version() -> JSONResponse:
        """The version of the pages as the server would send them now; an open page compares
        it with the version it was built from (static/app_version.js)."""
        return JSONResponse({"version": asset_version()}, headers={"Cache-Control": "no-store"})

    app.include_router(router)
    app.include_router(quiz_router)
    app.include_router(comparisons_router)
    app.include_router(reader_router)
    app.include_router(preparation_router)
    app.include_router(reader_router, prefix="/dev")  # the dev view: same reader, own log
    app.include_router(study_router)
    return app
