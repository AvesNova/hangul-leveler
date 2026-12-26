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
from leveler.app.dictionary import Dictionary
from leveler.app.preparation_routes import router as preparation_router
from leveler.app.preparer import PROBE_LOOK_SECONDS, Preparer
from leveler.app.quiz import QuizService, default_bank_loader
from leveler.app.quiz_routes import router as quiz_router
from leveler.app.reader import Reader, last_shown
from leveler.app.reader import router as reader_router
from leveler.app.results import compute_results
from leveler.app.routes import router
from leveler.app.settings import AppSettings
from leveler.app.word_block import LOG_FILE as WORD_BLOCK_LOG
from leveler.app.word_block import WordBlocks
from leveler.app.word_block_routes import router as word_block_router
from leveler.data_format import check_data_format
from leveler.learner.quiz_session import QuizBank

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
    from startup (`load_quiz_bank` replaces the default bank loader, for tests); reading and quiz
    logs are backed up in the background too, and the wanted books are prepared for reading
    (app/preparer.py; `probe_look_seconds`: how often a provider waited for may be probed).
    Raises `DataFormatMismatch` before reading any data unless the private repository is in the
    format this code expects."""
    check_data_format(settings.private_repo)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.results.snapshot()  # start computing now, so the page is ready sooner
        if settings.prepare_plans_on_startup:
            app.state.quiz.warm_up()  # bank and plans are ready before the first tap
            app.state.reader.warm_up()  # model fitted, current section built, before a page opens
            app.state.word_blocks.warm_up()  # the book's words listed before a block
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
    app.state.dictionary = Dictionary(settings.private_repo)  # read on the first lookup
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
            app.state.reader.dev_log.path,
            app.state.reader.dev_log.quizzes.log,
            app.state.reader.dev_log.ratings.log,
            app.state.reader.dev_log.flags.log,
            app.state.comparisons.log,
            app.state.reader.reading_log.path.parent / WORD_BLOCK_LOG,
            app.state.reader.dev_log.path.parent / WORD_BLOCK_LOG,
        ),
        settings.backup_interval_seconds,
    )
    app.state.quiz = QuizService(
        settings,
        load_quiz_bank or default_bank_loader(settings),
        app.state.reader,
        app.state.reader.reading_log.path.parent / WORD_BLOCK_LOG,
        lambda: app.state.word_blocks.tracked_words(),
    )
    reader, quiz = app.state.reader, app.state.quiz
    # The five-lane experiment's word blocks. Card answers of real reading are quiz evidence;
    # the dev view's are not, and its blocks keep a log of their own.
    app.state.word_blocks = WordBlocks(
        reader, reader.reading_log, lambda: quiz.bank, quiz.append_evidence
    )
    app.state.dev_word_blocks = WordBlocks(reader, reader.dev_log, lambda: quiz.bank, None)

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
    app.include_router(word_block_router)
    app.include_router(word_block_router, prefix="/dev")
    return app
