"""The FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from leveler.app.backup_scheduler import BackgroundBackup
from leveler.app.computing import ResultsCache
from leveler.app.quiz import QuizService, default_bank_loader
from leveler.app.quiz_routes import router as quiz_router
from leveler.app.reader import Reader
from leveler.app.reader import router as reader_router
from leveler.app.results import compute_results
from leveler.app.routes import router
from leveler.app.settings import AppSettings
from leveler.learner.quiz_session import QuizBank

PACKAGE_DIR = Path(__file__).parent


def create_app(
    settings: AppSettings, load_quiz_bank: Callable[[], QuizBank] | None = None
) -> FastAPI:
    """The app. Results, the quiz bank and the next quiz plans are prepared in the background
    from startup (`load_quiz_bank` replaces the default bank loader, for tests); reading and quiz
    logs are backed up in the background too."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.results.snapshot()  # start computing now, so the page is ready sooner
        if settings.prepare_plans_on_startup:
            app.state.quiz.warm_up()  # bank and plans are ready before the first tap
        app.state.backup.start_periodic()
        yield
        app.state.backup.stop(final_backup=settings.backup_on_shutdown)

    app = FastAPI(title="hangul-leveler", lifespan=lifespan)
    app.state.settings = settings
    app.state.results = ResultsCache(settings.observations, lambda: compute_results(settings))
    app.state.reader = Reader(settings)
    app.state.backup = BackgroundBackup(
        settings.private_repo,
        (settings.observations, app.state.reader.log),
        settings.backup_interval_seconds,
    )
    app.state.quiz = QuizService(
        settings, load_quiz_bank or default_bank_loader(settings), app.state.reader
    )
    app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), name="static")
    app.include_router(router)
    app.include_router(quiz_router)
    app.include_router(reader_router)
    return app
