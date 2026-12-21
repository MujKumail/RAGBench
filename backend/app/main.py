"""FastAPI application entry point.

Run from the backend/ folder:  uvicorn app.main:app --reload
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import get_settings
from app.core.errors import CatchUnhandledErrorsMiddleware, register_exception_handlers
from app.core.logging import configure_logging
from app.core.responses import UTF8JSONResponse
from app.experiments.executor import get_run_executor


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start the background run executor (and recover runs a previous process left
    unfinished); on shutdown, stop it after the current question."""
    # Respect test overrides, so tests never touch the development database here.
    executor = app.dependency_overrides.get(get_run_executor, get_run_executor)()
    executor.start()
    yield
    executor.shutdown()


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="RAGBench API",
        description="Retrieval-Augmented Generation evaluation and optimization framework.",
        version="0.1.0",
        default_response_class=UTF8JSONResponse,
        lifespan=lifespan,
    )
    # Added first so it sits inside CORS: 500 responses keep their CORS headers.
    app.add_middleware(CatchUnhandledErrorsMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type"],
    )
    register_exception_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
